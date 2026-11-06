use crate::audio_device_config::AudioDeviceConfig;
use crate::audio_stream::AudioStream;
use crate::config::Config;
use crate::synth::{Synth, SynthMessage};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Where the environment's audio comes from: the headless/real-time switch.
/// The environment computes the new states the same way in both modes and asks
/// the backend for one analysis chunk of target and instrument audio per step.
pub enum AudioBackend {
    /// Synthesize the chunks directly, as fast as the CPU allows
    Headless(Synth),
    /// Play through the sound card and analyse what was actually played
    RealTime(RealTimeAudio),
}

impl AudioBackend {
    pub fn new(config: &Config) -> Result<Self> {
        if config.headless {
            Ok(AudioBackend::Headless(Synth::new(config)))
        } else {
            Ok(AudioBackend::RealTime(RealTimeAudio::new(config)?))
        }
    }

    /// One analysis chunk (`audio_chunk_size` samples) each for target and instrument,
    /// produced with the given states.
    pub fn render(&mut self, target_state: &[f32], instrument_state: &[f32]) -> Result<(&[f32], &[f32])> {
        match self {
            AudioBackend::Headless(synth) => Ok(synth.render_chunks(target_state, instrument_state)),
            AudioBackend::RealTime(audio) => audio.render(target_state, instrument_state),
        }
    }
}

pub struct RealTimeAudio {
    _stream: cpal::Stream, // keeps the audio running; dropped together with the backend
    param_tx: rtrb::Producer<SynthMessage>,
    recording_rx: rtrb::Consumer<[f32; 2]>,
    target_history: VecDeque<f32>,
    instrument_history: VecDeque<f32>,
    chunk_size: usize,
    step_duration: Duration,
}

impl RealTimeAudio {
    pub fn new(config: &Config) -> Result<Self> {
        let chunk_size = config.fft.audio_chunk_size;
        // The recording FIFO only has to hold one step, because it is emptied at the
        // start of every step; 1.5x margin, and never less than two analysis chunks
        let samples_per_step = config.audio.sample_rate * config.env.step_ms / 1000;
        let recording_capacity = (samples_per_step * 3 / 2).max(chunk_size * 2);

        let (param_tx, param_rx) = rtrb::RingBuffer::<SynthMessage>::new(64);
        let (recorder, recording_rx) = rtrb::RingBuffer::<[f32; 2]>::new(recording_capacity);

        let mut synth = Synth::new(config).with_messages(param_rx);
        let host = cpal::default_host();
        let device_config = AudioDeviceConfig::new(&host, &config.audio)?;
        let stream = AudioStream::new(device_config, recorder, config.audio.output_gain)
            .start(move || synth.next_frame())?;

        Ok(Self {
            _stream: stream,
            param_tx,
            recording_rx,
            target_history: VecDeque::with_capacity(chunk_size),
            instrument_history: VecDeque::with_capacity(chunk_size),
            chunk_size,
            step_duration: Duration::from_millis(config.env.step_ms as u64),
        })
    }

    /// Sends the new states to the synth, lets them sound for `step_ms`, then returns
    /// the last `chunk_size` samples that were played (after the glide has settled).
    pub fn render(&mut self, target_state: &[f32], instrument_state: &[f32]) -> Result<(&[f32], &[f32])> {
        self.param_tx
            .push(SynthMessage::new(target_state, instrument_state))
            .map_err(|_| anyhow!("synth message queue is full"))?;

        // Everything recorded so far was played with the old states (or during a PPO update)
        self.discard_recording();
        self.target_history.clear();
        self.instrument_history.clear();

        std::thread::sleep(self.step_duration);

        // Collect at least one full chunk of new audio. Normally that is already there
        // after step_ms; with very short steps we wait for the rest
        let deadline = Instant::now() + self.step_duration + Duration::from_secs(2);
        let mut fresh_frames = self.drain_recording();
        while fresh_frames < self.chunk_size {
            if Instant::now() > deadline {
                return Err(anyhow!("no audio arriving from the output stream"));
            }
            std::thread::sleep(Duration::from_millis(5));
            fresh_frames += self.drain_recording();
        }

        let target_chunk = self.target_history.make_contiguous();
        let instrument_chunk = self.instrument_history.make_contiguous();
        Ok((&*target_chunk, &*instrument_chunk))
    }

    fn discard_recording(&mut self) {
        let available = self.recording_rx.slots();
        if let Ok(chunk) = self.recording_rx.read_chunk(available) {
            chunk.commit_all();
        }
    }

    // Moves everything recorded into the histories, keeping only the newest chunk_size frames.
    // Returns the number of frames read.
    fn drain_recording(&mut self) -> usize {
        let available = self.recording_rx.slots();
        let Ok(chunk) = self.recording_rx.read_chunk(available) else {
            return 0;
        };
        let (first, second) = chunk.as_slices();
        for frame in first.iter().chain(second.iter()) {
            if self.target_history.len() == self.chunk_size {
                self.target_history.pop_front();
                self.instrument_history.pop_front();
            }
            self.target_history.push_back(frame[0]);
            self.instrument_history.push_back(frame[1]);
        }
        chunk.commit_all();
        available
    }
}
