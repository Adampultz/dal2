use crate::audio_device_config::AudioDeviceConfig;
use crate::audio_device_config::AudioInputDeviceConfig;
use crate::audio_stream::{AudioStream, start_string_input};
use crate::config::{Config, InstrumentKind, TargetSource};
use crate::synth::{AudioFrame, FIRST_STRING_SLOT, INSTRUMENT_SLOT, Synth, SynthMessage, TARGET_SLOT};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// One step's audio, laid out the same way whichever source produced it.
pub struct AudioChunks<'a> {
    pub target_mix: &'a [f32],
    pub instrument_mix: &'a [f32],
    /// One chunk per oscillator or string, flat: k * `audio_chunk_size` samples
    pub instrument_strings: &'a [f32],
}

/// Where the environment's audio comes from: the headless/real-time switch.
/// The environment computes the new states the same way in both modes and asks
/// the backend for one analysis chunk of target and instrument audio per step.
pub enum AudioBackend {
    /// Synthesize the chunks directly, as fast as the CPU allows
    Headless(Synth),
    /// Play through the sound card and analyse what was actually played
    RealTime(RealTimeAudio),
    /// Listen to the real strings through their pickups
    Strings(StringsAudio),
}

impl AudioBackend {
    pub fn new(config: &Config) -> Result<Self> {
        if config.env.instrument == InstrumentKind::Strings {
            Ok(AudioBackend::Strings(StringsAudio::new(config)?))
        } else if config.headless {
            Ok(AudioBackend::Headless(Synth::new(config)))
        } else {
            Ok(AudioBackend::RealTime(RealTimeAudio::new(config)?))
        }
    }

    /// One analysis chunk (`audio_chunk_size` samples) each for target and instrument,
    /// produced with the given states.
    pub fn render(&mut self, target_state: &[f32], instrument_state: &[f32]) -> Result<AudioChunks<'_>> {
        match self {
            AudioBackend::Headless(synth) => Ok(synth.render_chunks(target_state, instrument_state)),
            AudioBackend::RealTime(audio) => audio.render(target_state, instrument_state),
            AudioBackend::Strings(audio) => audio.render(target_state),
        }
    }
}

pub struct RealTimeAudio {
    _stream: cpal::Stream, // keeps the audio running; dropped together with the backend
    param_tx: rtrb::Producer<SynthMessage>,
    recording: FrameRecording,
    step_duration: Duration,
}

impl RealTimeAudio {
    pub fn new(config: &Config) -> Result<Self> {
        let chunk_size = config.fft.audio_chunk_size;
        let samples_per_step = config.audio.sample_rate * config.env.step_ms / 1000;
        let (recording, recorder) = FrameRecording::new(chunk_size, config.env.k, samples_per_step);
        let (param_tx, param_rx) = rtrb::RingBuffer::<SynthMessage>::new(64);

        let mut synth = Synth::new(config).with_messages(param_rx);
        let host = cpal::default_host();
        let device_config = AudioDeviceConfig::new(&host, &config.audio)?;
        let stream = AudioStream::new(device_config, recorder, config.audio.output_gain)
            .start(move || synth.next_frame())?;

        Ok(Self {
            _stream: stream,
            param_tx,
            recording,
            step_duration: Duration::from_millis(config.env.step_ms as u64),
        })
    }

    /// Sends the new states to the synth, lets them sound for `step_ms`, then returns
    /// the last `chunk_size` samples that were played (after the glide has settled).
    pub fn render(&mut self, target_state: &[f32], instrument_state: &[f32]) -> Result<AudioChunks<'_>> {
        self.param_tx
            .push(SynthMessage::new(target_state, instrument_state))
            .map_err(|_| anyhow!("synth message queue is full"))?;

        // Everything recorded so far was played with the old states (or during a PPO update)
        self.recording.start_fresh();

        std::thread::sleep(self.step_duration);

        // Normally a full chunk is already there after step_ms; with very short steps we wait for the rest
        let deadline = Instant::now() + self.step_duration + Duration::from_secs(2);
        self.recording.collect_chunk(deadline, "no audio arriving from the output stream")?;
        Ok(AudioChunks {
            target_mix: &self.recording.target_chunk,
            instrument_mix: &self.recording.instrument_chunk,
            instrument_strings: &self.recording.instrument_strings,
        })
    }
}

// While no audio arrives from the strings, how often to try opening the input again
const REOPEN_INTERVAL: Duration = Duration::from_secs(30);

/// Real strings: the instrument comes from the pickups. The target is synthesized, or with a
/// live target recorded from SuperCollider's training audio on the same input device. 
/// The motors have already moved by the time `render` is called, so it only waits for the
/// strings to settle before listening. Nothing here plays through the sound card.
/// If the audio stops arriving, the instrument counts as silent until it's back, and the
/// input is opened again now and then in case the interface went away and came back.
pub struct StringsAudio {
    stream: Option<cpal::Stream>, // keeps the recording running; dropped together with the backend
    synth: Synth,
    recording: FrameRecording,
    settle: Duration,
    reopen_config: Option<Config>, // None when there's no real input to open
    live_target: bool,
    audio_missing: bool,
    last_reopen: Option<Instant>,
}

impl StringsAudio {
    pub fn new(config: &Config) -> Result<Self> {
        let (recording, stream) = Self::open_input(config)?;
        let mut audio = Self::with_recording(config, recording, Some(stream));
        audio.reopen_config = Some(config.clone());
        Ok(audio)
    }

    fn open_input(config: &Config) -> Result<(FrameRecording, cpal::Stream)> {
        let host = cpal::default_host();
        let target_channel = (config.env.target_source == TargetSource::Live).then_some(config.audio.target_input_channel);
        let channels_needed = (config.audio.string_input_offset + config.env.k).max(target_channel.map_or(0, |channel| channel + 1));
        let device_config = AudioInputDeviceConfig::new(&host, &config.audio, channels_needed)?;
        let (recording, recorder) = FrameRecording::new(config.fft.audio_chunk_size, config.env.k, 0);
        let stream = start_string_input(device_config, config.audio.string_input_offset, config.env.k, target_channel, recorder)?;
        Ok((recording, stream))
    }

    fn with_recording(config: &Config, recording: FrameRecording, stream: Option<cpal::Stream>) -> Self {
        Self {
            stream,
            synth: Synth::new(config),
            recording,
            settle: Duration::from_millis(config.motors.settle_ms),
            reopen_config: None,
            live_target: config.env.target_source == TargetSource::Live,
            audio_missing: false,
            last_reopen: None,
        }
    }

    fn note_missing_audio(&mut self) {
        if !self.audio_missing {
            eprintln!("Warning: no audio arriving from the string input");
            self.audio_missing = true;
        }
        self.recording.silence_instrument();
        self.recording.target_chunk.fill(0.0);

        let Some(config) = self.reopen_config.clone() else {
            return;
        };
        if self.last_reopen.is_some_and(|time| time.elapsed() < REOPEN_INTERVAL) {
            return;
        }
        self.last_reopen = Some(Instant::now());
        self.stream = None;
        if let Ok((recording, stream)) = Self::open_input(&config) {
            self.recording = recording;
            self.stream = Some(stream);
        }
    }

    pub fn render(&mut self, target_state: &[f32]) -> Result<AudioChunks<'_>> {
        std::thread::sleep(self.settle);
        // Anything recorded so far is from before the strings settled
        self.recording.start_fresh();
        let deadline = Instant::now() + Duration::from_secs(2);
        if self.recording.collect_chunk(deadline, "no audio arriving from the string input").is_ok() {
            if self.audio_missing {
                eprintln!("Audio from the string input is back");
                self.audio_missing = false;
            }
        } else {
            self.note_missing_audio();
        }
        let target_mix = if self.live_target {
            &self.recording.target_chunk
        } else {
            self.synth.render_target_chunk(target_state)
        };
        Ok(AudioChunks {
            target_mix,
            instrument_mix: &self.recording.instrument_chunk,
            instrument_strings: &self.recording.instrument_strings,
        })
    }
}

/// The analysis side of a recording FIFO: keeps the newest chunk of frames and splits them
/// into the flat chunks the environment reads.
pub(crate) struct FrameRecording {
    recording_rx: rtrb::Consumer<AudioFrame>,
    history: VecDeque<AudioFrame>,
    target_chunk: Vec<f32>,
    instrument_chunk: Vec<f32>,
    instrument_strings: Vec<f32>,
    num_strings: usize,
    chunk_size: usize,
}

impl FrameRecording {
    // The FIFO only has to hold what arrives between two emptyings, here `samples_per_step`
    // with a 1.5x margin, and never less than two analysis chunks
    pub(crate) fn new(chunk_size: usize, num_strings: usize, samples_per_step: usize) -> (Self, rtrb::Producer<AudioFrame>) {
        let capacity = (samples_per_step * 3 / 2).max(chunk_size * 2);
        let (recorder, recording_rx) = rtrb::RingBuffer::<AudioFrame>::new(capacity);
        let recording = Self {
            recording_rx,
            history: VecDeque::with_capacity(chunk_size),
            target_chunk: vec![0.0_f32; chunk_size],
            instrument_chunk: vec![0.0_f32; chunk_size],
            instrument_strings: vec![0.0_f32; num_strings * chunk_size],
            num_strings,
            chunk_size,
        };
        (recording, recorder)
    }

    fn start_fresh(&mut self) {
        let available = self.recording_rx.slots();
        if let Ok(chunk) = self.recording_rx.read_chunk(available) {
            chunk.commit_all();
        }
        self.history.clear();
    }

    fn collect_chunk(&mut self, deadline: Instant, error_message: &str) -> Result<()> {
        let mut fresh_frames = self.drain_recording();
        while fresh_frames < self.chunk_size {
            if Instant::now() > deadline {
                return Err(anyhow!("{error_message}"));
            }
            std::thread::sleep(Duration::from_millis(5));
            fresh_frames += self.drain_recording();
        }
        for (t, frame) in self.history.iter().enumerate() {
            self.target_chunk[t] = frame[TARGET_SLOT];
            self.instrument_chunk[t] = frame[INSTRUMENT_SLOT];
            for string in 0..self.num_strings {
                self.instrument_strings[string * self.chunk_size + t] = frame[FIRST_STRING_SLOT + string];
            }
        }
        Ok(())
    }

    fn silence_instrument(&mut self) {
        self.instrument_chunk.fill(0.0);
        self.instrument_strings.fill(0.0);
    }

    // Moves everything recorded into the history, keeping only the newest chunk_size frames.
    // Returns the number of frames read.
    fn drain_recording(&mut self) -> usize {
        let available = self.recording_rx.slots();
        let Ok(chunk) = self.recording_rx.read_chunk(available) else {
            return 0;
        };
        let (first, second) = chunk.as_slices();
        for frame in first.iter().chain(second.iter()) {
            if self.history.len() == self.chunk_size {
                self.history.pop_front();
            }
            self.history.push_back(*frame);
        }
        chunk.commit_all();
        available
    }
}

#[cfg(test)]
pub(crate) fn strings_audio_from_recording(config: &Config, recording: FrameRecording) -> StringsAudio {
    StringsAudio::with_recording(config, recording, None)
}
