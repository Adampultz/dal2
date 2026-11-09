use crate::audio_backend::AudioChunks;
use crate::config::Config;
use crate::wavetable_oscillators::SineOscBank;

// Fixed upper bound on oscillators, so messages to the audio thread are plain arrays
// (no heap allocation or deallocation inside the audio callback)
pub const MAX_OSCILLATORS: usize = 16;
pub const MAX_STATE_LEN: usize = MAX_OSCILLATORS * 2;

// One real-time recording frame: both mixes, then one sample per oscillator or string.
// Fixed size for the same reason as above; only the first k string slots are used
pub const TARGET_SLOT: usize = 0;
pub const INSTRUMENT_SLOT: usize = 1;
pub const FIRST_STRING_SLOT: usize = 2;
pub type AudioFrame = [f32; FIRST_STRING_SLOT + MAX_OSCILLATORS];

/// New `[freq_0, amp_0, freq_1, amp_1, ...]` states for target and instrument,
/// sent from the environment to the audio thread once per step.
#[derive(Clone, Copy)]
pub struct SynthMessage {
    pub target: [f32; MAX_STATE_LEN],
    pub instrument: [f32; MAX_STATE_LEN],
}

impl SynthMessage {
    pub fn new(target_state: &[f32], instrument_state: &[f32]) -> Self {
        let mut target = [0.0_f32; MAX_STATE_LEN];
        let mut instrument = [0.0_f32; MAX_STATE_LEN];
        target[..target_state.len()].copy_from_slice(target_state);
        instrument[..instrument_state.len()].copy_from_slice(instrument_state);
        Self { target, instrument }
    }
}

/// Owns the oscillator banks for target and instrument and turns states into audio.
/// Headless: `render_chunks` produces one analysis chunk per step, on demand.
/// Real time: lives inside the cpal output callback; `next_frame` produces one
/// `AudioFrame` per sample and glides towards new states.
pub struct Synth {
    target: SineOscBank,
    instrument: SineOscBank,
    state_len: usize,
    param_rx: Option<rtrb::Consumer<SynthMessage>>,
    // Glide state (real time only). Index 0 = target, 1 = instrument
    current: [[f32; MAX_STATE_LEN]; 2],
    goal: [[f32; MAX_STATE_LEN]; 2],
    glide_step: [[f32; MAX_STATE_LEN]; 2], // per-sample factor (freq slots) or increment (amp slots)
    glide_samples: usize,
    glide_remaining: usize,
}

impl Synth {
    pub fn new(config: &Config) -> Self {
        let k = config.env.k;
        assert!(k <= MAX_OSCILLATORS, "k = {k} exceeds MAX_OSCILLATORS = {MAX_OSCILLATORS}");

        // Banks start silent (frequency 0, amplitude 0); the first state sets them
        let new_bank = || SineOscBank::new(
            config.env.k,
            vec![0.0_f32; k],
            vec![0.0_f32; k],
            config.audio.wavetable_size,
            config.audio.sample_rate,
            config.fft.audio_chunk_size,
        );
        let glide_samples = (config.env.glide_ms * config.audio.sample_rate / 1000).max(1);

        Self {
            target: new_bank(),
            instrument: new_bank(),
            state_len: k * 2,
            param_rx: None,
            current: [[0.0; MAX_STATE_LEN]; 2],
            goal: [[0.0; MAX_STATE_LEN]; 2],
            glide_step: [[0.0; MAX_STATE_LEN]; 2],
            glide_samples,
            glide_remaining: 0,
        }
    }

    /// Real-time mode: the synth receives new states through this message queue.
    pub fn with_messages(mut self, param_rx: rtrb::Consumer<SynthMessage>) -> Self {
        self.param_rx = Some(param_rx);
        self
    }

    /// Headless mode: jump to the given states and synthesize one analysis chunk
    /// (`audio_chunk_size` samples) for target and instrument.
    pub fn render_chunks(&mut self, target_state: &[f32], instrument_state: &[f32]) -> AudioChunks<'_> {
        self.target.update_state(target_state);
        self.instrument.update_state(instrument_state);
        let (_target_chunk_ind, target_mix) = self.target.get_sample_chunk();
        let (instrument_strings, instrument_mix) = self.instrument.get_sample_chunk();
        AudioChunks {
            target_mix,
            instrument_mix,
            instrument_strings,
        }
    }

    /// Real strings: only the target is synthesized. Returns one analysis chunk of it.
    pub fn render_target_chunk(&mut self, target_state: &[f32]) -> &[f32] {
        self.target.update_state(target_state);
        self.target.get_sample_chunk().1
    }

    /// Real-time mode: one frame of both mixes and the instrument's oscillators.
    /// Must not allocate or block.
    pub fn next_frame(&mut self) -> AudioFrame {
        // Take the newest state message, if any arrived since the last frame
        let mut newest = None;
        if let Some(rx) = self.param_rx.as_mut() {
            while let Ok(message) = rx.pop() {
                newest = Some(message);
            }
        }
        if let Some(message) = newest {
            self.start_glide(&message);
        }

        if self.glide_remaining > 0 {
            self.advance_glide();
        }

        let mut frame: AudioFrame = [0.0; FIRST_STRING_SLOT + MAX_OSCILLATORS];
        frame[TARGET_SLOT] = self.target.next_mixed_sample();
        frame[INSTRUMENT_SLOT] = self.instrument.next_samples(&mut frame[FIRST_STRING_SLOT..]);
        frame
    }

    // Glide over `glide_ms`: frequencies move geometrically (constant speed in octaves),
    // amplitudes linearly. Oscillators that are still silent jump straight to the goal.
    fn start_glide(&mut self, message: &SynthMessage) {
        let n = self.glide_samples as f32;
        for (bank, new_state) in [&message.target, &message.instrument].into_iter().enumerate() {
            for i in 0..self.state_len {
                self.goal[bank][i] = new_state[i];
                let current = self.current[bank][i];
                self.glide_step[bank][i] = if i % 2 == 0 {
                    if current > 0.0 && new_state[i] > 0.0 {
                        (new_state[i] / current).powf(1.0 / n)
                    } else {
                        self.current[bank][i] = new_state[i];
                        1.0
                    }
                } else {
                    (new_state[i] - current) / n
                };
            }
        }
        self.glide_remaining = self.glide_samples;
    }

    fn advance_glide(&mut self) {
        self.glide_remaining -= 1;
        for bank in 0..2 {
            for i in 0..self.state_len {
                self.current[bank][i] = if self.glide_remaining == 0 {
                    self.goal[bank][i] // land exactly on the goal
                } else if i % 2 == 0 {
                    self.current[bank][i] * self.glide_step[bank][i]
                } else {
                    self.current[bank][i] + self.glide_step[bank][i]
                };
            }
        }
        self.target.update_state(&self.current[0][..self.state_len]);
        self.instrument.update_state(&self.current[1][..self.state_len]);
    }
}
