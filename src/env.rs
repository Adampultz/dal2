use crate::config::{Config, EnvironmentConfig, InstrumentKind, TargetSource};
use crate::spectral_loss::SpectralLoss;
use crate::spectrum::{LogFilterbank, PeakAnalysis};
use crate::pitch_tracker::Yin;
use crate::audio_backend::AudioBackend;
use crate::strings::StringRig;
use crate::logger::{ResetLogger, StepLogger};
use anyhow::{Result, bail, ensure};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

// A pitch change this big on a string that didn't move gets marked in the printout
const PITCH_JUMP_CENTS: f32 = 50.0;
// While no string can be heard, how often to ask SuperCollider to start them
const ASK_FOR_SOUND_INTERVAL: Duration = Duration::from_secs(5);
// A live target below this RMS (-120 dBFS) isn't arriving at all: BlackHole gives exact zeros
// when SuperCollider sends nothing. A quiet room stays well above it.
const TARGET_SILENCE_RMS: f32 = 1e-6;


pub trait Env {
    fn reset(&mut self) -> Result<Vec<f32>>;
    fn step(&mut self, action: Vec<f32>) -> Result<(Vec<f32>, f32, bool)>;
}

pub struct Instrument {
    frequencies: Vec<f32>,
    amplitudes: Vec<f32>,
    config: Config,
    state: Vec<f32>,
    random_generator: StdRng,
    freq_min_marg_bound: f32,
    freq_max_marg_bound: f32,
}

pub struct Target {
    frequencies: Vec<f32>,
    amplitudes: Vec<f32>,
    config: Config,
    state: Vec<f32>,
    random_generator: StdRng,
    freq_min_marg_bound: f32,
    freq_max_marg_bound: f32,
}

/// The latest analysis of the instrument's own audio, one value per oscillator or string.
pub struct InstrumentMeasurements {
    pub frequencies: Vec<f32>,
    pub rms: Vec<f32>,
    pub confidences: Vec<f32>,
}

impl InstrumentMeasurements {
    pub fn new(k: usize) -> Self {
        Self {
            frequencies: vec![0.0_f32; k],
            rms: vec![0.0_f32; k],
            confidences: vec![0.0_f32; k],
        }
    }

    // Analyses the flat per-string audio (k * audio_chunk_size samples)
    fn update(&mut self, pitch_tracker: &mut Yin, instrument_strings: &[f32], audio_chunk_size: usize) -> Result<()> {
        ensure!(
            instrument_strings.len() == self.frequencies.len() * audio_chunk_size,
            "expected per-string audio for {} strings, got {} samples",
            self.frequencies.len(),
            instrument_strings.len()
        );
        for (i, chunk) in instrument_strings.chunks(audio_chunk_size).enumerate() {
            self.frequencies[i] = pitch_tracker.get_freq(chunk);
            self.rms[i] = pitch_tracker.get_rms();
            self.confidences[i] = pitch_tracker.get_confidence();
        }
        Ok(())
    }
}


pub struct EnvHandler {
    pub instrument: Instrument,
    pub target: Target,
    mssl: SpectralLoss,
    step_count: usize,
    config: Config,
    log_filter_bank_env: LogFilterbank,
    log_filter_bank_instr: LogFilterbank,
    obs_vec: Vec<f32>,
    audio: AudioBackend,
    peak_analysis: PeakAnalysis,
    pitch_tracker: Yin,
    instrument_measurements: InstrumentMeasurements,
    strings: Option<StringRig>, // the real strings and motors; None = sine oscillators
    last_loss: f32,
    last_frequencies: Vec<f32>,
    total_steps: usize,
    target_rms: f32, // of the latest chunk, as recorded
}

impl EnvHandler{
    pub fn new(config: &Config) -> Result<Self>{
        let strings = if config.env.instrument == InstrumentKind::Strings {
            Some(StringRig::connect(config)?)
        } else {
            None
        };
        let audio = AudioBackend::new(config)?;
        Self::from_parts(config, audio, strings)
    }

    /// Lets a stop request interrupt motor moves. Without strings there are none to interrupt.
    pub fn stop_on(&mut self, flag: Arc<AtomicBool>) {
        if let Some(rig) = &mut self.strings {
            rig.stop_on(flag);
        }
    }

    /// Fails within seconds if the strings don't start sounding, rather than after the first
    /// homing. The patch fades the strings in over 3 s, so they get some time first.
    pub fn wait_for_strings(&mut self) -> Result<()> {
        let Some(rig) = &self.strings else { return Ok(()) };
        let deadline = Instant::now() + Duration::from_secs_f32(self.config.motors.signal_wait_secs);
        let live_target = self.target_is_live();
        loop {
            let chunks = self.audio.render(&self.target.state, &self.instrument.state)?;
            let target_rms = rms(chunks.target_mix);
            self.instrument_measurements.update(&mut self.pitch_tracker, chunks.instrument_strings, self.config.fft.audio_chunk_size)?;
            let signal = rig.check_for_signal(&self.instrument_measurements)
                .and_then(|()| check_target_signal(live_target, target_rms, &self.config));
            match signal {
                Ok(()) => return Ok(()),
                Err(_) if rig.stop_requested() => return Ok(()),
                Err(error) if Instant::now() > deadline => return Err(error),
                Err(_) => {}
            }
        }
    }

    pub fn from_parts(config: &Config, mut audio: AudioBackend, strings: Option<StringRig>) -> Result<Self>{
        let freq_min_marg_bound = config.env.freq_min_hz * 2.0_f32.powf(config.env.freq_margin_octaves);
        let freq_max_marg_bound = config.env.freq_max_hz / 2.0_f32.powf(config.env.freq_margin_octaves);
        let instrument = Instrument::new(config, freq_min_marg_bound, freq_max_marg_bound);
        // The strings can only reach part of the sines' range
        let (target_min, target_max) = if strings.is_some() {
            (config.env.strings_target_min_hz, config.env.strings_target_max_hz)
        } else {
            (freq_min_marg_bound, freq_max_marg_bound)
        };
        let mut target = Target::new(config, target_min, target_max);
        let mssl = SpectralLoss::new(config);
        let pitch_tracker = Yin::new(config);
        let log_filter_bank_env = LogFilterbank::new(&config, config.fft.fft_scales[config.env.obs_mag_scale_id]);
        let log_filter_bank_instr = LogFilterbank::new(&config, config.fft.fft_scales[config.env.obs_mag_scale_id]);
        let num_extras = strings.as_ref().map_or(0, |rig| rig.extras_len());
        let obs_vec = vec![0.0_f32; (log_filter_bank_env.get_log_filter_bank_len() * 2) + config.env.k * 2 + num_extras];
        target.reset();
        let peak_analysis = PeakAnalysis::new(config.env.k, mssl.get_cutoff_bin(), &config.fft);
        // One render here starts the target sounding. The strings have their own start in reset()
        if strings.is_none() {
            audio.render(&target.state, &instrument.state)?;
        }


        Ok(Self { 
            instrument,
            target, 
            mssl, 
            step_count: 0, 
            config: config.clone(),
            log_filter_bank_env,
            log_filter_bank_instr,
            obs_vec,
            audio,
            peak_analysis,
            pitch_tracker,
            instrument_measurements: InstrumentMeasurements::new(config.env.k),
            strings,
            last_loss: 0.0,
            last_frequencies: vec![0.0_f32; config.env.k],
            total_steps: 0,
            target_rms: 0.0,
        })
    }

    pub fn reset(&mut self) -> Result<&Vec<f32>> {
        match &mut self.strings {
            Some(rig) => rig.reset()?,
            None => self.instrument.reset(),
        }
        let _mss_loss = self.listen()?;
        if self.strings.is_some() {
            self.instrument.set_measured(&self.instrument_measurements);
        }
        let _obs = compute_observation(
            &mut self.obs_vec,
            &self.mssl,
            &self.instrument_measurements,
            self.strings.as_ref().map_or(&[], |rig| rig.extras()),
            &mut self.log_filter_bank_env,
            &mut self.log_filter_bank_instr,
            &self.config);
        self.step_count = 0; 
        Ok(&self.obs_vec) 
    }

    // One chunk of audio, measured, and the spectral reward for it. When no string can be heard,
    // or a live target isn't arriving, the result would say nothing about what the agent did,
    // so it waits here until there's sound again. Nothing else runs meanwhile, so the motors hold still, no silent step is
    // recorded and no training update happens. It keeps asking SuperCollider to start the
    // strings, in case the patch was restarted. A stop request ends the wait.
    fn listen(&mut self) -> Result<f32> {
        let mut silent_since: Option<Instant> = None;
        let mut last_asked: Option<Instant> = None;
        let live_target = self.target_is_live();
        loop {
            let chunks = self.audio.render(&self.target.state, &self.instrument.state)?;
            let loss = self.mssl.get_loss(chunks.target_mix, chunks.instrument_mix);
            self.target_rms = rms(chunks.target_mix);
            self.instrument_measurements.update(&mut self.pitch_tracker, chunks.instrument_strings, self.config.fft.audio_chunk_size)?;
            let Some(rig) = &self.strings else {
                return Ok(loss);
            };
            let signal = rig.check_for_signal(&self.instrument_measurements)
                .and_then(|()| check_target_signal(live_target, self.target_rms, &self.config));
            match signal {
                Ok(()) => {
                    if let Some(started) = silent_since {
                        let waited = started.elapsed().as_secs_f32();
                        eprintln!("Sound is back after {waited:.0} s. Carrying on");
                    }
                    return Ok(loss);
                }
                Err(_) if rig.stop_requested() => return Ok(loss),
                Err(error) => {
                    if silent_since.is_none() {
                        eprintln!("Warning: {error}. Holding the motors and training until there's sound");
                        silent_since = Some(Instant::now());
                    }
                    if last_asked.is_none_or(|time| time.elapsed() >= ASK_FOR_SOUND_INTERVAL) {
                        rig.ask_for_sound()?;
                        last_asked = Some(Instant::now());
                    }
                }
            }
        }
    }

    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// True when the target is live audio from SuperCollider rather than partials drawn here.
    pub fn target_is_live(&self) -> bool {
        self.config.env.target_source == TargetSource::Live
    }

    /// The target's partials (frequencies, amplitudes), when they're known. A live target has none:
    /// only what the peak analysis of its audio finds, which is for us to read, never the agent.
    pub fn known_target(&self) -> Option<(&[f32], &[f32])> {
        (!self.target_is_live()).then(|| (self.target.get_frequencies(), self.target.get_amplitudes()))
    }

    /// Carries on the step count from a checkpoint.
    pub fn set_total_steps(&mut self, total_steps: usize) {
        self.total_steps = total_steps;
    }

    /// Steps take long enough here for someone to follow them, so they're printed and logged.
    pub fn is_real_time(&self) -> bool {
        self.strings.is_some() || !self.config.headless
    }

    /// What happened in the step just taken, or `None` when training isn't in real time.
    pub fn step_report(&mut self, episode: usize, reward: f32, step_secs: f32) -> Option<StepLogger> {
        if !self.is_real_time() {
            return None;
        }
        let (target_db, target_peaks) = if self.target_is_live() {
            let target_db = 20.0 * self.target_rms.max(1e-9).log10();
            let (frequencies, amplitudes) = self.measure_target();
            let mut peaks: Vec<(f32, f32)> = frequencies.iter().copied().zip(amplitudes.iter().copied())
                .filter(|(frequency, _)| *frequency > 0.0).collect();
            // Loudest first
            peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
            (Some(target_db), peaks.iter().map(|(frequency, _)| *frequency).collect())
        } else {
            (None, Vec::new())
        };
        let measured = &self.instrument_measurements;
        let num_strings = measured.frequencies.len();
        let (positions, moves, limited, motor_events) = match &mut self.strings {
            Some(rig) => {
                let motor_events = rig.take_motor_events();
                let (moves, limited) = rig.latest_moves();
                (rig.positions(), moves.to_vec(), limited.to_vec(), motor_events)
            }
            None => (Vec::new(), vec![0; num_strings], vec![false; num_strings], Vec::new()),
        };
        let pitch_jumped = (0..num_strings).map(|string| {
            let (before, after) = (self.last_frequencies[string], measured.frequencies[string]);
            moves[string] == 0 && before > 0.0 && after > 0.0 && (1200.0 * (after / before).log2()).abs() > PITCH_JUMP_CENTS
        }).collect();
        self.last_frequencies.copy_from_slice(&measured.frequencies);
        let parts = self.mssl.last_parts();
        Some(StepLogger {
            episode,
            step: self.step_count,
            episode_horizon: self.config.env.episode_horizon,
            total_steps: self.total_steps,
            reward,
            loss: self.last_loss,
            wasserstein: parts.wasserstein,
            level: parts.level,
            mssl: parts.mssl,
            penalty: -self.last_loss - reward,
            step_secs,
            frequencies: measured.frequencies.clone(),
            rms: measured.rms.clone(),
            confidences: measured.confidences.clone(),
            pitch_jumped,
            positions,
            moves,
            limited,
            motor_events,
            target_db,
            target_peaks,
        })
    }

    /// The motor reset this episode started with, if there was one.
    pub fn take_reset_report(&mut self, episode: usize) -> Option<ResetLogger> {
        let mut report = self.strings.as_mut()?.take_reset_report()?;
        report.episode = episode;
        Some(report)
    }

    pub fn measure_target(&mut self) ->(&[f32], &[f32]){
        let num_bins = self.mssl.get_cutoff_bin();
        let (frequencies, amps) = 
        self.peak_analysis.freqs_amps(&self.mssl.get_magnitudes_target()[..num_bins], &self.config);
        (frequencies, amps)
    }

    pub fn get_instrument_measurements(&self) -> &InstrumentMeasurements {
        &self.instrument_measurements
    }

    /// How many actions there are per oscillator or string: a second one is optional.
    pub fn get_actions_per_string(&self) -> usize {
        match &self.strings {
            Some(rig) => rig.actions_per_string(),
            None if self.config.env.learn_amplitude => 2,
            None => 1,
        }
    }

    pub fn get_action_len(&self) -> usize {
        self.config.env.k * self.get_actions_per_string()
    }

    pub fn string_rig(&self) -> Option<&StringRig> {
        self.strings.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn string_rig_mut(&mut self) -> Option<&mut StringRig> {
        self.strings.as_mut()
    }

    pub fn get_obs_len(&self) -> usize{
        self.obs_vec.len()
    }

    pub fn step(&mut self, action: &Vec<f32>, gates: &Vec<f32>) -> Result<(&Vec<f32>, f32, f32, f32, (bool, bool))> {
        let (action_overshoot, margin_overshoot) = match &mut self.strings {
            Some(rig) => (rig.step(action, gates)?, 0.0),
            None => self.instrument.step(action, &gates),
        };
        let loss = self.listen()?;
        self.last_loss = -loss;
        if let Some(rig) = &mut self.strings {
            rig.check_pitch_followed(&self.instrument_measurements);
            self.instrument.set_measured(&self.instrument_measurements);
        }
        let movement_penalty = gates.iter().sum::<f32>() * self.config.reward.movement_penalty;
        let overshoot_penalty = action_overshoot * self.config.reward.boundary_penalty;
        let margin_overshoot_penalty = margin_overshoot * self.config.reward.margin_overshoot_penalty;
        let combined_loss = loss - movement_penalty - overshoot_penalty - margin_overshoot_penalty;
        let _obs = compute_observation(
            &mut self.obs_vec,
            &self.mssl,
            &self.instrument_measurements,
            self.strings.as_ref().map_or(&[], |rig| rig.extras()),
            &mut self.log_filter_bank_env,
            &mut self.log_filter_bank_instr,
            &self.config);
        self.step_count += 1;
        self.total_steps += 1;
        let terminated = false;
        let truncated = self.step_count >= self.config.env.episode_horizon;
        Ok((&self.obs_vec, combined_loss, action_overshoot, margin_overshoot, (terminated, truncated)))
    }
 

    pub fn get_cutoff_bin(&self) -> usize {
        self.mssl.get_cutoff_bin()
    }

    pub fn get_log_filter_bank_len(&self) -> usize {
        self.log_filter_bank_env.get_log_filter_bank_len()
    }
}

    fn compute_observation(
        obs_vec: &mut Vec<f32>, 
        mssl: &SpectralLoss,
        measurements: &InstrumentMeasurements,
        extras: &[f32],
        log_filter_bank_env: &mut LogFilterbank,
        log_filter_bank_instr: &mut LogFilterbank, 
        config: &Config) { 

        let obs_env = log_filter_bank_env.log_filter_bank(&mssl.get_magnitudes_target()[0..].to_vec()).to_vec();
        let obs_instr = log_filter_bank_instr.log_filter_bank(&mssl.get_magnitudes_instrument()[0..].to_vec()).to_vec();
        //Add both the target and instrument to the observation
        for i in 0..obs_env.len() {
            obs_vec[i] = obs_env[i];
            obs_vec[i + obs_env.len()] = obs_instr[i];
        }

        // A sine's RMS is its amplitude / sqrt(2), so the amplitude bounds scale the same way.
        // The floor keeps a silent string out of ln(0)
        let rms_min = config.env.amp_min / std::f32::consts::SQRT_2;
        let rms_max = config.env.amp_max / std::f32::consts::SQRT_2;
        for i in 0..config.env.k {
            let idx = i * 2 + (log_filter_bank_env.get_log_filter_bank_len() * 2);
            obs_vec[idx] = normalize_log(measurements.frequencies[i], config.env.freq_min_hz, config.env.freq_max_hz);
            obs_vec[idx + 1] = normalize_log(measurements.rms[i].max(config.reward.eps), rms_min, rms_max);
        }
        let extras_start = log_filter_bank_env.get_log_filter_bank_len() * 2 + config.env.k * 2;
        obs_vec[extras_start..].copy_from_slice(extras);
    }

impl Instrument {
    pub fn new(config: &Config, freq_min_marg_bound: f32, freq_max_marg_bound: f32) -> Self {
        let dim = config.env.k * 2;
        let random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed + 1)
        } else {
            rand::make_rng()
        };

        // Frequencies and amplitudes start at 0; they are set in reset()
        let state = vec![0.0_f32; dim];
        let frequencies = vec![0.0_f32; config.env.k];
        let amplitudes = vec![0.0_f32; config.env.k];

        Self {
            frequencies,
            amplitudes,
            config: config.clone(),
            state,
            random_generator,
            freq_min_marg_bound: freq_min_marg_bound,
            freq_max_marg_bound: freq_max_marg_bound,
        }
    }

    pub fn reset(&mut self) {
        self.state = random_state(
            &mut self.random_generator,
            self.state.len(),
            &self.config.env,
            self.freq_min_marg_bound,
            self.freq_max_marg_bound
        );
        split_state(&self.state, &mut self.frequencies, &mut self.amplitudes);
    }

    // Applies the action to the state; the audio for the new state comes from the AudioBackend
    pub fn step(&mut self, action: &Vec<f32>, gates: &Vec<f32>) -> (f32, f32) {
        // Without amplitude learning there are only the frequency actions, in the even state slots
        let state_slots_per_action = if self.config.env.learn_amplitude { 1 } else { 2 };
        debug_assert_eq!(
            action.len() * state_slots_per_action,
            self.state.len(),
            "action/state length mismatch"
        );

        let mut action_overshoot = 0.0_f32;

        for (action_slot, a) in action.iter().enumerate() {
            if gates[action_slot] == 0.0 {continue}
            let i = action_slot * state_slots_per_action;
            self.state[i] = if i % 2 == 0 {
                let (clamped_action, overshoot) =
                apply_action_slot(
                    self.state[i],
                    *a,
                    self.config.env.freq_pct_ceiling,
                    self.config.env.freq_min_hz,
                    self.config.env.freq_max_hz,
                );
                action_overshoot += overshoot;
                clamped_action
            } else {
                let (clamped_action, overshoot) =
                apply_action_slot(
                    self.state[i],
                    *a,
                    self.config.env.amp_pct_ceiling,
                    self.config.env.amp_min,
                    self.config.env.amp_max,
                );
                action_overshoot += overshoot;
                clamped_action
            };
        }

        split_state(&self.state, &mut self.frequencies, &mut self.amplitudes);

        let margin_overshoot = margin_overshoot(&self.state,self.freq_min_marg_bound, self.freq_max_marg_bound);

        (action_overshoot, margin_overshoot)
    }

    // Real strings: they have no state to set, so the logs get what was measured instead
    fn set_measured(&mut self, measurements: &InstrumentMeasurements) {
        self.frequencies.copy_from_slice(&measurements.frequencies);
        for (amplitude, rms) in self.amplitudes.iter_mut().zip(&measurements.rms) {
            *amplitude = rms * std::f32::consts::SQRT_2;
        }
    }

    pub fn get_frequencies(&self) -> &[f32] {
        &self.frequencies
    }

    pub fn get_amplitudes(&self) -> &[f32] {
        &self.amplitudes
    }
}

impl Target {
    /// Replaces the target, for carrying on with the one a checkpoint was trained on.
    pub fn set(&mut self, frequencies: &[f32], amplitudes: &[f32]) -> Result<()> {
        ensure!(
            frequencies.len() == self.frequencies.len() && amplitudes.len() == self.amplitudes.len(),
            "the target has {} partials here, but {} were given",
            self.frequencies.len(),
            frequencies.len()
        );
        self.state = frequencies.iter().zip(amplitudes).flat_map(|(frequency, amplitude)| [*frequency, *amplitude]).collect();
        split_state(&self.state, &mut self.frequencies, &mut self.amplitudes);
        Ok(())
    }

    pub fn new(config: &Config, freq_min_marg_bound: f32, freq_max_marg_bound: f32) -> Self {
        let dim = config.env.k * 2;
        let random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed)
        } else {
            rand::make_rng()
        };

        // Frequencies and amplitudes start at 0; they are set in reset()
        let state = vec![0.0_f32; dim];
        let frequencies = vec![0.0_f32; config.env.k];
        let amplitudes = vec![0.0_f32; config.env.k];
        let frequencies_measured = vec![0.0_f32; config.env.k];
        let amplitudes_measured = vec![0.0_f32; config.env.k];

        Self {
            frequencies,
            amplitudes,
            config: config.clone(),
            state,
            random_generator,
            freq_min_marg_bound: freq_min_marg_bound,
            freq_max_marg_bound: freq_max_marg_bound,
        }
    }

    pub fn reset(&mut self) {
        self.state = random_state(
            &mut self.random_generator,
            self.state.len(),
            &self.config.env,
            self.freq_min_marg_bound,
            self.freq_max_marg_bound,
        );
        split_state(&self.state, &mut self.frequencies, &mut self.amplitudes);
    }

    pub fn get_frequencies(&self) -> &[f32] {
        &self.frequencies
    }

    pub fn get_amplitudes(&self) -> &[f32] {
        &self.amplitudes
    }
}

/// Copies an interleaved `[freq_0, amp_0, freq_1, amp_1, ...]` state into separate vectors.
fn split_state(state: &[f32], frequencies: &mut Vec<f32>, amplitudes: &mut Vec<f32>) {
    for (i, slot) in state.chunks_exact(2).enumerate() {
        frequencies[i] = slot[0];
        amplitudes[i] = slot[1];
    }
}


/// Random `[freq_0, amp_0, freq_1, amp_1, ...]` vector, each slot drawn
/// uniformly within its real bound (freq slots in `[freq_min_hz,
/// freq_max_hz]`, amp slots in `[amp_min, amp_max]`).
fn random_state(rng: &mut impl Rng, dim: usize, config: &EnvironmentConfig, min_freq: f32, max_freq: f32) -> Vec<f32> {
    (0..dim)
        .map(|i| {
            if i % 2 == 0 {
                rng.random_range(min_freq.ln()..max_freq.ln())
                    .exp()
            } else {
                rng.random_range(config.amp_min..config.amp_max)
            }
        })
        .collect()
}

/// Scales one state slot into [0, 1] using its configured range.
/// Even slots are frequencies, odd slots are amplitudes.
// fn normalize_slot(i: usize, value: f32, config: &EnvironmentConfig) -> f32 {
//     if i % 2 == 0 {
//         (value.ln() - config.freq_min_hz.ln()) / (config.freq_max_hz.ln() - config.freq_min_hz.ln())
//     } else {
//         (value - config.amp_min) / (config.amp_max - config.amp_min)
//     }
// }

/// One slot's update: `new = clamp(current * (1 + action * pct_ceiling), min, max)`.
/// Same rule the real environment will apply to actual oscillator params.
fn apply_action_slot(current: f32, 
    action: f32, 
    pct_ceiling: f32, 
    min: f32, 
    max: f32) -> (f32, f32) {
    let pct_change = action.clamp(-1.0, 1.0) * pct_ceiling;
    let action = current * (1.0 + pct_change);
    let action_clamped = action.clamp(min, max);
    let overshoot = (action / action_clamped).log2().abs();

    (action_clamped, overshoot)
}

fn margin_overshoot(state: &Vec<f32>, marg_min: f32, marg_max: f32) ->f32 {
    let mut overshoot_sum = 0.0_f32;
    for (i, val) in state.iter().enumerate() {
        if i % 2 == 0 {
            let action_marg_clamped = val.clamp(marg_min, marg_max);
            overshoot_sum += (val / action_marg_clamped).log2().abs();
        }
    }
    overshoot_sum
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

// With a live target, the reward compares the strings with what SuperCollider sends. When nothing
// arrives, normalised spectra of digital silence would make up the reward.
fn check_target_signal(live_target: bool, target_rms: f32, config: &Config) -> Result<()> {
    if live_target && target_rms < TARGET_SILENCE_RMS {
        bail!(
            "no target audio on channel {} of {} (counting from 0, like SuperCollider's buses). Check that \
             SuperCollider is running and \\trainingAudio writes to bus {}",
            config.audio.target_input_channel,
            config.audio.input_device_name.as_deref().unwrap_or("the input device"),
            config.audio.target_input_channel,
        );
    }
    Ok(())
}

        pub fn normalize_log(val: f32, min: f32, max: f32) ->f32{
            (val.ln() - min.ln()) / (max.ln() - min.ln())
        }
