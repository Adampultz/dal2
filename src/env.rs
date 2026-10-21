use crate::config::{Config, EnvironmentConfig};
use crate::spectral_loss::SpectralLoss;
use crate::spectrum::LogFilterbank;
use crate::wavetable_oscillators::SineOscBank;
use anyhow::Result;
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};


pub trait Env {
    fn reset(&mut self) -> Result<Vec<f32>>;
    fn step(&mut self, action: Vec<f32>) -> Result<(Vec<f32>, f32, bool)>;
}

pub struct Instrument {
    oscillator_bank: SineOscBank,
    config: Config,
    state: Vec<f32>,
    random_generator: StdRng,
    freq_min_marg_bound: f32,
    freq_max_marg_bound: f32,
}

pub struct Target {
    oscillator_bank: SineOscBank,
    config: Config,
    state: Vec<f32>,
    random_generator: StdRng,
    freq_min_marg_bound: f32,
    freq_max_marg_bound: f32,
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
}

impl EnvHandler{
    pub fn new(config: &Config) -> Self{
        let freq_min_marg_bound = config.env.freq_min_hz * 2.0_f32.powf(config.env.freq_margin_octaves);
        let freq_max_marg_bound = config.env.freq_max_hz / 2.0_f32.powf(config.env.freq_margin_octaves);
        let instrument = Instrument::new(config, freq_min_marg_bound, freq_max_marg_bound);
        let mut target = Target::new(config, freq_min_marg_bound, freq_max_marg_bound);
        let mssl = SpectralLoss::new(config);
        let log_filter_bank_env = LogFilterbank::new(&config, config.fft.fft_scales[config.env.obs_mag_scale_id]);
        let log_filter_bank_instr = LogFilterbank::new(&config, config.fft.fft_scales[config.env.obs_mag_scale_id]);
        let obs_vec = vec![0.0_f32; (log_filter_bank_env.get_log_filter_bank_len() * 2) + config.env.k * 2];
        let _ = target.reset();

        Self { 
            instrument,
            target, 
            mssl, 
            step_count: 0, 
            config: config.clone(),
            log_filter_bank_env,
            log_filter_bank_instr,
            obs_vec,
        }
    }

    pub fn reset(&mut self) -> Result<&Vec<f32>> {
        let instrument_audio_chunk = self.instrument.reset()?;
        let target_audio_chunk = self.target.step()?;
        let _mss_loss = self.mssl.get_loss(target_audio_chunk, instrument_audio_chunk);  
        let _obs = compute_observation(
            &mut self.obs_vec,
            &self.mssl,
            &self.instrument,
            &mut self.log_filter_bank_env,
            &mut self.log_filter_bank_instr,
            &self.config.env);
        // let obs_env = self.log_filter_bank_env.log_filter_bank(&self.mssl.get_magnitudes_target()[0..].to_vec()).to_vec();
        // let obs_instr = self.log_filter_bank_instr.log_filter_bank(&self.mssl.get_magnitudes_instrument()[0..].to_vec()).to_vec();
        // //Add both the target and instrument to the observation
        // for i in 0..obs_env.len() {
        //     self.obs_vec[i] = obs_env[i];
        //     self.obs_vec[i + obs_env.len()] = obs_instr[i];
        // }

        // for i in 0..self.config.env.k {
        //     let idx = i * 2 + (self.log_filter_bank_env.get_log_filter_bank_len() * 2);
        //     self.obs_vec[idx] = self.normalize_log(self.instrument.get_frequencies()[i], self.config.env.freq_min_hz, self.config.env.freq_max_hz);
        //     self.obs_vec[idx + 1] = self.normalize_log(self.instrument.get_amplitudes()[i], self.config.env.amp_min, self.config.env.amp_max);
        // }
        self.step_count = 0; 
        Ok(&self.obs_vec) 
    }

    pub fn get_obs_len(&self) -> usize{
        self.obs_vec.len()
    }

    pub fn step(&mut self, action: &Vec<f32>, gates: &Vec<f32>) -> Result<(&Vec<f32>, f32, f32, f32, (bool, bool))> {
        let (instrument_audio_chunk, action_overshoot, margin_overshoot) = self.instrument.step(action, &gates)?;
        let target_audio_chunk = self.target.step()?;
        let loss = self.mssl.get_loss(target_audio_chunk, instrument_audio_chunk);
        let movement_penalty = gates.iter().sum::<f32>() * self.config.reward.movement_penalty;
        let overshoot_penalty = action_overshoot * self.config.reward.boundary_penalty;
        let margin_overshoot_penalty = margin_overshoot * self.config.reward.margin_overshoot_penalty;
        let combined_loss = loss - movement_penalty - overshoot_penalty - margin_overshoot_penalty;
        let _obs = compute_observation(
            &mut self.obs_vec,
            &self.mssl,
            &self.instrument,
            &mut self.log_filter_bank_env,
            &mut self.log_filter_bank_instr,
            &self.config.env);
        self.step_count += 1;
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
        instrument: &Instrument, 
        log_filter_bank_env: &mut LogFilterbank, 
        log_filter_bank_instr: &mut LogFilterbank, 
        config: &EnvironmentConfig) { 
        let obs_env = log_filter_bank_env.log_filter_bank(&mssl.get_magnitudes_target()[0..].to_vec()).to_vec();
        let obs_instr = log_filter_bank_instr.log_filter_bank(&mssl.get_magnitudes_instrument()[0..].to_vec()).to_vec();
        //Add both the target and instrument to the observation
        for i in 0..obs_env.len() {
            obs_vec[i] = obs_env[i];
            obs_vec[i + obs_env.len()] = obs_instr[i];
        }
        for i in 0..config.k {
            let idx = i * 2 + (log_filter_bank_env.get_log_filter_bank_len() * 2);
            obs_vec[idx] = normalize_log(instrument.get_frequencies()[i], config.freq_min_hz, config.freq_max_hz);
            obs_vec[idx + 1] = normalize_log(instrument.get_amplitudes()[i], config.amp_min, config.amp_max);
        }
    }

impl Instrument {
    pub fn new(config: &Config, freq_min_marg_bound: f32, freq_max_marg_bound: f32) -> Self {
        let dim = config.env.k * 2;
        let random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed + 1)
        } else {
            rand::make_rng()
        };

        let state = vec![0.0_f32; dim];
        let frequencies = vec![0.0_f32; config.env.k];
        let amplitudes = vec![0.0_f32; config.env.k];

        // Initialize an oscillator bank with 0 frequencies and amplitudes (they will be set in reset())
        let oscillator_bank = SineOscBank::new(
            frequencies,
            amplitudes,
            config.audio.wavetable_size,
            config.audio.sample_rate,
            config.fft.audio_chunk_size,
        );

        Self {
            oscillator_bank,
            config: config.clone(),
            state,
            random_generator,
            freq_min_marg_bound: freq_min_marg_bound,
            freq_max_marg_bound: freq_max_marg_bound,
        }
    }

    pub fn reset(&mut self) -> Result<&[f32]> {
        self.state = random_state(
            &mut self.random_generator,
            self.state.len(),
            &self.config.env,
            self.freq_min_marg_bound,
            self.freq_max_marg_bound
        );

        self.oscillator_bank.update_state(&self.state);
        let audio_chunk = self.oscillator_bank.get_sample_chunk();
        Ok(audio_chunk)
    }

    pub fn step(&mut self, action: &Vec<f32>, gates: &Vec<f32>) -> Result<(&[f32], f32, f32)> {
        debug_assert_eq!(
            action.len(),
            self.state.len(),
            "action/state length mismatch"
        );

        let mut action_overshoot = 0.0_f32;

        for (i, a) in action.iter().enumerate() {
            if gates[i] == 0.0 {continue}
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

        self.oscillator_bank.update_state(&self.state);

        let margin_overshoot = margin_overshoot(&self.state,self.freq_min_marg_bound, self.freq_max_marg_bound);

        let audio_chunk = self.oscillator_bank.get_sample_chunk();

        Ok((audio_chunk, action_overshoot, margin_overshoot))
    }

    pub fn get_frequencies(&self) -> &[f32] {
        self.oscillator_bank.get_frequencies()
    }

    pub fn get_amplitudes(&self) -> &[f32] {
        self.oscillator_bank.get_amplitudes()
    }
}

impl Target {
    pub fn new(config: &Config, freq_min_marg_bound: f32, freq_max_marg_bound: f32) -> Self {
        let dim = config.env.k * 2;
        let random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed)
        } else {
            rand::make_rng()
        };

        let state = vec![0.0_f32; dim];
        let frequencies = vec![0.0_f32; config.env.k];
        let amplitudes = vec![0.0_f32; config.env.k];
        // Initialize an oscillator bank with 0 frequencies and amplitudes (they will be set in reset())
        let oscillator_bank = SineOscBank::new(
            frequencies,
            amplitudes,
            config.audio.wavetable_size,
            config.audio.sample_rate,
            config.fft.audio_chunk_size,
        );

        Self {
            oscillator_bank,
            config: config.clone(),
            state,
            random_generator,
            freq_min_marg_bound: freq_min_marg_bound,
            freq_max_marg_bound: freq_max_marg_bound,
        }
    }

    pub fn reset(&mut self) -> Result<&[f32]> {
        self.state = random_state(
            &mut self.random_generator,
            self.state.len(),
            &self.config.env,
            self.freq_min_marg_bound,
            self.freq_max_marg_bound,
        );

        self.oscillator_bank.update_state(&self.state);
        let audio_chunk = self.oscillator_bank.get_sample_chunk();
        Ok(audio_chunk)
    }

    pub fn step(&mut self) -> Result<(&[f32])> {
        self.oscillator_bank.update_state(&self.state);
        let audio_chunk = self.oscillator_bank.get_sample_chunk();

        Ok(audio_chunk)
    }

    pub fn get_frequencies(&self) -> &[f32] {
        self.oscillator_bank.get_frequencies()
    }

    pub fn get_amplitudes(&self) -> &[f32] {
        self.oscillator_bank.get_amplitudes()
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

        pub fn normalize_log(val: f32, min: f32, max: f32) ->f32{
            (val.ln() - min.ln()) / (max.ln() - min.ln())
        }
