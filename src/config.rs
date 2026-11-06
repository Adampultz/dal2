use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice { Cpu, Metal, Cuda }
#[derive(Debug, PartialEq, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LrSchedule { 
    #[default]
    Linear,  
    KlAdaptive }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub env: EnvironmentConfig,
    pub reward: RewardConfig,
    pub ppo: PpoConfig,
    pub nn: NnConfig,
    pub audio: AudioConfig,
    pub fft: FftConfig,
    pub device: DeviceChoice,
    pub headless: bool,
    pub random_seed: Option<u64>,
    pub log_path: String,
    pub agent: String,
    pub analysis: AnalysisConfig,
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvironmentConfig {
    pub environment: String,
    pub k: usize, // oscillator count
    pub freq_min_hz: f32,
    pub freq_max_hz: f32,
    pub freq_margin_octaves: f32,
    pub amp_min: f32,
    pub amp_max: f32,
    pub freq_pct_ceiling: f32, // max |fractional| change per step, e.g. 0.05 = 5%
    pub amp_pct_ceiling: f32,  // max |fractional| change per step, e.g. 0.05 = 5%
    pub step_ms: usize,
    pub glide_ms: usize,
    pub episode_horizon: usize,
    pub obs_mag_scale_id: usize,
}

#[derive(Debug, Clone,Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RewardConfig {
    pub eps: f32,
    pub normalize_log_mags: bool,
    pub wasserstein_weight: f32,
    pub rms_weight: f32,
    pub mssl_weight: f32,
    pub movement_penalty: f32,
    pub boundary_penalty: f32,
    pub margin_overshoot_penalty: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub sample_rate: usize,
    pub wavetable_size: usize,
    pub output_device_idx: Option<usize>, // None = system default output device
    pub buffer_size: Option<u32>,         // None = device default buffer size
    pub output_gain: f32,                 // playback level only; the analysis gets the raw signal
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalysisConfig {
    pub yin_dip_thresh: f32,                // playback level only; the analysis gets the raw signal
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FftConfig {
    pub fft_scales: Vec<usize>,
    pub audio_chunk_size: usize,
    pub hop_size_divisor: usize,
    pub cutoff_freq: f32,
    pub envelope_width: f32,
    pub envelope_minimum_bins: usize,
    pub minimum_contrast_db: f32,
    pub absolute_floor_db: f32,
    pub minimum_spacing_cents: f32,
    pub minimum_spacing_bins: usize,
    pub num_bands_per_octave: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PpoConfig {
    pub actor_learning_rate: f64,
    pub critic_learning_rate: f64,
    pub lr_min_ratio: Option<f64>,
    pub lr_schedule: LrSchedule,
    pub target_kl: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_epsilon: f32,
    pub entropy_coeff: f32,
    pub target_entropy_per_dim: f32,
    pub gate_entropy_coeff: f32,
    pub value_coeff: f32,
    pub rollout_steps: usize,
    pub num_epochs: usize,
    pub minibatch: usize,
    pub total_timesteps: usize,
    pub max_grad_norm: Option<f32>,
    pub advantage_normalization: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NnConfig {
    pub hidden_sizes: Vec<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            agent: "Sine oscillators".to_string(),

            env: EnvironmentConfig {
                environment: "Sine oscillators".to_string(),
                k: 7,
                freq_min_hz: 20.0,
                freq_max_hz: 8000.0,
                freq_margin_octaves: 0.5,
                amp_min: 0.1,
                amp_max: 1.0,
                freq_pct_ceiling: 0.05,
                amp_pct_ceiling: 0.05,
                step_ms: 1000,
                glide_ms: 50,
                episode_horizon: 256,
                obs_mag_scale_id: 3,
            },

            analysis: AnalysisConfig { 
                yin_dip_thresh: 0.12,
            },

            reward: RewardConfig {
                eps: 1e-5,
                normalize_log_mags: true,
                wasserstein_weight: 0.75,
                rms_weight: 0.2,
                mssl_weight: 0.05,
                movement_penalty: 0.005,
                boundary_penalty: 0.5,
                margin_overshoot_penalty: 0.5,
            },

            ppo: PpoConfig {
                actor_learning_rate: 3e-4,
                critic_learning_rate: 1e-3,
                lr_min_ratio: Some(0.1),
                lr_schedule:  LrSchedule::KlAdaptive,
                target_kl: 0.01,
                gamma: 0.99,
                gae_lambda: 0.95,
                clip_epsilon: 0.2,
                entropy_coeff: 0.04,
                target_entropy_per_dim: -0.5,
                gate_entropy_coeff: 0.001,
                value_coeff: 0.5,
                rollout_steps: 2048,
                num_epochs: 10,
                minibatch: 64,
                total_timesteps: 1000000000,
                max_grad_norm: Some(0.5),
                advantage_normalization: true,
            },

            nn: NnConfig {
                hidden_sizes: vec![64, 64],
            },

            audio: AudioConfig {
                sample_rate: 48000,
                wavetable_size: 4096,
                output_device_idx: None,
                buffer_size: None,
                output_gain: 0.1,
            },

            fft: FftConfig { 
                fft_scales: vec![512, 1024, 2048, 4096],
                audio_chunk_size: 8192,
                hop_size_divisor: 4,
                cutoff_freq: 8000.0,
                envelope_width: 0.25,
                minimum_contrast_db: 6.0,
                absolute_floor_db: -60.0,
                envelope_minimum_bins: 15,
                minimum_spacing_cents: 50.0,
                minimum_spacing_bins: 3,
                num_bands_per_octave: 12, 
            },
            
            headless: true,
            device: DeviceChoice::Cpu,
            random_seed: Some(214),
            log_path: "stats/logs".to_string(),
        }
    }
}

impl Config {
    pub fn load(path: &str) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config file at {path}"))?;
        let config: Self = toml::from_str(&contents)
            .with_context(|| format!("failed to parse config file at {path}"))?;
        Ok(config)
    }
}
