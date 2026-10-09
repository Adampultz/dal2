use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice { Cpu, Metal, Cuda }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub env: EnvironmentConfig,
    pub reward: RewardConfig,
    pub ppo: PpoConfig,
    pub nn: NnConfig,
    pub audio: AudioConfig,
    pub fft: FftConfig,
    pub device: DeviceChoice,
    pub random_seed: Option<u64>,
    pub log_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentConfig {
    pub k: usize, // oscillator count
    pub freq_min_hz: f32,
    pub freq_max_hz: f32,
    pub amp_min: f32,
    pub amp_max: f32,
    pub freq_pct_ceiling: f32, // max |fractional| change per step, e.g. 0.05 = 5%
    pub amp_pct_ceiling: f32,  // max |fractional| change per step, e.g. 0.05 = 5%
    pub step_ms: usize,
    pub glide_ms: usize,
    pub episode_horizon: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardConfig {
    pub eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub sample_rate: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FftConfig {
    pub fft_scales: Vec<usize>,
    pub audio_chunk_size: usize,
    pub hop_size_divisor: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpoConfig {
    pub actor_learning_rate: f64,
    pub critic_learning_rate: f64,
    pub lr_min_ratio: Option<f64>,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_epsilon: f32,
    pub entropy_coeff: f32,
    pub value_coeff: f32,
    pub rollout_steps: usize,
    pub num_epochs: usize,
    pub minibatch: usize,
    pub total_timesteps: usize,
    pub max_grad_norm: Option<f32>,
    pub advantage_normalization: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NnConfig {
    pub hidden_sizes: Vec<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            env: EnvironmentConfig {
                k: 8,
                freq_min_hz: 20.0,
                freq_max_hz: 8000.0,
                amp_min: 0.001,
                amp_max: 1.0,
                freq_pct_ceiling: 0.05,
                amp_pct_ceiling: 0.05,
                step_ms: 1000,
                glide_ms: 50,
                episode_horizon: 1024,
            },

            reward: RewardConfig {
                eps: 1e-5,
            },

            ppo: PpoConfig {
                actor_learning_rate: 3e-4,
                critic_learning_rate: 1e-3,
                lr_min_ratio: Some(0.1),
                gamma: 0.99,
                gae_lambda: 0.95,
                clip_epsilon: 0.2,
                entropy_coeff: 0.001,
                value_coeff: 0.5,
                rollout_steps: 256,
                num_epochs: 10,
                minibatch: 64,
                total_timesteps: 3000000,
                max_grad_norm: Some(0.5),
                advantage_normalization: true,
            },

            nn: NnConfig {
                hidden_sizes: vec![64, 64],
            },

            audio: AudioConfig {
                sample_rate: 48000,
            },

            fft: FftConfig { 
                fft_scales: vec![512, 1024, 2048, 4096],
                audio_chunk_size: 8092,
                hop_size_divisor: 4,
            },
            
            device: DeviceChoice::Cpu,
            random_seed: Some(244),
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
