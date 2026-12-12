use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice { Cpu, Metal, Cuda }
/// What the agent plays: the simulated sine oscillators, or the real strings and motors.
#[derive(Debug, PartialEq, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentKind {
    #[default]
    Sines,
    Strings,
}

/// Where the target comes from: partials drawn and synthesized here, or live audio that
/// SuperCollider sends (the double bass, or the room microphone while nobody plays).
#[derive(Debug, PartialEq, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetSource {
    #[default]
    Synth,
    Live,
}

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
    pub motors: MotorConfig,
    pub fft: FftConfig,
    pub device: DeviceChoice,
    pub headless: bool,
    pub random_seed: Option<u64>, // only for tests: without one, every run draws its own target and start positions
    pub log_path: String,
    pub checkpoint_path: String,
    pub checkpoint_every_updates: usize,
    pub strings_checkpoint_every_updates: usize, // updates take hours of playing on the strings, so none go unsaved
    pub resumed_from: Option<String>,            // set by --resume, so the log shows where a run came from
    pub agent: String,
    pub analysis: AnalysisConfig,
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvironmentConfig {
    pub environment: String,
    pub instrument: InstrumentKind,
    pub target_source: TargetSource,
    pub learn_amplitude: bool,   // sines: a second action per oscillator sets its amplitude
    pub learn_string_gain: bool, // strings: a second action per string sets its feedback gain
    pub k: usize, // oscillator count
    pub freq_min_hz: f32,
    pub freq_max_hz: f32,
    pub freq_margin_octaves: f32,
    pub strings_target_min_hz: f32, // on the strings, the target's partials are drawn from this range
    pub strings_target_max_hz: f32,
    pub amp_min: f32,
    pub amp_max: f32,
    pub freq_pct_ceiling: f32, // max |fractional| change per step, e.g. 0.05 = 5%
    pub amp_pct_ceiling: f32,  // max |fractional| change per step, e.g. 0.05 = 5%
    pub step_ms: usize,
    pub glide_ms: usize,
    pub episode_horizon: usize, // Number of steps in an episode
    pub obs_mag_scale_id: usize, // The index of the scale in multiscale spectral analysis to be used for magnitude analysis for other processes (for example peak analysis)
}

#[derive(Debug, Clone,Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RewardConfig {
    pub eps: f32, // For avoing divisions by 0.0
    pub normalize_log_mags: bool,
    /// Weights should sum to 1.0
    pub wasserstein_weight: f32,
    pub rms_weight: f32,
    pub strings_rms_weight: f32, // replaces rms_weight on the strings, whose overall level the agent doesn't control
    pub mssl_weight: f32,
    pub mssl_normalized: bool, // compare the spectra's shapes only, whatever their overall levels. Always on for the strings
    pub movement_penalty: f32, 
    pub boundary_penalty: f32, // Penalty for moving a motor too close to its cw or ccw extreme
    pub margin_overshoot_penalty: f32, 
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub sample_rate: usize,
    pub wavetable_size: usize,
    pub output_device_idx: Option<usize>, // None = system default output device
    pub input_device_idx: Option<usize>,  // None = system default input device
    pub input_device_name: Option<String>, // chosen by name instead, which doesn't change when devices come and go
    pub buffer_size: Option<u32>,         // None = device default buffer size
    pub output_gain: f32,                 // playback level only; the analysis gets the raw signal
    pub string_input_offset: usize,       // 0-based channel of the first string: 0 = input 1 on the interface
    // With a live target, SuperCollider's aggregate device, where BlackHole's 16 channels come first
    pub live_input_device_name: String,
    pub live_string_input_offset: usize, // Fireface input 1 on the aggregate
    pub target_input_channel: usize,     // 0-based channel with SuperCollider's training audio, the same number as its Out.ar bus
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MotorConfig {
    pub ports: Vec<String>,            // in any order: each board identifies itself
    pub baud_rate: u32,
    pub speed: u32,                    // full steps per second
    pub acceleration: u32,             // full steps per second per second
    pub current_ma: u32,               // RMS motor current
    pub stallguard_threshold: u32,     // a stall is a mean SG_RESULT below this
    pub stallguard_warnings: u32,      // consecutive low readings before stopping
    pub idle_powerdown: bool,          // If true (default), motors shut off their holding current when idle.
    pub max_moving_per_board: usize,   // further moves on a board wait for a free slot
    pub min_start_gap_secs: f32,       // minimum time between move starts on a board, so ramps don't overlap
    pub long_move_start_gap_secs: f32, // homing and start positions: the wait between long moves starting, on either board
    pub boot_timeout_secs: f32,
    pub move_timeout_margin_secs: f32, // added to twice the expected move time
    pub stop_timeout_secs: f32,        // how long to wait for a stopped move's report
    pub motor_range: Vec<u32>,         // per string: full steps from the CW stop to too slack to sound
    pub cw_safety_margin: u32,         // keep-out distance from the CW stop, in full steps
    pub ccw_safety_margin: u32,        // keep-out distance from the slack end, in full steps
    pub home_escape_steps: u32,        // how far homing backs off the stop; also where CCW moves keep StallGuard on
    pub home_tolerance_steps: u32,     // how closely a second stall must agree with the first
    pub jam_back_off_steps: u32,       // at a physical reset, how far a jammed string backs off before homing again
    pub release_steps: u32,            // position_motors' 'release': how far each motor turns CCW from home, to take the strings off
    pub lost_travel_steps: u32,        // how far training may move a string whose position is unknown, either way
    pub home_every_episodes: usize,    // physical reset interval; 0 = only at startup and after faults
    pub min_move_steps: u32,           // the smallest move per step when a string's gate is open, in full steps
    pub max_move_steps: u32,           // the largest move per step, at a full action, in full steps
    pub move_size_exponent: f32,       // how the action's size spreads over min..max: 1 = evenly, 2 = squared, favouring small moves
    pub settle_ms: u64,                // wait after moves before analysing the strings
    pub signal_wait_secs: f32,         // at startup, how long the strings get to start sounding before giving up
    pub start_extents: Vec<(u32, u32)>, // per string: random start range (CCW, CW) around mid-travel, in full steps
    pub string_gain_min: f32,
    pub string_gain_max: f32,
    pub supercollider_address: String,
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
    // The share of gates the policy starts with open and is gently pulled towards, in place of a
    // plain entropy bonus. At 0.5 the pull is the same as the entropy bonus
    pub gate_open_share: f32,
    pub strings_gate_open_share: f32, // replaces gate_open_share on the strings: fewer motors moving at once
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
                instrument: InstrumentKind::Sines,
                target_source: TargetSource::Synth,
                learn_amplitude: true,
                learn_string_gain: false,
                k: 8,
                freq_min_hz: 20.0,
                freq_max_hz: 8000.0,
                freq_margin_octaves: 0.5,
                strings_target_min_hz: 40.0,
                strings_target_max_hz: 1000.0,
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
                strings_rms_weight: 0.0,
                mssl_weight: 0.05,
                mssl_normalized: false,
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
                gate_open_share: 0.5,
                strings_gate_open_share: 0.3,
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
                input_device_idx: None,
                input_device_name: None,
                buffer_size: None,
                output_gain: 0.1,
                string_input_offset: 0,
                live_input_device_name: "Blackhole16_FirefaceUFXIII".to_string(),
                live_string_input_offset: 16,
                target_input_channel: 0,
            },

            motors: MotorConfig {
                ports: vec!["/dev/cu.usbserial-0001".to_string(), "/dev/cu.usbserial-3".to_string()],
                baud_rate: 115200,
                speed: 200,
                acceleration: 400,
                current_ma: 1200,
                stallguard_threshold: 150,
                stallguard_warnings: 5,
                idle_powerdown: true,
                max_moving_per_board: 2,
                min_start_gap_secs: 0.0,
                long_move_start_gap_secs: 2.0,
                boot_timeout_secs: 10.0,
                move_timeout_margin_secs: 1.0,
                stop_timeout_secs: 2.0,
                motor_range: vec![8500, 8500, 8500, 8500, 9000, 9000, 9000, 9000],
                cw_safety_margin: 200,
                ccw_safety_margin: 200,
                home_escape_steps: 400,
                home_tolerance_steps: 150,
                jam_back_off_steps: 2000,
                release_steps: 21000,
                lost_travel_steps: 1000,
                home_every_episodes: 4,
                min_move_steps: 20,
                max_move_steps: 200,
                move_size_exponent: 2.0,
                settle_ms: 1000,
                signal_wait_secs: 10.0,
                start_extents: vec![(1000, 2000), (2500, 3500), (2500, 3500), (2500, 3500), (2500, 3500), (2500, 3500), (2500, 3500), (2500, 3500)],
                string_gain_min: 0.25,
                string_gain_max: 1.0,
                supercollider_address: "127.0.0.1:2222".to_string(),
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
            random_seed: None,
            log_path: "stats/logs".to_string(),
            checkpoint_path: "stats/checkpoints".to_string(),
            checkpoint_every_updates: 200,
            strings_checkpoint_every_updates: 1,
            resumed_from: None,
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
