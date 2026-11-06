use serde::{Serialize, Deserialize};
use std::{fs::File, io::{BufWriter, Write},time::Instant,
};
use crate::config::Config;
use std::env;
use chrono::Local;

pub struct MainLog {
    pub writer: BufWriter<File>,
    pub run_start: Instant,
    log_file_name: String,
}

#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RolloutLogger {
    pub mean_reward: f32,
    pub value_loss: f32,
    pub policy_loss: f32,
    pub entropy_continuous: f32,
    pub entropy_gates: f32,
    pub policy_gradient_norms: f32,
    pub value_gradient_norms: f32,
    pub policy_grad_clip_fraction: f32,
    pub value_grad_clip_fraction: f32,
    pub open_gate_share_freq: f32,
    pub open_gate_share_amp: f32,
    pub actor_lr: f64,
    pub critic_lr: f64,
    pub instrument_frequencies: Vec<f32>,
    pub instrument_amplitudes: Vec<f32>,
    pub target_frequencies: Vec<f32>,
    pub target_amplitudes: Vec<f32>,
    pub target_frequencies_measured: Vec<f32>,
    pub target_amplitudes_measured: Vec<f32>,
    pub mean_action_overshoot: f32,
    pub mean_margin_overshoot: f32,
    pub kl_divergence_mean: f32,
    pub kl_div_clip_frac_mean: f32,
    pub entropy_coeff: f32,
    pub entropy_per_dim: f32,
    pub episode: usize,
}

#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EpisodeLogger {
    pub episode: usize,
    pub start_freqs: Vec<f32>,
    pub end_freqs: Vec<f32>, 
    pub target_freq: Vec<f32>,
    pub start_amps: Vec<f32>,
    pub end_amps: Vec<f32>,
    pub target_amps: Vec<f32>,
    pub target_frequencies_measured: Vec<f32>,
    pub target_amplitudes_measured: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
pub struct StepLogger {

}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LogEntry {
    Config(Config),
    RollOut(RolloutLogger),
    Episode(EpisodeLogger),
}

impl MainLog {
    pub fn new(config: &Config) -> std::io::Result<Self> {
        let local_dir = env::current_dir()?;
        let local_log_dir = local_dir.join(config.log_path.clone());
        
        if let Some(_parent) = local_log_dir.parent() {
            std::fs::create_dir_all(&local_log_dir)?;
        }

        let time = Local::now();
        let time_formatted = format!("{}{ext}", time.format("%Y-%m-%d-%H-%M-%S"), ext = ".json");
        let file_name = local_log_dir.join(time_formatted);
        let file = File::create(&file_name)?;
        let log_file_name_string = file_name.display().to_string();
        let now = Instant::now();

        let mut logger = Self {
           writer: BufWriter::new(file),
           run_start: now,
           log_file_name: log_file_name_string,
        };

        let entry = LogEntry::Config(config.clone());
        let json = serde_json::to_string(&entry).expect("Failed to serialize config");
        writeln!(logger.writer, "{}", json)?;
        logger.writer.flush()?;

        Ok(logger)
    }

    pub fn log_rollout(&mut self, entry: RolloutLogger) -> std::io::Result<()> {
        let log_entry = LogEntry::RollOut(entry);
        let json = serde_json::to_string(&log_entry).expect("Failed to serialize config");
        writeln!(self.writer, "{}", json)?;
        self.writer.flush()?;
        Ok(())
    }

     pub fn log_episode(&mut self, entry: EpisodeLogger) -> std::io::Result<()> {
        let log_entry = LogEntry::Episode(entry);
        let json = serde_json::to_string(&log_entry).expect("Failed to serialize config");
        writeln!(self.writer, "{}", json)?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn log_path(&self) ->String {
        self.log_file_name.clone()
    }
}