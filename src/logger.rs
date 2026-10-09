use serde::{Serialize, Deserialize};
use std::{fs::File, io::{BufWriter, Write},time::Instant,
};
use crate::config::Config;
use std::env;
use chrono::Local;

pub struct MainLog {
    pub writer: BufWriter<File>,
    pub run_start: Instant,
}

#[derive(Serialize, Deserialize)]
pub struct RolloutLogger {
    pub mean_reward: f32,
    pub value_loss: f32,
    pub policy_loss: f32,
    pub policy_entropy: f32,
    pub policy_gradient_norms: f32,
    pub value_gradient_norms: f32,
    pub policy_grad_clip_fraction: f32,
    pub value_grad_clip_fraction: f32,
    pub actor_lr: f64,
    pub critic_lr: f64,
    pub episode: usize,
}

#[derive(Serialize, Deserialize)]
pub struct StepLogger {

}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LogEntry {
    Config(Config),
    RollOut(RolloutLogger),
}

impl MainLog {
    pub fn new(config: &Config) -> std::io::Result<Self> {
        let local_dir = env::current_dir()?;
        let local_log_dir = local_dir.join(config.log_path.clone());
        
        if let Some(parent) = local_log_dir.parent() {
            std::fs::create_dir_all(&local_log_dir)?;
        }

        let time = Local::now();
        let time_formatted = format!("{}{ext}", time.format("%Y-%m-%d-%H-%M-%S"), ext = ".json");
        let file_name = local_log_dir.join(time_formatted);
        let file = File::create(file_name)?;
        let now = Instant::now();

        let mut logger = Self {
           writer: BufWriter::new(file),
           run_start: now,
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
}