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
    pub explained_variance: f32,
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
    pub instrument_frequencies_measured: Vec<f32>,
    pub instrument_rms_measured: Vec<f32>,
    pub instrument_confidences_measured: Vec<f32>,
}

/// One step of real-time training. The loss and its parts are weighted, so they add up, and
/// a move counts as positive when it tightens the string.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct StepLogger {
    pub episode: usize,
    pub step: usize,
    pub episode_horizon: usize,
    pub total_steps: usize,
    pub reward: f32,
    pub loss: f32,
    pub wasserstein: f32,
    pub level: f32,
    pub mssl: f32,
    pub penalty: f32,
    pub step_secs: f32,
    pub frequencies: Vec<f32>,
    pub rms: Vec<f32>,
    pub confidences: Vec<f32>,
    /// A big pitch change on a string that didn't move, usually a jump to another harmonic
    pub pitch_jumped: Vec<bool>,
    /// Full steps from the CW stop, `None` if unknown. Empty without motors.
    pub positions: Vec<Option<f32>>,
    pub moves: Vec<i32>,
    pub limited: Vec<bool>,
    /// Re-homing or failures during this step
    pub motor_events: Vec<String>,
    /// A live target's level as recorded, and the peaks found in it, loudest first. Only for us
    /// to read: the agent never sees the peaks
    #[serde(default)]
    pub target_db: Option<f32>,
    #[serde(default)]
    pub target_peaks: Vec<f32>,
}

/// The target this run is matching. Every new run draws its own, so it's logged at the start.
/// A live target has no partials to log.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TargetLogger {
    pub frequencies: Vec<f32>,
    pub amplitudes: Vec<f32>,
}

/// One physical reset: homing every string that's still in use, then going to random starts.
/// Everything is in full steps, and strings with no value didn't get that far.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ResetLogger {
    pub episode: usize,
    pub reset_secs: f32,
    pub outcomes: Vec<String>,
    /// Where each string was believed to be before homing
    pub expected: Vec<Option<f32>>,
    /// How far each string ran before stalling at the stop
    pub stop_found: Vec<Option<f32>>,
    /// How far the check run went before stalling, normally about the distance backed off
    pub check: Vec<Option<f32>>,
    pub start_positions: Vec<Option<f32>>,
    pub motor_events: Vec<String>,
}

impl ResetLogger {
    /// The printout for a reset. `off by` is the stop's distance minus the expected position,
    /// which shows skipped steps, on top of the few dozen steps StallGuard takes to trip.
    pub fn text(&self) -> String {
        let number = |value: &Option<f32>| value.map_or("-".to_string(), |v| format!("{v:.0}"));
        let mut text = format!("=== Motor reset before episode {}: {:.0} s\n", self.episode, self.reset_secs);
        let row = |label: &str, cells: Vec<String>| format!("  {label:<8}{}\n", cells.iter().map(|c| format!("{c:>11}")).collect::<String>());
        text += &row("string", (0..self.outcomes.len()).map(|s| s.to_string()).collect());
        text += &row("homing", self.outcomes.clone());
        text += &row("expected", self.expected.iter().map(number).collect());
        text += &row("stop at", self.stop_found.iter().map(number).collect());
        text += &row("off by", self.expected.iter().zip(&self.stop_found)
            .map(|(expected, found)| match (expected, found) {
                (Some(expected), Some(found)) => format!("{:+.0}", found - expected),
                _ => "-".to_string(),
            })
            .collect());
        text += &row("check", self.check.iter().map(number).collect());
        text += &row("start", self.start_positions.iter().map(number).collect());
        for event in &self.motor_events {
            text += &format!("  ! {event}\n");
        }
        text
    }
}

impl StepLogger {
    /// The printout for one step: a summary line, then a column per string.
    pub fn text(&self) -> String {
        let moved = self.moves.iter().filter(|steps| **steps != 0).count();
        let mut text = format!(
            "ep {}  step {}/{}  total {} | reward {:.3} | loss {:.3}  W {:.3}  level {:.3}  mssl {:.3} | penalty {:.3} | moved {}/{} | {:.1} s\n",
            self.episode, self.step, self.episode_horizon, self.total_steps, self.reward, self.loss, self.wasserstein, self.level, self.mssl,
            self.penalty, moved, self.frequencies.len(), self.step_secs,
        );
        if let Some(target_db) = self.target_db {
            let peaks: Vec<String> = self.target_peaks.iter().map(|hz| format!("{hz:.0}")).collect();
            text += &format!("  target {target_db:.0} dB | peaks, loudest first: {} Hz\n", peaks.join(" "));
        }
        let row = |label: &str, cells: Vec<String>| format!("  {label:<6}{}\n", cells.iter().map(|c| format!("{c:>8}")).collect::<String>());
        text += &row("string", (0..self.frequencies.len()).map(|s| s.to_string()).collect());
        text += &row("Hz", self.frequencies.iter().zip(&self.pitch_jumped)
            .map(|(hz, jumped)| format!("{hz:.1}{}", if *jumped { "*" } else { " " }))
            .collect());
        text += &row("dB", self.rms.iter().map(|rms| format!("{:.0}", 20.0 * rms.max(1e-9).log10())).collect());
        if !self.positions.is_empty() {
            text += &row("pos", self.positions.iter().map(|p| p.map_or("?".to_string(), |p| format!("{p:.0}"))).collect());
            text += &row("move", self.moves.iter().zip(&self.limited)
                .map(|(steps, limited)| match (steps, limited) {
                    (0, _) => ".".to_string(),
                    (steps, true) => format!("{steps:+}L"),
                    (steps, false) => format!("{steps:+}"),
                })
                .collect());
        }
        for event in &self.motor_events {
            text += &format!("  ! {event}\n");
        }
        text
    }
}

/// How far each target partial is from the nearest string, in cents, lowest partial first.
/// Only for us to read: the agent never sees this.
pub fn target_distance_text(target: &[f32], measured: &[f32]) -> String {
    let mut partials = target.to_vec();
    partials.sort_by(f32::total_cmp);
    partials.iter().map(|partial| {
        let nearest = measured.iter().filter(|f| **f > 0.0)
            .map(|f| 1200.0 * (f / partial).log2())
            .min_by(|a, b| a.abs().total_cmp(&b.abs()));
        match nearest {
            Some(cents) => format!("{partial:.0}:{cents:+.0}"),
            None => format!("{partial:.0}:?"),
        }
    }).collect::<Vec<_>>().join(" ")
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LogEntry {
    Config(Config),
    RollOut(RolloutLogger),
    Episode(EpisodeLogger),
    Step(StepLogger),
    Reset(ResetLogger),
    Target(TargetLogger),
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

    pub fn log_step(&mut self, entry: StepLogger) -> std::io::Result<()> {
        let log_entry = LogEntry::Step(entry);
        let json = serde_json::to_string(&log_entry).expect("Failed to serialize step");
        writeln!(self.writer, "{}", json)?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn log_reset(&mut self, entry: ResetLogger) -> std::io::Result<()> {
        let log_entry = LogEntry::Reset(entry);
        let json = serde_json::to_string(&log_entry).expect("Failed to serialize reset");
        writeln!(self.writer, "{}", json)?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn log_target(&mut self, entry: TargetLogger) -> std::io::Result<()> {
        let log_entry = LogEntry::Target(entry);
        let json = serde_json::to_string(&log_entry).expect("Failed to serialize target");
        writeln!(self.writer, "{}", json)?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn log_path(&self) ->String {
        self.log_file_name.clone()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_prints_its_summary_and_a_column_per_string() {
        let step = StepLogger {
            episode: 12,
            step: 143,
            episode_horizon: 256,
            total_steps: 3215,
            reward: -0.412,
            loss: 0.387,
            wasserstein: 0.31,
            level: 0.05,
            mssl: 0.027,
            penalty: 0.025,
            step_secs: 3.8,
            frequencies: vec![95.4, 96.8],
            rms: vec![0.01, 0.001],
            confidences: vec![1.0, 0.9],
            pitch_jumped: vec![false, true],
            positions: vec![Some(4058.0), None],
            moves: vec![-120, 0],
            limited: vec![true, false],
            motor_events: vec!["String 0 re-homed".to_string()],
            target_db: Some(-24.2),
            target_peaks: vec![98.0, 196.3],
        };
        let text = step.text();
        assert!(text.contains("target -24 dB | peaks, loudest first: 98 196 Hz"), "{text}");
        assert!(text.contains("! String 0 re-homed"), "{text}");
        assert!(text.starts_with("ep 12  step 143/256  total 3215 | reward -0.412"), "{text}");
        assert!(text.contains("moved 1/2"), "{text}");
        assert!(text.contains("95.4 ") && text.contains("96.8*"), "{text}");
        assert!(text.contains("-40") && text.contains("-60"), "{text}");
        assert!(text.contains("4058") && text.contains('?'), "{text}");
        assert!(text.contains("-120L") && text.contains('.'), "{text}");
    }

    #[test]
    fn the_target_can_be_read_back_from_the_log() {
        let directory = std::env::temp_dir().join(format!("dal2_logger_test_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let mut config = Config::default();
        config.log_path = directory.to_string_lossy().to_string();
        let mut log = MainLog::new(&config).unwrap();
        let target = TargetLogger { frequencies: vec![52.0, 160.0], amplitudes: vec![0.24, 0.41] };
        log.log_target(target.clone()).unwrap();

        let text = std::fs::read_to_string(log.log_path()).unwrap();
        let entry: LogEntry = serde_json::from_str(text.lines().nth(1).unwrap()).unwrap();
        assert!(matches!(entry, LogEntry::Target(found) if found == target));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn a_reset_prints_how_far_off_each_string_was() {
        let reset = ResetLogger {
            episode: 4,
            reset_secs: 120.4,
            outcomes: vec!["homed".to_string(), "UNVERIFIED".to_string()],
            expected: vec![Some(1000.0), None],
            stop_found: vec![Some(1032.0), Some(201.0)],
            check: vec![Some(437.0), None],
            start_positions: vec![Some(4058.0), None],
            motor_events: vec!["String 1 couldn't be homed".to_string()],
        };
        let text = reset.text();
        assert!(text.starts_with("=== Motor reset before episode 4: 120 s"), "{text}");
        assert!(text.contains("UNVERIFIED") && text.contains("+32") && text.contains("4058"), "{text}");
        assert!(text.contains("! String 1 couldn't be homed"), "{text}");
    }

    #[test]
    fn target_distance_uses_the_nearest_string() {
        let text = target_distance_text(&[200.0, 100.0], &[100.0, 0.0, 190.0]);
        assert_eq!(text, "100:+0 200:-89");
        assert_eq!(target_distance_text(&[100.0], &[0.0]), "100:?");
    }
}
