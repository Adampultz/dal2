use crate::trainer::{Trainer, TrainerState};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const INFO_FILE: &str = "state.json";
const UPDATE_PREFIX: &str = "update_";

/// Everything a checkpoint holds besides the networks and their optimizers' state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointInfo {
    pub update: usize,
    pub total_steps: usize,
    pub episode: usize,
    pub num_obs: usize,
    pub num_actions: usize,
    pub instrument: String,
    pub target_frequencies: Vec<f32>,
    pub target_amplitudes: Vec<f32>,
    pub trainer: TrainerState,
}

/// Saves into `<run folder>/update_00012`. It's written under another name and then renamed,
/// so a crash halfway through can't leave something that looks like a whole checkpoint.
pub fn save(run_folder: &Path, info: &CheckpointInfo, trainer: &Trainer) -> Result<PathBuf> {
    let folder = run_folder.join(format!("{UPDATE_PREFIX}{:05}", info.update));
    let unfinished = run_folder.join(format!("{UPDATE_PREFIX}{:05}.unfinished", info.update));
    if unfinished.exists() {
        std::fs::remove_dir_all(&unfinished).context("failed to clear an unfinished checkpoint")?;
    }
    std::fs::create_dir_all(&unfinished).with_context(|| format!("failed to create {}", unfinished.display()))?;
    trainer.save_networks(&unfinished)?;
    let text = serde_json::to_string_pretty(info).context("failed to serialize a checkpoint")?;
    std::fs::write(unfinished.join(INFO_FILE), text).context("failed to write a checkpoint")?;
    std::fs::rename(&unfinished, &folder).with_context(|| format!("failed to finish {}", folder.display()))?;
    Ok(folder)
}

pub fn load_info(folder: &Path) -> Result<CheckpointInfo> {
    let text = std::fs::read_to_string(folder.join(INFO_FILE))
        .with_context(|| format!("{} isn't a checkpoint", folder.display()))?;
    serde_json::from_str(&text).with_context(|| format!("unreadable checkpoint in {}", folder.display()))
}

/// Refuses a checkpoint whose networks wouldn't fit, or that learned on another instrument.
pub fn check_fits(info: &CheckpointInfo, num_obs: usize, num_actions: usize, instrument: &str) -> Result<()> {
    ensure!(
        info.num_obs == num_obs && info.num_actions == num_actions,
        "the checkpoint has {} observations and {} actions, but this setup has {num_obs} and {num_actions}",
        info.num_obs,
        info.num_actions
    );
    ensure!(info.instrument == instrument, "the checkpoint is from {}, but this run uses {instrument}", info.instrument);
    Ok(())
}

/// Finds a checkpoint from what was asked for: "latest" means the newest saved under `base`
/// from any run, a run's folder means its last update, and otherwise it's the folder itself.
pub fn resolve(base: &str, wanted: &str) -> Result<PathBuf> {
    if wanted == "latest" {
        let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
        for run in subfolders(Path::new(base)) {
            for update in update_folders(&run) {
                let saved = std::fs::metadata(update.join(INFO_FILE)).and_then(|m| m.modified())?;
                if newest.as_ref().is_none_or(|(time, _)| saved >= *time) {
                    newest = Some((saved, update));
                }
            }
        }
        return match newest {
            Some((_, folder)) => Ok(folder),
            None => bail!("there are no checkpoints in {base} yet"),
        };
    }
    let path = PathBuf::from(wanted);
    if path.join(INFO_FILE).exists() {
        return Ok(path);
    }
    match update_folders(&path).into_iter().max() {
        Some(folder) => Ok(folder),
        None => bail!("no checkpoint found in {wanted}"),
    }
}

fn subfolders(folder: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    entries.flatten().map(|entry| entry.path()).filter(|path| path.is_dir()).collect()
}

// Only finished checkpoints count
fn update_folders(run: &Path) -> Vec<PathBuf> {
    subfolders(run)
        .into_iter()
        .filter(|path| {
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
            name.starts_with(UPDATE_PREFIX) && !name.ends_with(".unfinished") && path.join(INFO_FILE).exists()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn temp_folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("dal2_checkpoint_test_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn trainer() -> Trainer {
        let config = Config::default();
        Trainer::new(config.clone(), 6, 4, config.ppo.actor_learning_rate, config.ppo.critic_learning_rate, config.device).unwrap()
    }

    fn info(update: usize, trainer: &Trainer) -> CheckpointInfo {
        CheckpointInfo {
            update,
            total_steps: update * 2048,
            episode: update * 8,
            num_obs: 6,
            num_actions: 4,
            instrument: "Strings".to_string(),
            target_frequencies: vec![52.0, 160.0],
            target_amplitudes: vec![0.2, 0.4],
            trainer: trainer.state(),
        }
    }

    #[test]
    fn saving_and_loading_gives_back_the_networks_and_the_state() {
        let base = temp_folder("round_trip");
        let mut saved = trainer();
        saved.set_state_for_test(1.5e-4, 0.02, -0.4, 0.003);
        let original = info(12, &saved);
        let folder = save(&base.join("run"), &original, &saved).unwrap();
        assert!(folder.ends_with("update_00012"), "{folder:?}");
        let loaded_info = load_info(&folder).unwrap();
        assert_eq!(loaded_info, original);

        let mut loaded = trainer();
        assert!(!saved.networks_match_for_test(&loaded), "two new trainers start differently");
        assert!(loaded.load_checkpoint(&folder, &loaded_info.trainer).unwrap(), "optimizer state is restored");
        assert!(saved.networks_match_for_test(&loaded));
        assert_eq!(loaded.state(), saved.state());

        // A checkpoint from before optimizer state was saved still loads
        std::fs::remove_file(folder.join("value_optimizer.safetensors")).unwrap();
        assert!(!trainer().load_checkpoint(&folder, &loaded_info.trainer).unwrap());
    }

    #[test]
    fn finding_a_checkpoint_goes_by_latest_run_or_folder() {
        let base = temp_folder("resolve");
        let text = base.to_str().unwrap();
        assert!(resolve(text, "latest").unwrap_err().to_string().contains("no checkpoints"));

        let trainer = trainer();
        let (old_run, new_run) = (base.join("old"), base.join("new"));
        save(&old_run, &info(9, &trainer), &trainer).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save(&new_run, &info(1, &trainer), &trainer).unwrap();
        let last = save(&new_run, &info(2, &trainer), &trainer).unwrap();
        // Something a crash left behind doesn't count
        std::fs::create_dir_all(new_run.join("update_00003.unfinished")).unwrap();

        assert_eq!(resolve(text, "latest").unwrap(), last, "newest, not highest");
        assert_eq!(resolve(text, new_run.to_str().unwrap()).unwrap(), last, "a run's last update");
        assert_eq!(resolve(text, last.to_str().unwrap()).unwrap(), last);
        assert_eq!(resolve(text, old_run.to_str().unwrap()).unwrap(), old_run.join("update_00009"));
        assert!(resolve(text, base.join("nothing").to_str().unwrap()).is_err());
    }

    #[test]
    fn a_checkpoint_that_does_not_fit_is_refused() {
        let trainer = trainer();
        let info = info(1, &trainer);
        assert!(check_fits(&info, 6, 4, "Strings").is_ok());
        assert!(check_fits(&info, 7, 4, "Strings").unwrap_err().to_string().contains("observations"));
        assert!(check_fits(&info, 6, 5, "Strings").is_err());
        assert!(check_fits(&info, 6, 4, "Sines").unwrap_err().to_string().contains("from Strings"));
    }
}
