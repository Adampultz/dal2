use dal2::{config::{Config, InstrumentKind, TargetSource},
    env::EnvHandler, 
    rollout_buffer::RolloutBuffer, 
    trainer::Trainer,
    logger::{MainLog, RolloutLogger, TargetLogger},
    plotter::plot_log,
    keypress::wait_for_spacebar,
    checkpoint,
    strings::StopRequested,
};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

fn main() -> anyhow::Result<()>{

    // Handler for shutting down on ctrl + c, a kill or a closed terminal
    let stop_requested = Arc::new(AtomicBool::new(false));
    let r = stop_requested.clone();

    ctrlc::set_handler(move || {
        r.store(true, Ordering::SeqCst);
    }).expect("Error setting Ctrl-C handler");

    let mut config = Config::default();
    // Command-line override of the config's headless switch
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--headless") {
        config.headless = true;
    } else if args.iter().any(|a| a == "--realtime") {
        config.headless = false;
    }
    if args.iter().any(|a| a == "--strings") {
        config.env.instrument = InstrumentKind::Strings;
        config.reward.rms_weight = config.reward.strings_rms_weight;
        config.reward.mssl_normalized = true;
        config.ppo.gate_open_share = config.ppo.strings_gate_open_share;
    }
    // The target is what SuperCollider's \trainingAudio sends: the double bass, or the room
    // microphone while nobody plays. It's recorded from the aggregate device together with the
    // strings, so both come from the same moment.
    if args.iter().any(|a| a == "--live-target") {
        anyhow::ensure!(config.env.instrument == InstrumentKind::Strings, "--live-target needs --strings");
        config.env.target_source = TargetSource::Live;
        if config.audio.input_device_name.is_none() {
            config.audio.input_device_name = Some(config.audio.live_input_device_name.clone());
        }
        config.audio.string_input_offset = config.audio.live_string_input_offset;
    }
    // Saved after every update on the strings
    let checkpoint_every = if config.env.instrument == InstrumentKind::Strings {
        config.strings_checkpoint_every_updates
    } else {
        config.checkpoint_every_updates
    };
    // --resume on its own means the newest checkpoint, or give a run's folder or one update's
    let resume_folder = match args.iter().position(|a| a == "--resume") {
        Some(position) => {
            let wanted = args.get(position + 1).filter(|value| !value.starts_with("--")).map_or("latest", String::as_str);
            Some(checkpoint::resolve(&config.checkpoint_path, wanted)?)
        }
        None => None,
    };
    config.resumed_from = resume_folder.as_ref().map(|folder| folder.display().to_string());

    let mut logger = MainLog::new(&config)?;
    let mut environment = EnvHandler::new(&config)?;
    environment.stop_on(stop_requested.clone());
    let num_actions = environment.get_action_len();
    let num_obs = environment.get_obs_len();
    let mut trainer = Trainer::new(config.clone(),
        num_obs,
        num_actions,
        config.ppo.actor_learning_rate, 
        config.ppo.critic_learning_rate, 
        config.device,
    ).unwrap();

    let mut rollout_buffer = RolloutBuffer::new(config.ppo.rollout_steps, 
        num_actions, 
        num_obs, 
        config.ppo.gamma, 
        config.ppo.gae_lambda, 
        stop_requested.clone(),
        trainer.get_device(),
    );

    // Checked before the strings are needed, so a checkpoint that doesn't fit is found out straight away
    let mut first_update = 0;
    if let Some(folder) = &resume_folder {
        let info = checkpoint::load_info(folder)?;
        checkpoint::check_fits(&info, num_obs, num_actions, &format!("{:?}", config.env.instrument))?;
        let optimizers_restored = trainer.load_checkpoint(folder, &info.trainer)?;
        rollout_buffer.set_episode_count(info.episode);
        environment.set_total_steps(info.total_steps);
        first_update = info.update;
        // Every new run draws its own target, so this one has to come from the checkpoint.
        // A checkpoint trained on a live target has none, and a live target replaces any
        if environment.target_is_live() {
            if !info.target_frequencies.is_empty() {
                println!("The checkpoint was trained on drawn partials. From here on the target is the live input");
            }
        } else if info.target_frequencies.is_empty() {
            println!("The checkpoint was trained on a live target, so this run carries on with newly drawn partials");
        } else {
            environment.target.set(&info.target_frequencies, &info.target_amplitudes)?;
        }
        println!(
            "Resuming from {}: update {}, {} steps, episode {}",
            folder.display(), info.update, info.total_steps, info.episode
        );
        if !optimizers_restored {
            println!("Warning: this checkpoint has no optimizer state, so the optimizers start fresh and the first updates may be a little rough");
        }
    }

    if let Some((frequencies, amplitudes)) = environment.known_target() {
        logger.log_target(TargetLogger {
            frequencies: frequencies.to_vec(),
            amplitudes: amplitudes.to_vec(),
        })?;
        if environment.is_real_time() {
            let mut partials: Vec<(f32, f32)> = frequencies.iter().copied().zip(amplitudes.iter().copied()).collect();
            partials.sort_by(|a, b| a.0.total_cmp(&b.0));
            let text: Vec<String> = partials.iter().map(|(frequency, amplitude)| format!("{frequency:.0} Hz @ {amplitude:.2}")).collect();
            println!("Target: {}", text.join(", "));
        }
    } else {
        println!(
            "Target: live, from channel {} of {}, strings from channel {} (counting from 0, like SuperCollider's buses)",
            config.audio.target_input_channel,
            config.audio.input_device_name.as_deref().unwrap_or("the input device"),
            config.audio.string_input_offset,
        );
    }

    // SuperCollider has been told to start the strings. Nothing moves until the sound is set up.
    if config.env.instrument == InstrumentKind::Strings {
        let prompt = "The strings are starting. Set up the sound, then press SPACE to begin training (Ctrl-C to abort)";
        if !wait_for_spacebar(prompt, &stop_requested)? {
            return Ok(());
        }
        println!("Starting training");
    }
    environment.wait_for_strings()?;

    let log_path = logger.log_path();
    
    let num_update_steps = config.ppo.total_timesteps / config.ppo.rollout_steps; 

    // Training loop
    let run_name = std::path::Path::new(&log_path).file_stem().map_or_else(|| "run".into(), |name| name.to_string_lossy().to_string());
    let checkpoint_folder = std::path::Path::new(&config.checkpoint_path).join(run_name);
    for i in first_update..num_update_steps {
        if let Err(error) = trainer.collect_rollouts(&mut rollout_buffer, &mut environment, config.ppo.rollout_steps, &mut logger) {
            if error.is::<StopRequested>() {break};
            return Err(error);
        }
        if stop_requested.load(Ordering::SeqCst) {break};
        let update_started = std::time::Instant::now();
        let update_stats = trainer.update_step(i, &rollout_buffer, &config)?;
        let update_secs = update_started.elapsed().as_secs_f32();
        let (open_gate_share_freq, open_gate_share_amp) = rollout_buffer.mean_open_gates(config.env.k, environment.get_actions_per_string());
        let (action_overshoot, margin_overshoot) = rollout_buffer.mean_overshoot();
        let (target_frequencies_measured, target_amps_measured) = environment.measure_target();
        let t_f_m =target_frequencies_measured.to_vec();
        let t_a_m = target_amps_measured.to_vec();
        let rollout_logger = RolloutLogger{
            episode: rollout_buffer.get_episode_count(),
            mean_reward: rollout_buffer.mean_rewards(),
            value_loss: update_stats.value_loss,
            explained_variance: rollout_buffer.explained_variance(),
            policy_loss: update_stats.policy_loss,
            entropy_continuous: update_stats.policy_entropy,
            entropy_gates: update_stats.gate_entropy,
            policy_grad_clip_fraction: update_stats.policy_grad_clip_fraction,
            value_grad_clip_fraction: update_stats.value_grad_clip_fraction,
            policy_gradient_norms: update_stats.policy_grad_norm,
            value_gradient_norms: update_stats.value_grad_norm,
            actor_lr: update_stats.actor_lr_current,
            critic_lr: update_stats.critic_lr_current,
            instrument_frequencies: environment.instrument.get_frequencies().to_vec(),
            instrument_amplitudes: environment.instrument.get_amplitudes().to_vec(),
            target_frequencies: environment.known_target().map_or_else(Vec::new, |(frequencies, _)| frequencies.to_vec()),
            target_amplitudes: environment.known_target().map_or_else(Vec::new, |(_, amplitudes)| amplitudes.to_vec()),
            target_frequencies_measured: t_f_m,
            target_amplitudes_measured: t_a_m,
            mean_action_overshoot: action_overshoot,
            mean_margin_overshoot: margin_overshoot,
            open_gate_share_freq: open_gate_share_freq,
            open_gate_share_amp: open_gate_share_amp,
            kl_divergence_mean: update_stats.kl_divergence_mean,
            kl_div_clip_frac_mean: update_stats.kl_div_clip_frac_mean,
            entropy_coeff: update_stats.entropy_coeff_current,
            entropy_per_dim: update_stats.entropy_per_dim,
            };

  
        // println!("Episode: {}, mean reward: {}, actor_loss: {}, critic loss: {}, actor entropy: {}", 
        // rollout_logger.episode, rollout_logger.mean_reward, rollout_logger.policy_loss, rollout_logger.value_loss, rollout_logger.policy_entropy);
        // println!("Instrument frequencies: {:?}", rollout_logger.instrument_frequencies);
        // println!("Target frequencies: {:?}", rollout_logger.target_frequencies);
        // println!("Instrument amplitudes: {:?}", rollout_logger.instrument_amplitudes);
        // println!("Target amplitudes: {:?}", rollout_logger.target_amplitudes);
        
        if environment.is_real_time() {
            println!(
                "=== Update {} ({} steps): mean reward {:.3} | explained variance {:.2} | actor loss {:.4} | critic loss {:.3} | entropy/dim {:.2} | KL {:.4} | actor lr {:.2e} | {:.1} s",
                i + 1,
                (i + 1) * config.ppo.rollout_steps,
                rollout_logger.mean_reward,
                rollout_logger.explained_variance,
                rollout_logger.policy_loss,
                rollout_logger.value_loss,
                rollout_logger.entropy_per_dim,
                rollout_logger.kl_divergence_mean,
                rollout_logger.actor_lr,
                update_secs,
            );
        }
        let _log = logger.log_rollout(rollout_logger)?;

        if checkpoint_every > 0 && (i + 1) % checkpoint_every == 0 {
            let info = checkpoint::CheckpointInfo {
                update: i + 1,
                total_steps: environment.total_steps(),
                episode: rollout_buffer.get_episode_count(),
                num_obs,
                num_actions,
                instrument: format!("{:?}", config.env.instrument),
                // Empty for a live target
                target_frequencies: environment.known_target().map_or_else(Vec::new, |(frequencies, _)| frequencies.to_vec()),
                target_amplitudes: environment.known_target().map_or_else(Vec::new, |(_, amplitudes)| amplitudes.to_vec()),
                trainer: trainer.state(),
            };
            // A full disk shouldn't end a run that may have taken days
            match checkpoint::save(&checkpoint_folder, &info, &trainer) {
                Ok(folder) => println!("Checkpoint saved in {}", folder.display()),
                Err(error) => eprintln!("Warning: couldn't save a checkpoint: {error:#}"),
            }
        }
    }

    // Motors and strings stop now, not after the plots are drawn
    drop(environment);
    plot_log(&log_path);

    Ok(())
}
