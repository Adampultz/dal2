use dal2::{config::Config,
    env::EnvHandler, 
    rollout_buffer::RolloutBuffer, 
    trainer::Trainer,
    logger::{MainLog, RolloutLogger},
    plotter::plot_log,
};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

fn main() -> anyhow::Result<()>{

    // Handler for ctrl + c shutdown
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
    let num_actions = config.env.k * 2;
    let mut logger = MainLog::new(&config)?;
    let mut environment = EnvHandler::new(&config)?;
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

    let log_path = logger.log_path();
    
    let num_update_steps = config.ppo.total_timesteps / config.ppo.rollout_steps; 

    // Training loop
    for i in 0..num_update_steps {
        trainer.collect_rollouts(&mut rollout_buffer, &mut environment, config.ppo.rollout_steps, &mut logger)?;
        if stop_requested.load(Ordering::SeqCst) {break};
        let update_stats = trainer.update_step(i, &rollout_buffer, &config)?;
        let (open_gate_share_freq, open_gate_share_amp) = rollout_buffer.mean_open_gates(config.env.k);
        let (action_overshoot, margin_overshoot) = rollout_buffer.mean_overshoot();
        let (target_frequencies_measured, target_amps_measured) = environment.measure_target();
        let t_f_m =target_frequencies_measured.to_vec();
        let t_a_m = target_amps_measured.to_vec();
        let rollout_logger = RolloutLogger{
            episode: rollout_buffer.get_episode_count(),
            mean_reward: rollout_buffer.mean_rewards(),
            value_loss: update_stats.value_loss,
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
            target_frequencies: environment.target.get_frequencies().to_vec(),
            target_amplitudes: environment.target.get_amplitudes().to_vec(),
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
        
        let _log = logger.log_rollout(rollout_logger)?;
    }

    plot_log(&log_path);

    Ok(())
}
