use dal2::{config::Config,
    env::{Env, MockEnv}, 
    rollout_buffer::RolloutBuffer, 
    trainer::Trainer,
    logger::{MainLog, RolloutLogger},
};

fn main() -> anyhow::Result<()>{
    let config = Config::default();
    let num_actions = config.env.k * 2;
    let num_obs = config.env.k * 2;
    let mut logger = MainLog::new(&config)?;
    let mut environment = MockEnv::new(&config);
    let mut trainer = Trainer::new(config.clone(),
        config.env.k * 2,
        config.env.k * 2,
        config.ppo.actor_learning_rate, 
        config.ppo.critic_learning_rate, 
        config.device,
    ).unwrap();

    let mut rollout_buffer = RolloutBuffer::new(config.ppo.rollout_steps, 
        config.env.k * 2, 
        config.env.k * 2, 
        config.ppo.gamma, 
        config.ppo.gae_lambda, 
        trainer.get_device()
    );

    let num_update_steps = config.ppo.total_timesteps / config.ppo.rollout_steps; 

    // Training loop
    for i in 0..num_update_steps {
        trainer.collect_rollouts(&mut rollout_buffer, &mut environment, config.ppo.rollout_steps)?;
        let update_stats = trainer.update_step(i, &rollout_buffer, &config.ppo)?;
        let rollout_logger = RolloutLogger{
            mean_reward: rollout_buffer.mean_rewards(),
            value_loss: update_stats.value_loss,
            policy_loss: update_stats.policy_loss,
            policy_entropy: update_stats.policy_entropy,
            policy_grad_clip_fraction: update_stats.policy_grad_clip_fraction,
            value_grad_clip_fraction: update_stats.value_grad_clip_fraction,
            policy_gradient_norms: update_stats.policy_grad_norm,
            value_gradient_norms: update_stats.value_grad_norm,
            actor_lr: update_stats.actor_lr_current,
            critic_lr: update_stats.critic_lr_current,
            episode: rollout_buffer.get_episode_count(),
            };
        let _log = logger.log_rollout(rollout_logger)?;
    }

    Ok(())
}
