use candle_core::{Device, Tensor};
use crate::{env::EnvHandler, logger::MainLog, nn::{PolicyNet, ValueNet}};
use crate::logger::EpisodeLogger;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct RolloutBuffer {
    obs: Vec<f32>,
    actions: Vec<f32>,
    gates: Vec<f32>,
    log_probs: Vec<f32>,
    rewards: Vec<f32>,
    values: Vec<f32>,
    final_values: Vec<f32>,
    dones: Vec<(bool, bool)>,
    latest_obs: Vec<f32>,
    rollout_counter: usize,
    obs_dim: usize,
    action_dim: usize,
    device: Device,
    gamma: f32,
    lambda: f32,
    rollout_steps: usize,
    episode_counter: usize,
    start_freqs: Vec<f32>,
    start_amps: Vec<f32>,
    action_overshoot_sum: f32,
    margin_overshoot_sum: f32,
    stop_requested: Arc<AtomicBool>,
}
pub struct RolloutTensors {
    pub obs: Tensor,
    pub actions: Tensor,
    pub gates: Tensor,
    pub log_probs: Tensor,
    pub advantages: Tensor,
    pub returns: Tensor,
}

impl RolloutBuffer{
    pub fn new(rollout_steps: usize, action_dim: usize, obs_dim: usize, gamma: f32, lambda: f32, quit_handler: Arc<AtomicBool>,  device: Device) -> Self{
        let obs = vec![0.0_f32; rollout_steps * obs_dim];
        let actions = vec![0.0_f32; rollout_steps * action_dim];
        let gates = vec![0.0_f32; rollout_steps * action_dim];
        let log_probs = vec![0.0_f32; rollout_steps];
        let rewards = vec![0.0_f32; rollout_steps];
        let values = vec![0.0_f32; rollout_steps + 1];
        let final_values = vec![0.0_f32; rollout_steps];
        let dones = vec![(false, false); rollout_steps];
        let latest_obs= vec![0.0_f32; obs_dim];
        let rollout_counter = 0_usize;
        let episode_counter = 0_usize;
        let start_freqs = vec![0.0_f32; action_dim];
        let start_amps = vec![0.0_f32; action_dim];

        Self {
            obs,
            actions,
            gates,
            log_probs,
            rewards,
            values,
            final_values,
            dones,
            rollout_counter,
            obs_dim,
            latest_obs,
            action_dim,
            gamma,
            lambda,
            device,
            rollout_steps,
            episode_counter,
            start_freqs,
            start_amps,
            action_overshoot_sum: 0.0_f32,
            margin_overshoot_sum: 0.0_f32,
            stop_requested: quit_handler,
        }
    }

    // Iterate over each step to collect experience for updates
    pub fn collect(&mut self, env: &mut EnvHandler, policy: &PolicyNet, value_net: &ValueNet, num_steps: usize, logger: &mut MainLog) -> anyhow::Result<()>{
        // If this is the very first training step
        if self.rollout_counter == 0 {
            self.latest_obs = env.reset()?.to_vec();
            self.start_freqs = env.instrument.get_frequencies().to_vec().clone();
            self.start_amps = env.instrument.get_amplitudes().to_vec().clone();
        };

        self.action_overshoot_sum = 0.0_f32;
        self.margin_overshoot_sum = 0.0_f32;
        // For any consecutive steps
        for i in 0..num_steps {
            if self.stop_requested.load(Ordering::SeqCst) {break};
            self.obs[self.obs_dim * i..self.obs_dim * (i + 1)].copy_from_slice(&self.latest_obs);
            let observation_tens = Tensor::from_vec(self.latest_obs.to_vec(), (1, self.obs_dim), &self.device)?;
            // Actor samples from its probability distribution to take an action
            let policy_samples = policy.sample(&observation_tens)?;
            // Critc returns a value estimate
            let value_estimate_tens = value_net.forward(&observation_tens)?;
            let value_estimate_scal = value_estimate_tens.reshape(())?.to_scalar::<f32>()?;
            let action_slice = (self.action_dim * i, self.action_dim * (i + 1));
            let policy_action_vec = policy_samples.action.squeeze(0)?.to_vec1::<f32>()?;
            let gate_vec = policy_samples.gate_drawn.squeeze(0)?.to_vec1::<f32>()?;
            let policy_action_tanh_vec = policy_samples.action_tanh.squeeze(0)?.to_vec1::<f32>()?;
            let policy_log_probs_scal = policy_samples.log_prob_combined.reshape(())?.to_scalar::<f32>()?;
            // Store action, log probability, and values
            self.actions[action_slice.0 .. action_slice.1].copy_from_slice(&policy_action_vec);
            self.gates[action_slice.0 .. action_slice.1].copy_from_slice(&gate_vec);
            self.log_probs[i] = policy_log_probs_scal;
            self.values[i] = value_estimate_scal;
            // Take a step using the actors action, returns a new state, reward of the action, and dones
            let (next_obs, reward, action_overshoot, margin_overshoot, done) = env.step(&policy_action_tanh_vec, &gate_vec)?;
            self.action_overshoot_sum += action_overshoot;
            self.margin_overshoot_sum += margin_overshoot;

            self.latest_obs = if done.0 || done.1 {
                let final_observation = Tensor::from_vec(next_obs.to_vec(), (1, self.obs_dim), &self.device)?;
                let final_observation_tensor = value_net.forward(&final_observation)?;
                self.final_values[i] = final_observation_tensor.reshape(())?.to_scalar::<f32>()?;
                let (target_frequencies_measured, target_amps_measured) = env.measure_target();
                let t_f_m =target_frequencies_measured.to_vec();
                let t_a_m = target_amps_measured.to_vec();
                let episode_logger = EpisodeLogger{
                start_freqs: self.start_freqs.clone(),
                start_amps: self.start_amps.clone(),
                end_freqs: env.instrument.get_frequencies().to_vec(),
                end_amps: env.instrument.get_amplitudes().to_vec(),
                target_freq: env.target.get_frequencies().to_vec(),
                target_amps: env.target.get_amplitudes().to_vec(),
                target_frequencies_measured: t_f_m,
                target_amplitudes_measured: t_a_m,
                episode: self.episode_counter,
                };
                println!("Episode {} done", episode_logger.episode);  
                // println!("Target frequencies: {:?}", episode_logger.target_freq);
                // println!("Target amplitudes: {:?}", episode_logger.target_amps);
                // println!("Instrument start frequencies: {:?}", episode_logger.start_freqs);
                // println!("Instrument start amplitudes: {:?}", episode_logger.start_amps);
                // println!("Instrument end frequencies: {:?}", episode_logger.end_freqs);
                // println!("Instrument end amplitudes: {:?}", episode_logger.end_amps);

                self.episode_counter += 1;
                let obs = env.reset()?.to_vec();
                self.start_freqs = env.instrument.get_frequencies().to_vec().clone();
                self.start_amps = env.instrument.get_amplitudes().to_vec().clone();
                let _log = logger.log_episode(episode_logger)?;
                obs
                } else {
                    self.final_values[i] = 0.0;
                    next_obs.to_vec() 
                };
            self.dones[i] = done;
            self.rewards[i] = reward;
        }

        let observation_tens = Tensor::from_vec(self.latest_obs.to_vec(), (1, self.obs_dim), &self.device)?;
        let bootstrap_tens = value_net.forward(&observation_tens)?;
        let bootstrap_scal = bootstrap_tens.reshape(())?.to_scalar::<f32>()?;
        self.values[num_steps] = bootstrap_scal;
        self.rollout_counter += 1;
        Ok(())
    }

    pub fn get_episode_count(&self) -> usize {
        self.episode_counter
    }

    pub fn compute_returns_and_advantage(&self) -> (Vec<f32>, Vec<f32>) {
        let advantage = calc_gae(&self.rewards, &self.values, &self.final_values, &self.dones, self.gamma, self.lambda);
        let returns = advantage.iter().zip(&self.values).map(|(a, v)| *a + *v).collect();

        (returns, advantage)
    }

    pub fn mean_rewards(&self) -> f32 {
        let rewards_sum = self.rewards.iter().sum::<f32>();
        let mean_rewards = rewards_sum / self.rollout_steps as f32;
        mean_rewards
    }

    pub fn mean_overshoot(&self) -> (f32, f32) {
        let action_overshoot = self.action_overshoot_sum / self.rollout_steps as f32;
        let margin_overshoot = self.margin_overshoot_sum / self.rollout_steps as f32;
        (action_overshoot, margin_overshoot)
    }

    pub fn mean_open_gates(&self, k: usize) -> (f32, f32) {
        let mut open_gates_freq_sum = 0.0_f32;
        let mut open_gates_amp_sum = 0.0_f32;
        for (i, val) in self.gates.iter().enumerate() {
            if i % 2 == 0 {
                open_gates_freq_sum += val;
            } else {
                open_gates_amp_sum += val;
            };
        };
        let mean_freq = open_gates_freq_sum / (self.rollout_steps * k)  as f32;
        let mean_amps = open_gates_amp_sum / (self.rollout_steps * k) as f32;
        (mean_freq, mean_amps)
    }

    pub fn to_tensors(&self) -> anyhow::Result<RolloutTensors> {
        let length = self.log_probs.len();
        let (returns, advantages) = self.compute_returns_and_advantage(); 
        let obs_tensor = Tensor::from_vec(self.obs.clone(), (length, self.obs_dim), &self.device)?;
        let actions_tensor = Tensor::from_vec(self.actions.clone(), (length, self.action_dim), &self.device)?;
        let log_probs_tensor = Tensor::from_vec(self.log_probs.clone(), (length, 1), &self.device)?;
        let returns_tensor = Tensor::from_vec(returns, (length, 1), &self.device)?;
        let advantages_tensor = Tensor::from_vec(advantages, (length, 1), &self.device)?;
        let gates_tensor = Tensor::from_vec(self.gates.clone(), (length, self.action_dim), &self.device)?;

        Ok(RolloutTensors {
            obs: obs_tensor,
            actions: actions_tensor,
            log_probs: log_probs_tensor,
            advantages: advantages_tensor,
            returns: returns_tensor,
            gates: gates_tensor,
        })
    }
}

// Calculate the Generalized Advantage Estimator (see https://arxiv.org/pdf/1506.02438)
pub fn calc_gae(rewards: &[f32], values: &[f32], final_values: &[f32], dones: &[(bool, bool)], gamma: f32, lambda: f32) -> Vec<f32> {
    let vec_length = rewards.len();
    let mut next_advantage = 0_f32; // Scratch buffer for advantages (since values are one bigger than rewards)
    let mut advantage_vector = vec![0_f32; vec_length];
    for i in (0..vec_length).rev() {
        let (terminated, truncated) = dones[i];
        let next_state_val = if terminated {0.0}
            else if truncated {final_values[i]}
            else {values[i + 1]};
        let delta = rewards[i] + gamma * next_state_val - values[i];
        let mask = if terminated || truncated {0.0_f32} else {1.0_f32};
        next_advantage = delta + gamma * lambda * mask * next_advantage;
        advantage_vector[i] = next_advantage;
    }
    advantage_vector
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    // Shared inputs: 3 steps, gamma 0.9, lambda 0.8 (so gamma * lambda = 0.72)
    const REWARDS: [f32; 3] = [1.0, 2.0, 3.0];
    const VALUES: [f32; 4] = [0.5, 1.0, 1.5, 2.0]; // values[3] is the rollout-end bootstrap
    const GAMMA: f32 = 0.9;
    const LAMBDA: f32 = 0.8;

    #[test]
    fn gae_no_episode_end() {
        // No episode ends: every delta uses values[i + 1], advantage carries back over all steps.
        // final_values are set to 9.0 to check they are ignored when no episode ends.
        // delta_2 = 3 + 0.9 * 2.0 - 1.5 = 3.3    A_2 = 3.3
        // delta_1 = 2 + 0.9 * 1.5 - 1.0 = 2.35   A_1 = 2.35 + 0.72 * 3.3   = 4.726
        // delta_0 = 1 + 0.9 * 1.0 - 0.5 = 1.4    A_0 = 1.4  + 0.72 * 4.726 = 4.80272
        let final_values = [9.0, 9.0, 9.0];
        let dones = [(false, false); 3];
        let advantages = calc_gae(&REWARDS, &VALUES, &final_values, &dones, GAMMA, LAMBDA);
        assert_close(advantages[2], 3.3);
        assert_close(advantages[1], 4.726);
        assert_close(advantages[0], 4.80272);
    }

    #[test]
    fn gae_terminated_step() {
        // Episode terminates after step 1: no bootstrap (final_values[1] must be ignored)
        // and no carry from step 2, which belongs to the next episode.
        // A_2 = 3.3 (as above)
        // delta_1 = 2 + 0 - 1.0 = 1.0             A_1 = 1.0
        // delta_0 = 1.4                           A_0 = 1.4 + 0.72 * 1.0 = 2.12
        let final_values = [0.0, 5.0, 0.0];
        let dones = [(false, false), (true, false), (false, false)];
        let advantages = calc_gae(&REWARDS, &VALUES, &final_values, &dones, GAMMA, LAMBDA);
        assert_close(advantages[2], 3.3);
        assert_close(advantages[1], 1.0);
        assert_close(advantages[0], 2.12);
    }

    #[test]
    fn gae_truncated_step() {
        // Episode is truncated after step 1: bootstrap with final_values[1] instead of values[2],
        // but still no carry from step 2, which belongs to the next episode.
        // A_2 = 3.3 (as above)
        // delta_1 = 2 + 0.9 * 5.0 - 1.0 = 5.5     A_1 = 5.5
        // delta_0 = 1.4                           A_0 = 1.4 + 0.72 * 5.5 = 5.36
        let final_values = [0.0, 5.0, 0.0];
        let dones = [(false, false), (false, true), (false, false)];
        let advantages = calc_gae(&REWARDS, &VALUES, &final_values, &dones, GAMMA, LAMBDA);
        assert_close(advantages[2], 3.3);
        assert_close(advantages[1], 5.5);
        assert_close(advantages[0], 5.36);
    }
}


