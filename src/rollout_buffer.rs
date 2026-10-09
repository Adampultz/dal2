use candle_core::{Device, Tensor};
use crate::{nn::{PolicyNet, ValueNet}, env::Env};

pub struct RolloutBuffer {
    obs: Vec<f32>,
    actions: Vec<f32>,
    log_probs: Vec<f32>,
    rewards: Vec<f32>,
    values: Vec<f32>,
    dones: Vec<bool>,
    latest_obs: Vec<f32>,
    rollout_counter: usize,
    obs_dim: usize,
    action_dim: usize,
    device: Device,
    gamma: f32,
    lambda: f32,
    rollout_steps: usize,
    episode_counter: usize,
}
pub struct RolloutTensors {
    pub obs: Tensor,
    pub actions: Tensor,
    pub log_probs: Tensor,
    pub advantages: Tensor,
    pub returns: Tensor,
}

impl RolloutBuffer{
    pub fn new(rollout_steps: usize, action_dim: usize, obs_dim: usize, gamma: f32, lambda: f32, device: Device) -> Self{
        let obs = vec![0.0_f32; rollout_steps * obs_dim];
        let actions = vec![0.0_f32; rollout_steps * action_dim];
        let log_probs = vec![0.0_f32; rollout_steps];
        let rewards = vec![0.0_f32; rollout_steps];
        let values = vec![0.0_f32; rollout_steps + 1];
        let dones = vec![false; rollout_steps];
        let latest_obs= vec![0.0_f32; obs_dim];
        let rollout_counter = 0_usize;
        let episode_counter = 0_usize;

        Self {
            obs,
            actions,
            log_probs,
            rewards,
            values,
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
        }
    }

    // Iterate over each step to collect experience for updates
    pub fn collect(&mut self, env: &mut impl Env, policy: &PolicyNet, value_net: &ValueNet, num_steps: usize) -> anyhow::Result<()>{
        // If this is the very first training step
        if self.rollout_counter == 0 {
            self.latest_obs = env.reset()?;
        };
        // For any consecutive steps
        for i in 0..num_steps {
            self.obs[self.obs_dim * i..self.obs_dim * (i + 1)].copy_from_slice(&self.latest_obs);
            let observation_tens = Tensor::from_vec(self.latest_obs.to_vec(), (1, self.obs_dim), &self.device)?;
            // Actor samples from its probability distribution to take an action
            let (action, action_tanh, log_prob) = policy.sample(&observation_tens)?;
            // Critc returns a value estimate
            let value_estimate_tens = value_net.forward(&observation_tens)?;
            let value_estimate_scal = value_estimate_tens.reshape(())?.to_scalar::<f32>()?;
            let action_slice = (self.action_dim * i, self.action_dim * (i + 1));
            let policy_action_vec = action.squeeze(0)?.to_vec1::<f32>()?;
            let policy_action_tanh_vec = action_tanh.squeeze(0)?.to_vec1::<f32>()?;
            let policy_log_probs_scal = log_prob.reshape(())?.to_scalar::<f32>()?;
            // Store action, log probability, and values
            self.actions[action_slice.0 .. action_slice.1].copy_from_slice(&policy_action_vec);
            self.log_probs[i] = policy_log_probs_scal;
            self.values[i] = value_estimate_scal;
            // Take a step using the actors action, returns a new state, reward of the action, and dones
            let (next_obs, reward, done) = env.step(policy_action_tanh_vec)?;

            self.latest_obs = if done {
                self.episode_counter += 1;
                env.reset()?
                } else {
                    next_obs 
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
        let advantage = calc_gae(&self.rewards, &self.values, &self.dones, self.gamma, self.lambda);
        let returns = advantage.iter().zip(&self.values).map(|(a, v)| *a + *v).collect();

        (returns, advantage)
    }

    pub fn mean_rewards(&self) -> f32 {
        let rewards_sum = self.rewards.iter().sum::<f32>();
        let mean_rewards = rewards_sum / self.rollout_steps as f32;
        mean_rewards
    }

    pub fn to_tensors(&self) -> anyhow::Result<RolloutTensors> {
        let length = self.log_probs.len();
        let (returns, advantages) = self.compute_returns_and_advantage(); 
        let obs_tensor = Tensor::from_vec(self.obs.clone(), (length, self.obs_dim), &self.device)?;
        let actions_tensor = Tensor::from_vec(self.actions.clone(), (length, self.action_dim), &self.device)?;
        let log_probs_tensor = Tensor::from_vec(self.log_probs.clone(), (length, 1), &self.device)?;
        let returns_tensor = Tensor::from_vec(returns, (length, 1), &self.device)?;
        let advantages_tensor = Tensor::from_vec(advantages, (length, 1), &self.device)?;

        Ok(RolloutTensors {
            obs: obs_tensor,
            actions: actions_tensor,
            log_probs: log_probs_tensor,
            advantages: advantages_tensor,
            returns: returns_tensor,
        })
    }
}

// Calculate the Generalized Advantage Estimator (see https://arxiv.org/pdf/1506.02438)
pub fn calc_gae(rewards: &[f32], values: &[f32], dones: &[bool], gamma: f32, lambda: f32) -> Vec<f32> {
    // δ_t = r_t + γ · V(s_{t+1}) · (1 − done_t) − V(s_t)
    // A_t = δ_t + γ · λ · (1 − done_t) · A_{t+1}
    let vec_length = rewards.len();
    let mut next_advantage = 0_f32; // Scratch buffer for advantages (since values are one bigger than rewards)
    let mut advantage_vector = vec![0_f32; vec_length];
    for i in (0..vec_length).rev() {
        let mask = (1 - dones[i] as i32) as f32; // Becomes zero in case the episode ends mid roll-out. Affects the bootstrap value term in delta and next_advantage
        let delta = rewards[i] + gamma * values[i + 1] * mask - values[i];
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
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn gae_matches_hand_computed_values_no_episode_boundary() {
        // gamma=0.9, lambda=0.8, constant V=0.5, rewards=[1,2,3]:
        // δ_2 = 3 + 0.9*0.5 - 0.5 = 2.95            -> A_2 = 2.95
        // δ_1 = 2 + 0.9*0.5 - 0.5 = 1.95            -> A_1 = 1.95 + 0.72*2.95 = 4.074
        // δ_0 = 1 + 0.9*0.5 - 0.5 = 0.95            -> A_0 = 0.95 + 0.72*4.074 = 3.88328
        let rewards = [1.0, 2.0, 3.0];
        let values = [0.5, 0.5, 0.5, 0.5];
        let dones = [false, false, false];

        let advantages = calc_gae(&rewards, &values, &dones, 0.9, 0.8);

        let expected = [3.88328, 4.074, 2.95];
        assert_eq!(advantages.len(), expected.len());
        for (actual, expected) in advantages.iter().zip(expected.iter()) {
            assert_close(*actual, *expected);
        }
    }

    #[test]
    fn gae_masks_bootstrap_and_carry_at_episode_boundary() {
        // Same inputs, but the episode ends right after step 1 (dones[1] = true):
        // δ_2 unaffected: 2.95                      -> A_2 = 2.95
        // δ_1 loses its bootstrap term: 2 - 0.5 = 1.5, and the carry from A_2
        //   into A_1 is also masked, so A_1 == δ_1 exactly -> A_1 = 1.5
        // δ_0 unaffected: 0.95                      -> A_0 = 0.95 + 0.72*1.5 = 2.03
        let rewards = [1.0, 2.0, 3.0];
        let values = [0.5, 0.5, 0.5, 0.5];
        let dones = [false, true, false];

        let advantages = calc_gae(&rewards, &values, &dones, 0.9, 0.8);

        let expected = [2.03, 1.5, 2.95];
        assert_eq!(advantages.len(), expected.len());
        for (actual, expected) in advantages.iter().zip(expected.iter()) {
            assert_close(*actual, *expected);
        }

        // The masking claim specifically: at the done boundary, A_1 should
        // equal its own δ_1 exactly, with zero contribution carried in from A_2.
        let delta_1 = rewards[1] + 0.9 * values[2] * 0.0 - values[1];
        assert_close(advantages[1], delta_1);
    }
}