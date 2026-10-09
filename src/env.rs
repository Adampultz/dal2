use anyhow::Result;
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

use crate::config::{Config, EnvironmentConfig};

pub trait Env {
    fn reset(&mut self) -> Result<Vec<f32>>;
    fn step(&mut self, action: Vec<f32>) -> Result<(Vec<f32>, f32, bool)>;
}

/// Fast, synthetic environment for validating PPO's own correctness before
/// pointing training at the real, slow, real-time SuperCollider environment.
///
/// State is a `2K`-length vector, alternating `[freq_0, amp_0, freq_1, amp_1,
/// ...]`, updated by the same relative-percentage-change-and-clamp rule the
/// real environment will use. The observation returned IS the state itself —
/// no spectrum-like transform — so this is deliberately a fully-observed,
/// easier problem than the real one: if PPO can't learn here, it's an
/// algorithm bug, not an environment issue.
pub struct MockEnv {
    config: Config,
    state: Vec<f32>,
    target: Vec<f32>,
    step_count: usize,
    random_generator: StdRng,
}

impl MockEnv {
    pub fn new(config: &Config) -> Self {
        let dim = config.env.k * 2;
        let mut random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed)
        } else {
            rand::make_rng()
        };

        let target = Self::random_state(&mut random_generator, dim, &config.env);
        let state = vec![0.0; dim];

        Self {
            config: config.clone(),
            state,
            target,
            step_count: 0,
            random_generator,
        }
    }

    /// Random `[freq_0, amp_0, freq_1, amp_1, ...]` vector, each slot drawn
    /// uniformly within its real bound (freq slots in `[freq_min_hz,
    /// freq_max_hz]`, amp slots in `[amp_min, amp_max]`).
    fn random_state(rng: &mut impl Rng, dim: usize, config: &EnvironmentConfig) -> Vec<f32> {
        (0..dim)
            .map(|i| {
                if i % 2 == 0 {
                    rng.random_range(config.freq_min_hz.ln()..config.freq_max_hz.ln()).exp()
                } else {
                    rng.random_range(config.amp_min..config.amp_max)
                }
            })
            .collect()
    }

    /// Negative RMS distance between the normalized state and the normalized
    /// target, so the reward stays in [-1, 0] regardless of K or the ranges.
    fn reward(&self) -> f32 {
        let dist_sq: f32 = self
            .state
            .iter()
            .zip(self.target.iter())
            .enumerate()
            .map(|(i, (&s, &t))| (self.normalize_slot(i, s) - self.normalize_slot(i, t)).powi(2))
            .sum();
        -(dist_sq / self.state.len() as f32).sqrt()
    }


        /// Scales one state slot into [0, 1] using its configured range.
    /// Even slots are frequencies, odd slots are amplitudes.
    fn normalize_slot(&self, i: usize, value: f32) -> f32 {
        if i % 2 == 0 {
            (value.ln() - self.config.env.freq_min_hz.ln()) / (self.config.env.freq_max_hz.ln() - self.config.env.freq_min_hz.ln())
        } else {
            (value - self.config.env.amp_min) / (self.config.env.amp_max - self.config.env.amp_min)
        }
    }

    /// The observation the agent sees: the state, each slot scaled to [0, 1].
    fn observation(&self) -> Vec<f32> {
        self.state
            .iter()
            .enumerate()
            .map(|(i, &v)| self.normalize_slot(i, v))
            .collect()
    }


    /// One slot's update: `new = clamp(current * (1 + action * pct_ceiling), min, max)`.
    /// Same rule the real environment will apply to actual oscillator params.
    fn apply_action_slot(current: f32, action: f32, pct_ceiling: f32, min: f32, max: f32) -> f32 {
        let pct_change = action.clamp(-1.0, 1.0) * pct_ceiling;
        (current * (1.0 + pct_change)).clamp(min, max)
    }
}

impl Env for MockEnv {
    fn reset(&mut self) -> Result<Vec<f32>> {
        self.state = Self::random_state(&mut self.random_generator, self.state.len(), &self.config.env);
        self.step_count = 0;
        Ok(self.observation())
    }

    fn step(&mut self, action: Vec<f32>) -> Result<(Vec<f32>, f32, bool)> {
        debug_assert_eq!(
            action.len(),
            self.state.len(),
            "action/state length mismatch"
        );

        for (i, a) in action.iter().enumerate() {
            self.state[i] = if i % 2 == 0 {
                Self::apply_action_slot(
                    self.state[i],
                    *a,
                    self.config.env.freq_pct_ceiling,
                    self.config.env.freq_min_hz,
                    self.config.env.freq_max_hz,
                )
            } else {
                Self::apply_action_slot(
                    self.state[i],
                    *a,
                    self.config.env.amp_pct_ceiling,
                    self.config.env.amp_min,
                    self.config.env.amp_max,
                )
            };
        }

        self.step_count += 1;
        let done = self.step_count >= self.config.env.episode_horizon;
        let reward = self.reward();

        Ok((self.observation(), reward, done))
    }
}



/// Real, SuperCollider-backed environment (OSC control + cpal/BlackHole audio
/// capture + FFT). Not implemented yet — this is build-order step 7, after
/// PPO has been validated against `MockEnv`. Stubbed here only so the module
/// compiles with both `Env` implementors in place.
pub struct OscillatorEnv {}

impl Env for OscillatorEnv {
    fn reset(&mut self) -> Result<Vec<f32>> {
        todo!("real environment — build order step 7")
    }

    fn step(&mut self, _action: Vec<f32>) -> Result<(Vec<f32>, f32, bool)> {
        todo!("real environment — build order step 7")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn reset_returns_correct_length_and_bounds() {
        let config = Config::default();
        let mut env = MockEnv::new(&config);
        let obs = env.reset().unwrap();

        assert_eq!(obs.len(), config.env.k * 2);
                for (i, &v) in obs.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&v),
                "slot {i} not normalized to [0, 1]: {v}"
            );
        }

    }

    #[test]
    fn zero_action_leaves_state_and_reward_unchanged() {
        let config = Config::default();
        let mut env = MockEnv::new(&config);
        let obs_before = env.reset().unwrap();
        let reward_before = env.reward();

        let zero_action = vec![0.0; config.env.k * 2];
        let (obs_after, reward_after, _done) = env.step(zero_action).unwrap();

        assert_eq!(obs_before, obs_after);
        assert_eq!(reward_before, reward_after);
    }

    #[test]
    fn action_toward_target_increases_reward() {
        let config = Config::default();;
        let mut env = MockEnv::new(&config);
        let dim = config.env.k * 2;

        // Deterministic, not random: pin state at each slot's minimum and
        // target at each slot's maximum, so "moving toward target" is
        // unambiguous (every action pushes the same direction) and a single
        // small pct-ceiling step can't overshoot past it.
        env.state = (0..dim)
            .map(|i| if i % 2 == 0 { config.env.freq_min_hz } else { config.env.amp_min })
            .collect();
        env.target = (0..dim)
            .map(|i| if i % 2 == 0 { config.env.freq_max_hz } else { config.env.amp_max })
            .collect();

        let reward_before = env.reward();
        let action = vec![1.0; dim];
        let (_obs, reward_after, _done) = env.step(action).unwrap();

        assert!(
            reward_after > reward_before,
            "reward should improve moving toward target: {reward_before} -> {reward_after}"
        );
    }

    #[test]
    fn done_flips_exactly_at_episode_horizon() {
        let config = Config::default();;
        let mut env = MockEnv::new(&config);
        env.reset().unwrap();

        let zero_action = vec![0.0; config.env.k * 2];
        for step_idx in 1..=config.env.episode_horizon {
            let (_obs, _reward, is_done) = env.step(zero_action.clone()).unwrap();
            if step_idx < config.env.episode_horizon {
                assert!(!is_done, "done set too early at step {step_idx}");
            } else {
                assert!(is_done, "done not set at final step {step_idx}");
            }
        }
    }

    fn config_with_seed(seed: u64) -> Config {
        let mut config = Config::default();
        config.random_seed = Some(seed);
        config
    }

    #[test]
    fn same_seed_gives_same_target() {
        let env_a = MockEnv::new(&config_with_seed(7));
        let env_b = MockEnv::new(&config_with_seed(7));
        assert_eq!(env_a.target, env_b.target);
    }

    #[test]
    fn different_seeds_give_different_targets() {
        let env_a = MockEnv::new(&config_with_seed(7));
        let env_b = MockEnv::new(&config_with_seed(8));
        assert_ne!(env_a.target, env_b.target);
    }

    #[test]
    fn same_seed_gives_same_sequence_of_reset_states() {
        let mut env_a = MockEnv::new(&config_with_seed(7));
        let mut env_b = MockEnv::new(&config_with_seed(7));
        for episode in 0..5 {
            let obs_a = env_a.reset().unwrap();
            let obs_b = env_b.reset().unwrap();
            assert_eq!(obs_a, obs_b, "reset states differ at episode {episode}");
        }
    }
}
