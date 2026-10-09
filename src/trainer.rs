use candle_core::Device;
use candle_core::backprop::GradStore;
use candle_core::{Result, Tensor, DType};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use crate::nn::{ValueNet, PolicyNet};
use crate::rollout_buffer::RolloutBuffer;
use crate::config::{DeviceChoice, Config, PpoConfig}; 
use crate::env::{Env};
use rand::{seq::SliceRandom, SeedableRng, rngs::StdRng};

pub struct Trainer {
    value_net: ValueNet,
    policy_net: PolicyNet,
    value_map: VarMap,
    policy_map: VarMap,
    value_optimizer: AdamW,
    policy_optimizer: AdamW,
    device: Device,
    update_steps: usize,
    random_generator: StdRng,
}

pub struct UpdateStats {
    pub value_loss: f32,
    pub policy_loss: f32,
    pub policy_entropy: f32,
    pub policy_grad_norm: f32,
    pub value_grad_norm: f32,
    pub policy_grad_clip_fraction: f32,
    pub value_grad_clip_fraction: f32,
    pub actor_lr_current: f64,
    pub critic_lr_current: f64
}
struct LossStats {
    combined_loss: Tensor,
    value_loss: f32,
    policy_loss: f32,
    policy_entropy: f32,
}

impl Trainer {
    pub fn new(config: Config, num_inputs: usize, num_outputs: usize, actor_lr: f64, critic_lr: f64, device: DeviceChoice) -> anyhow::Result<Self>{
        let device = resolve_device(device)?;
        let value_map = VarMap::new();
        let policy_map = VarMap::new();
        let value_map_builder = VarBuilder::from_varmap(&value_map, DType::F32, &device);
        let policy_map_builder = VarBuilder::from_varmap(&policy_map, DType::F32, &device);
        let value_net = ValueNet::new(config.nn.clone(), num_inputs, 1, value_map_builder)?;
        let policy_net = PolicyNet::new(config.nn, num_inputs, num_outputs, policy_map_builder)?;
        let val_optimizer_params = ParamsAdamW {lr: critic_lr, weight_decay: 0.0, ..Default::default()};
        let pol_optimizer_params = ParamsAdamW {lr: actor_lr, weight_decay: 0.0, ..Default::default()};
        let mut value_optimizer = AdamW::new(value_map.all_vars(), val_optimizer_params)?;
        let mut policy_optimizer = AdamW::new(policy_map.all_vars(), pol_optimizer_params)?;  
        let update_steps = config.ppo.total_timesteps / config.ppo.rollout_steps;
        value_optimizer.set_learning_rate(critic_lr);
        policy_optimizer.set_learning_rate(actor_lr);

        let random_generator = if let Some(rand_seed) = config.random_seed {
            StdRng::seed_from_u64(rand_seed + 1)
        } else {
            rand::make_rng()
        };

        Ok(Self {
            value_net,
            policy_net,
            value_map,
            policy_map,
            value_optimizer,
            policy_optimizer,
            device,
            update_steps,
            random_generator,
        })
    }

    pub fn get_device(&self) -> Device {
        self.device.clone()
    }

    pub fn collect_rollouts(&self, rollout_buffer: &mut RolloutBuffer, env: &mut impl Env, num_steps: usize) -> anyhow::Result<()>{
        rollout_buffer.collect(env, &self.policy_net, &self.value_net, num_steps)?;
        Ok(())
    }

    pub fn update_step(&mut self, update_count: usize, rollout_buffers: &RolloutBuffer, ppo_config: &PpoConfig) -> anyhow::Result<UpdateStats> {
        let mut minibatch_counter = 0_usize;
        let mut policy_loss_total = 0.0_f32;
        let mut value_loss_total = 0.0_f32;
        let mut entropy_total = 0.0_f32;
        let mut value_total_grad_norm = 0.0_f32;
        let mut policy_total_grad_norm = 0.0_f32;
        let mut policy_num_grad_clips = 0_usize;
        let mut value_num_grad_clips = 0_usize;
        let rollout_tensors = rollout_buffers.to_tensors()?;
        let tensor_length: usize = rollout_tensors.obs.dim(0)?;
        let mut indices: Vec<u32> = (0..tensor_length as u32).collect();
        let run_fraction =  (1.0_f64 / self.update_steps as f64) * (self.update_steps - update_count) as f64;
        let mut actor_lr_current = ppo_config.actor_learning_rate * run_fraction;
        let mut critic_lr_current = ppo_config.critic_learning_rate * run_fraction;
        if let Some(lr_min_clamp) = ppo_config.lr_min_ratio {
            actor_lr_current = actor_lr_current.clamp(ppo_config.actor_learning_rate * lr_min_clamp, ppo_config.actor_learning_rate);
            critic_lr_current = critic_lr_current.clamp(ppo_config.critic_learning_rate * lr_min_clamp, ppo_config.critic_learning_rate); 
        }
        self.policy_optimizer.set_learning_rate(actor_lr_current);
        self.value_optimizer.set_learning_rate(critic_lr_current);
        for _ in 0..ppo_config.num_epochs {
            indices.shuffle(&mut self.random_generator);
            let batches = indices.chunks(ppo_config.minibatch);
            for chunk in batches {
                let index_tensor = Tensor::from_vec(Vec::from(chunk), chunk.len(), &self.device)?;
                let obs = rollout_tensors.obs.index_select(&index_tensor, 0)?;
                let actions = rollout_tensors.actions.index_select(&index_tensor, 0)?;
                let log_probs = rollout_tensors.log_probs.index_select(&index_tensor, 0)?;
                let mut advantages = rollout_tensors.advantages.index_select(&index_tensor, 0)?;
                if ppo_config.advantage_normalization {
                    advantages = normalize_advantages(&advantages)?};
                let returns = rollout_tensors.returns.index_select(&index_tensor, 0)?;
                let critic_value = self.value_net.forward(&obs)?;
                let log_prob_new = self.policy_net.log_prob(&obs, &actions)?;
                let sample_log_prob = self.policy_net.sample(&obs)?.2;
                let loss = combined_loss(&log_prob_new, 
                    &log_probs, 
                    &advantages, 
                    ppo_config.clip_epsilon, 
                    &critic_value, 
                    &returns, 
                    ppo_config.value_coeff, 
                    ppo_config.entropy_coeff,
                    &sample_log_prob)?;
                let mut grad = loss.combined_loss.backward()?;
                // Get the summed absolute value of the gradients
                let value_grad_norm = gradient_norm(&mut grad, &self.value_map)?;
                let policy_grad_norm = gradient_norm(&mut grad, &self.policy_map)?;
                // Gradient clipping (to avoid exploding gradients)
                if let Some(max_norm) = ppo_config.max_grad_norm {
                    gradient_clip(&mut grad, &self.value_map, value_grad_norm, max_norm)?;
                    gradient_clip(&mut grad, &self.policy_map, policy_grad_norm, max_norm)?;

                    if policy_grad_norm > max_norm {
                        policy_num_grad_clips += 1;
                    }
                    if value_grad_norm > max_norm {
                        value_num_grad_clips += 1;
                    }
                }
                self.value_optimizer.step(&grad)?;
                self.policy_optimizer.step(&grad)?;
                policy_total_grad_norm += policy_grad_norm;
                value_total_grad_norm += value_grad_norm;
                policy_loss_total += loss.policy_loss;
                value_loss_total += loss.value_loss;
                entropy_total += loss.policy_entropy;
                minibatch_counter += 1;
            }       
        }

        let num_minibatches = minibatch_counter as f32;
        let mean_val_loss = value_loss_total / num_minibatches; 
        let policy_loss_mean = policy_loss_total / num_minibatches;
        let policy_entropy_mean = entropy_total / num_minibatches;
        let policy_grad_mean = policy_total_grad_norm / num_minibatches;
        let value_grad_mean = value_total_grad_norm / num_minibatches;
        let policy_grad_clip_frac = policy_num_grad_clips as f32 / num_minibatches;
        let value_grad_clip_frac = value_num_grad_clips as f32 / num_minibatches;

        let update_stats = UpdateStats{
            value_loss: mean_val_loss,
            policy_loss: policy_loss_mean,
            policy_entropy: policy_entropy_mean,
            policy_grad_norm: policy_grad_mean,
            value_grad_norm: value_grad_mean,
            policy_grad_clip_fraction: policy_grad_clip_frac,
            value_grad_clip_fraction: value_grad_clip_frac,
            actor_lr_current,
            critic_lr_current,
        };
        Ok(update_stats)
    }
}

fn normalize_advantages(advantages: &Tensor) -> Result<Tensor> {
    let mean = advantages.mean_all()?;
    let std_dev = advantages.broadcast_sub(&mean)?.sqr()?.mean_all()?.sqrt()?;
    let norm_adv = advantages.broadcast_sub(&mean)?.broadcast_div(&(std_dev + 1e-8_f64)?)?;
    Ok(norm_adv)
}

fn gradient_norm(gradients: &GradStore, map: &VarMap) -> Result<f32> {
    let vars = map.all_vars();
    let mut sum_of_squares = 0.0_f32;
    for var in &vars {
        if let Some(grad) = gradients.get(var) {
            sum_of_squares += grad.sqr()?.sum_all()?.to_scalar::<f32>()?;
        }
    }
    let total_norm = sum_of_squares.sqrt();

    Ok(total_norm)
}

fn gradient_clip(gradients: &mut GradStore, map: &VarMap, gradient_norm: f32, max_grad_norm: f32) -> Result<()> {
    let vars = map.all_vars();
    if gradient_norm > max_grad_norm {
        let scale = (max_grad_norm / gradient_norm) as f64;
        for var in &vars {
            if let Some(grad) = gradients.get(var) {
                let clipped = (grad * scale)?;
                gradients.insert(var, clipped);
            }
        }
    }
    Ok(())
}

fn resolve_device(choice: DeviceChoice) -> anyhow::Result<candle_core::Device> {
    match choice {
        DeviceChoice::Cpu => Ok(Device::Cpu),
        DeviceChoice::Metal => Ok(Device::new_metal(0)?),
        DeviceChoice::Cuda => Ok(Device::new_cuda(0)?),
    }
}

fn clipped_surrogate_loss(
    log_prob_new: &Tensor,
    log_prob_old: &Tensor,
    advantages: &Tensor,
    clip_epsilon: f32,
) -> candle_core::Result<Tensor> {
    let log_ratio = log_prob_new.broadcast_sub(log_prob_old)?;
    let ratio_exp = log_ratio.exp()?;
    let ratio_exp_clipped = ratio_exp.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)?;
    let ratio_exp_advantage = ratio_exp.broadcast_mul(advantages)?;
    let ratio_exp_clipped_advantage = ratio_exp_clipped.broadcast_mul(advantages)?;
    let minimums = ratio_exp_advantage.minimum(&ratio_exp_clipped_advantage)?;
    let mean = minimums.mean_all()?;
    let mean_neg = mean.neg()?;
    Ok(mean_neg)
}

fn value_loss(current_values: &Tensor, returns: &Tensor) ->Result<Tensor> {
    // Calculates the prediction error of ValueNet (the critic). 
    // current_values = ValueNet's current prediction
    // returns = the old estimates predictions corrected by the real reward
    // Decreasing mse values over time: the critic improves its predictions
    let diff = current_values.broadcast_sub(returns)?;
    let diff_squared = diff.powf(2.0)?;
    let mse = diff_squared.mean_all()?; // Mean-squared error
    Ok(mse)
}

/// Entropy estimate of the squashed policy: the negated mean log-probability
/// of the minibatch's actions under the current policy. Because log_prob_new
/// already includes the tanh correction, saturated actions lower this estimate,
/// so the entropy bonus pushes the policy away from saturation.
fn entropy_bonus(log_prob_new: &Tensor) -> Result<Tensor> {
    let entropy = log_prob_new.mean_all()?.neg()?;
    Ok(entropy)
}

pub fn combined_loss(
    log_prob_new: &Tensor,
    log_prob_old: &Tensor,
    advantages: &Tensor,
    clip_epsilon: f32,
    current_values: &Tensor, 
    returns: &Tensor,
    value_coeff: f32, 
    entropy_coeff: f32,
    sample_log_prob: &Tensor,
    ) ->Result<LossStats> {
    let value_loss = value_loss(current_values, returns)?;
    let value_loss_scaled = (&value_loss * value_coeff as f64)?; 
    let entropy_bonus = entropy_bonus(sample_log_prob)?;
    let entropy_bonus_scaled = (&entropy_bonus * entropy_coeff as f64)?;
    let clipped_surrogate_loss = clipped_surrogate_loss(log_prob_new, log_prob_old, advantages, clip_epsilon)?;
    let surrogate_val_loss_combined = clipped_surrogate_loss.broadcast_add(&value_loss_scaled)?;
    let total_loss = surrogate_val_loss_combined.broadcast_sub(&entropy_bonus_scaled)?;
    Ok(LossStats {
        combined_loss: total_loss, 
        value_loss: value_loss.to_scalar::<f32>()?, 
        policy_loss: clipped_surrogate_loss.to_scalar()?, 
        policy_entropy: entropy_bonus.to_scalar::<f32>()?
    })
}