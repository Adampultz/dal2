use candle_core::{Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, ops::sigmoid};

use crate::config::NnConfig;

const LOG_EPS: f64 = 1e-6;
pub struct ValueNet {
    layers: Vec<Linear>,
    output_layer: Linear
}
pub struct PolicyNet {
    layers: Vec<Linear>,
    mean_head: Linear,
    gate_head: Linear,
    log_std: Tensor,
    tensor_ones: Tensor,
}

/// The gates' entropy, for the log, and the bonus the loss uses: the entropy plus the pull towards
/// the open share, which together are minus the KL divergence from Bernoulli(open share).
pub struct GateTerms {
    pub entropy: Tensor,
    pub bonus: Tensor,
}

pub struct PolicySamples {
    pub action: Tensor, 
    pub action_tanh: Tensor,
    pub log_prob_combined: Tensor,
    pub gate_drawn: Tensor,
    pub log_prob: Tensor,
}

// Critic network
impl ValueNet{
    pub fn new(config: NnConfig, num_inputs: usize, num_ouputs: usize, vb: VarBuilder) -> Result<Self> {
        let mut layer_sizes: Vec<usize> = config.hidden_sizes.clone(); // Create vector of the size of each hidden layer
        layer_sizes.insert(0, num_inputs); // Add the size of the input layer at index 0 of the vector
        // Construct a vector of linear layers 
        let layers = layer_sizes.windows(2)
        .enumerate()
        .map(|(i, n)| linear(n[0], n[1], vb.pp(format!("l{i}"))))
        .collect::<candle_core::Result<Vec<Linear>>>()?; 

        // Construct the output layer on its own
        let output_layer = linear(*layer_sizes.last().unwrap(), num_ouputs, vb.pp("out"))?;
        Ok(Self{layers, output_layer})
    }


    pub fn forward(&self, obs: &Tensor) -> Result<Tensor> {
       let mut x = obs.clone();  // moves obs into x, no clone
        for layer in self.layers.iter() {
            x = layer.forward(&x)?.tanh()?; 
        }
        // Pass the output of the last hidden layer to the output layer and update output with no activation
        let output = self.output_layer.forward(&x)?;
        Ok(output)
    }

}

// The gate logits start at about ln(q / (1 − q)), so every gate starts open with probability
// about q, whatever the observation. That needs small starting weights: with candle's usual
// ones the logits spread so far between gates that the share ends up near half. At q = 0.5
// it's candle's usual linear layer, as before. Same variable names either way, so checkpoints
// load into both.
fn gate_head(in_dim: usize, out_dim: usize, open_share: f32, vb: VarBuilder) -> Result<Linear> {
    if open_share == 0.5 {
        return linear(in_dim, out_dim, vb);
    }
    let open_share = (open_share as f64).clamp(LOG_EPS, 1.0 - LOG_EPS);
    let weight = vb.get_with_hints((out_dim, in_dim), "weight", Init::Randn { mean: 0.0, stdev: 0.01 })?;
    let bias = vb.get_with_hints(out_dim, "bias", Init::Const((open_share / (1.0 - open_share)).ln()))?;
    Ok(Linear::new(weight, Some(bias)))
}

// The action means start close to 0 for every observation, so each dimension starts with no
// preferred direction. With candle's usual weights the means come out around ±1 at std 1, so a
// string moves the same way about 80% of the time and walks into one of its limits. Small
// output weights are the usual choice for PPO's policy head (CleanRL, Stable-Baselines3).
// Same variable names as before, so checkpoints still load.
fn mean_head(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let weight = vb.get_with_hints((out_dim, in_dim), "weight", Init::Randn { mean: 0.0, stdev: 0.01 })?;
    let bias = vb.get_with_hints(out_dim, "bias", Init::Const(0.0))?;
    Ok(Linear::new(weight, Some(bias)))
}

// Actor network, see comments for critic network
impl PolicyNet{
    /// The gates start open with probability `gate_open_share` on average.
    pub fn new(config: NnConfig, num_inputs: usize, action_dim: usize, gate_open_share: f32, vb: VarBuilder) -> Result<Self> {
        let mut layer_sizes: Vec<usize> = config.hidden_sizes.clone();
        layer_sizes.insert(0, num_inputs);
        let layers = layer_sizes.windows(2)
        .enumerate()
        .map(|(i, n)| linear(n[0], n[1], vb.pp(format!("l{i}"))))
        .collect::<candle_core::Result<Vec<Linear>>>()?; // Construct linear layers
        let mean_head = mean_head(*layer_sizes.last().unwrap(), action_dim, vb.pp("actions_out"))?;
        let gate_head = gate_head(*layer_sizes.last().unwrap(), action_dim, gate_open_share, vb.pp("gate_out"))?;
        let log_std = vb.get(action_dim, "log_std")?; // Used for calculating the gaussian log probability
        let tensor_ones =  Tensor::ones(action_dim, candle_core::DType::F32, vb.device())?;
        Ok(Self{layers, mean_head, gate_head, log_std, tensor_ones})
    }

    fn forward(&self, obs: &Tensor) -> Result<(Tensor, Tensor)> {
       let mut x = obs.clone();  // moves obs into x, no clone
        for layer in self.layers.iter() {
            x = layer.forward(&x)?.tanh()?; 
        }
        let mh = self.mean_head.forward(&x)?;
        let gh = self.gate_head.forward(&x)?;
        Ok((mh, gh))
    }

    /// Per sample, summed over the gates: the entropy −p·ln p − (1−p)·ln(1−p), and the bonus
    /// entropy + p·ln q + (1−p)·ln(1−q) with q the open share. The bonus is highest at p = q,
    /// so it keeps the gates exploring without pulling them towards half open. At q = 0.5 it's
    /// the entropy minus a constant, so its gradient is the plain entropy bonus's.
    pub fn gate_terms(&self, obs: &Tensor, open_share: f32) -> Result<GateTerms> {
        let (_mean, gate) = self.forward(&obs)?;
        let gate_probs = sigmoid(&gate)?.clamp(LOG_EPS,1.0 - LOG_EPS)?;
        let one_sub_p = self.tensor_ones.broadcast_sub(&gate_probs)?;
        let one_sub_p_log = one_sub_p.log()?;
        let p_mul_log_p = gate_probs.broadcast_mul(&gate_probs.log()?)?; 
        let mul_terms = one_sub_p.broadcast_mul(&one_sub_p_log)?;
        let entropy_pos = p_mul_log_p.broadcast_add(&mul_terms)?;
        let entropy = entropy_pos.sum_keepdim(1)?.neg()?;
        let open_share = (open_share as f64).clamp(LOG_EPS, 1.0 - LOG_EPS);
        let pull = gate_probs.affine(open_share.ln(), 0.0)?
            .broadcast_add(&one_sub_p.affine((1.0 - open_share).ln(), 0.0)?)?
            .sum_keepdim(1)?;
        let bonus = entropy.broadcast_add(&pull)?;
        Ok(GateTerms { entropy, bonus })
     }
    

    // Sample from the action space using a gaussian probability distribution
    pub fn sample(&self, obs: &Tensor) -> Result<PolicySamples> {
        let (mean, gate) = self.forward(obs)?; // The center of the probability distribution of possible actions
        let gate_probs = sigmoid(&gate)?;
        let gate_rand_vals = Tensor::rand(0.0f32, 1.0f32, gate.shape(), gate.device())?;
        let gate_drawn = gate_rand_vals.lt(&gate_probs)?.to_dtype(candle_core::DType::F32)?;
        let gate_log_prob = self.gate_log_prob(&gate_drawn, gate_probs)?;
        let eps = Tensor::randn(0.0f32, 1.0f32, mean.shape(), mean.device())?; // Random value for driving exploration of action space
        let log_std = &self.log_std;
        let action = (mean.clone() + log_std.exp()?.broadcast_mul(&eps))?; // Choose an action from the gaussian probability distribution over all possible actions
        let action_tanh = action.tanh()?;
        let log_prob = self.gaussian_log_prob(&mean, &action, &gate_drawn)?; // How likely is this action, gived the distribution. High = likely 
        let log_prob_combined = log_prob.broadcast_add(&gate_log_prob)?;
        let policy_samples = PolicySamples{action, action_tanh, log_prob_combined, gate_drawn, log_prob};
        Ok(policy_samples)
    }

    pub fn gate_log_prob(&self, gate: &Tensor, gate_probs:Tensor) ->Result<Tensor> {
        // g·ln p + (1 − g)·ln(1 − p)
        let gate_probs_clamped = gate_probs.clamp(LOG_EPS, 1.0 - LOG_EPS)?;
        let one_sub_drawn = self.tensor_ones.broadcast_sub(gate)?;
        let log_one_sub_p = &self.tensor_ones.broadcast_sub(&gate_probs_clamped)?.log()?;
        let drawn_log_mul_probs = gate.broadcast_mul(&gate_probs_clamped.log()?)?;
        let gate_log_prob = one_sub_drawn.broadcast_mul(log_one_sub_p)?.broadcast_add(&drawn_log_mul_probs)?;
        let gate_log_prob_sum = gate_log_prob.sum_keepdim(1)?;
        Ok(gate_log_prob_sum)
    }

    fn gaussian_log_prob(&self, mean: &Tensor, action: &Tensor, gates: &Tensor) -> Result<Tensor> {
        // log p(a) = Σ_i [ -0.5 * ((a_i - mean_i) / std_i)^2 - log(std_i) - 0.5*log(2π) ]
        let diff = action.broadcast_sub(mean)?;
        let log_std_exp = &self.log_std.exp()?;
        let div = (diff.broadcast_div(log_std_exp))?;
        let pow = div.powf(2.0)?;
        let neg_pow_half = pow.affine(-0.5, 0.0 as f64)?;
        let diff_log = neg_pow_half.broadcast_sub(&self.log_std)?;
        let log_pi_half = 0.5 * (2.0 * std::f32::consts::PI).ln();
        let action_tanh = action.tanh()?;
        let action_tanh_sub = action_tanh.powf(2.0)?.affine(-1.0, 1.0 + 1e-6_f64)?.log()?;
        let log_prob = diff_log.affine(1.0, -log_pi_half as f64)?.broadcast_sub(&action_tanh_sub)?;
        // Cloased gates contribute 0 to the log probability
        let log_prob_gated = log_prob.broadcast_mul(&gates)?;
        let log_prob_sum = log_prob_gated.sum_keepdim(1)?;
        Ok(log_prob_sum)
    }

    pub fn log_prob(&self, obs: &Tensor, action: &Tensor, gate_drawn: &Tensor) -> Result<Tensor> {
        let (mean, gate) = self.forward(obs)?; // The center of the probability distribution of possible actions
        let log_prob = self.gaussian_log_prob(&mean, action, &gate_drawn)?;
        let gate_probs = sigmoid(&gate)?;
        let gate_log_prob = self.gate_log_prob(&gate_drawn, gate_probs)?;
        let summed_log_prob = log_prob.broadcast_add(&gate_log_prob)?;
        Ok(summed_log_prob)
    }

    pub fn get_log_std(&self) -> Result<&Tensor> {
        let log_std = &self.log_std;
        Ok(log_std)
    }

}


#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    const OBS: usize = 40;
    const GATES: usize = 8;

    fn policy(open_share: f32) -> PolicyNet {
        let map = VarMap::new();
        let vb = VarBuilder::from_varmap(&map, DType::F32, &Device::Cpu);
        let config = NnConfig { hidden_sizes: vec![64, 64] };
        PolicyNet::new(config, OBS, GATES, open_share, vb).unwrap()
    }

    fn observations() -> Tensor {
        Tensor::rand(0.0f32, 1.0f32, (2000, OBS), &Device::Cpu).unwrap()
    }

    fn open_share_drawn(net: &PolicyNet) -> f32 {
        let samples = net.sample(&observations()).unwrap();
        samples.gate_drawn.mean_all().unwrap().to_scalar::<f32>().unwrap()
    }

    #[test]
    fn gates_start_open_at_the_configured_share() {
        let share = open_share_drawn(&policy(0.3));
        assert!((share - 0.3).abs() < 0.05, "{share}");
        // Every gate, not just their average: with small starting weights none strays far
        let samples = policy(0.3).sample(&observations()).unwrap();
        let per_gate = samples.gate_drawn.mean(0).unwrap().to_vec1::<f32>().unwrap();
        assert!(per_gate.iter().all(|share| (share - 0.3).abs() < 0.06), "{per_gate:?}");
    }

    // Every action dimension moves either way about equally often from the start
    #[test]
    fn actions_start_without_a_preferred_direction() {
        let samples = policy(0.3).sample(&observations()).unwrap();
        let positive = samples.action.gt(0.0f32).unwrap().to_dtype(DType::F32).unwrap();
        let per_dim = positive.mean(0).unwrap().to_vec1::<f32>().unwrap();
        // The small weights still tilt a dimension by a few percent; candle's usual ones gave 16 to 84%
        assert!(per_dim.iter().all(|share| (share - 0.5).abs() < 0.1), "{per_dim:?}");
    }

    #[test]
    fn at_half_open_the_bonus_is_the_entropy_less_a_constant() {
        let net = policy(0.5);
        let terms = net.gate_terms(&observations(), 0.5).unwrap();
        let difference = (terms.entropy - terms.bonus).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let expected = GATES as f32 * 2.0_f32.ln();
        assert!(difference.iter().all(|d| (d - expected).abs() < 1e-4), "{:?}", &difference[..4]);
    }

    // Per gate, the bonus is -KL(Bernoulli(p) || Bernoulli(q)): zero at p = q and below it elsewhere
    #[test]
    fn the_bonus_is_highest_where_the_gates_are_open_at_the_share() {
        let bonus_at = |p: f64, q: f64| {
            let entropy = -(p * p.ln() + (1.0 - p) * (1.0 - p).ln());
            entropy + p * q.ln() + (1.0 - p) * (1.0 - q).ln()
        };
        assert!(bonus_at(0.3, 0.3).abs() < 1e-12);
        for p in [0.05, 0.2, 0.4, 0.5, 0.8] {
            assert!(bonus_at(p, 0.3) < 0.0, "{p}");
        }
        // The network's version agrees with it: a fresh net at 0.3 has its bonus close to the top
        let net = policy(0.3);
        let terms = net.gate_terms(&observations(), 0.3).unwrap();
        let per_gate = terms.bonus.mean_all().unwrap().to_scalar::<f32>().unwrap() / GATES as f32;
        let half_open = policy(0.5).gate_terms(&observations(), 0.3).unwrap().bonus.mean_all().unwrap().to_scalar::<f32>().unwrap() / GATES as f32;
        assert!(per_gate > half_open, "{per_gate} vs {half_open}");
    }
}
