use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::sigmoid};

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

// Actor network, see comments for critic network
impl PolicyNet{
    pub fn new(config: NnConfig, num_inputs: usize, action_dim: usize, vb: VarBuilder) -> Result<Self> {
        let mut layer_sizes: Vec<usize> = config.hidden_sizes.clone();
        layer_sizes.insert(0, num_inputs);
        let layers = layer_sizes.windows(2)
        .enumerate()
        .map(|(i, n)| linear(n[0], n[1], vb.pp(format!("l{i}"))))
        .collect::<candle_core::Result<Vec<Linear>>>()?; // Construct linear layers
        let mean_head = linear(*layer_sizes.last().unwrap(), action_dim, vb.pp("actions_out"))?;
        let gate_head = linear(*layer_sizes.last().unwrap(), action_dim, vb.pp("gate_out"))?;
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

        pub fn entropy(&self, obs: &Tensor) -> Result<Tensor> {
        let (_mean, gate) = self.forward(&obs)?;
        let gate_probs = sigmoid(&gate)?.clamp(LOG_EPS,1.0 - LOG_EPS)?;
        // −p·ln p − (1−p)·ln(1−p)
        let one_sub_p = self.tensor_ones.broadcast_sub(&gate_probs)?;
        let one_sub_p_log = one_sub_p.log()?;
        let p_mul_log_p = gate_probs.broadcast_mul(&gate_probs.log()?)?; 
        let mul_terms = one_sub_p.broadcast_mul(&one_sub_p_log)?;
        let entropy_pos = p_mul_log_p.broadcast_add(&mul_terms)?;
        let sum = entropy_pos.sum_keepdim(1)?;
        let entropy_neg = sum.neg()?;
        Ok(entropy_neg)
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

