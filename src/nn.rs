use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear};

use crate::config::NnConfig;

pub struct ValueNet {
    config: NnConfig,
    layers: Vec<Linear>,
    output_layer: Linear
}
pub struct PolicyNet {
    config: NnConfig,
    layers: Vec<Linear>,
    mean_head: Linear,
    log_std: Tensor,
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
        Ok(Self{layers, config, output_layer})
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
        let mean_head = linear(*layer_sizes.last().unwrap(), action_dim, vb.pp("out"))?;
        let log_std = vb.get(action_dim, "log_std")?; // Used for calculating the gaussian log probability
        Ok(Self{layers, config, mean_head, log_std})
    }

    fn forward(&self, obs: &Tensor) -> Result<Tensor> {
       let mut x = obs.clone();  // moves obs into x, no clone
        for layer in self.layers.iter() {
            x = layer.forward(&x)?.tanh()?; 
        }
        let mh = self.mean_head.forward(&x)?;
        Ok(mh)
    }

    // Sample from the action space using a gaussian probability distribution
    pub fn sample(&self, obs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let mean = self.forward(obs)?; // The center of the probability distribution of possible actions
        let eps = Tensor::randn(0.0f32, 1.0f32, mean.shape(), mean.device())?; // Random value for driving exploration of action space
        let log_std = &self.log_std;
        let action = (mean.clone() + log_std.exp()?.broadcast_mul(&eps))?; // Choose an action from the gaussian probability distribution over all possible actions
        let action_tanh = action.tanh()?;
        let log_prob = self.gaussian_log_prob(&mean, &action)?; // How likely is this action, gived the distribution. High = likely 
        Ok((action, action_tanh, log_prob))
    }

    fn gaussian_log_prob(&self, mean: &Tensor, action: &Tensor) -> Result<Tensor> {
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
        let log_prob_sum = log_prob.sum_keepdim(1)?;
        Ok(log_prob_sum)
    }

    pub fn log_prob(&self, obs: &Tensor, action: &Tensor) -> Result<Tensor> {
        let mean = self.forward(obs)?; // The center of the probability distribution of possible actions
        let log_prob = self.gaussian_log_prob(&mean, action)?;
        Ok(log_prob)
    }

    pub fn get_log_std(&self) -> Result<&Tensor> {
        let log_std = &self.log_std;
        Ok(log_std)
    }

}

