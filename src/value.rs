use std::io::LineWriter;
use candle_core::{Result, Tensor};
use candle_nn::{Linear, VarBuilder, VarMap, linear};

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

impl ValueNet{
    pub fn new(config: NnConfig, num_inputs: usize, num_ouputs: usize, vb: VarBuilder) -> Result<Self> {
        let mut layer_sizes: Vec<usize> = config.hidden_sizes.clone();
        layer_sizes.insert(0, num_inputs);
        let layers = layer_sizes.windows(2)
        .enumerate()
        .map(|(i, n)| linear(n[0], n[1], vb.pp(format!("l{i}"))))
        .collect::<candle_core::Result<Vec<Linear>>>()?; 
        let output_layer = linear(*layer_sizes.last().unwrap(), num_ouputs, vb.pp("out"))?;
        // Append output_layer here
        Ok(Self{layers, config, output_layer})
    }
}

impl PolicyNet{
    pub fn new(config: NnConfig, num_inputs: usize, action_dim: usize, vb: VarBuilder) -> Result<Self> {
        let mut layer_sizes: Vec<usize> = config.hidden_sizes.clone();
        layer_sizes.insert(0, num_inputs);
        let layers = layer_sizes.windows(2)
        .enumerate()
        .map(|(i, n)| linear(n[0], n[1], vb.pp(format!("l{i}"))))
        .collect::<candle_core::Result<Vec<Linear>>>()?; 
        let mean_head = linear(*layer_sizes.last().unwrap(), action_dim, vb.pp("out"))?;
        let log_std = vb.get(action_dim, "log_std")?;
        // Append output_layer here
        Ok(Self{layers, config, mean_head, log_std})
    }
}