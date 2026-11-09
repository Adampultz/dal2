use candle_core::{Device, Result, Tensor, Var};
use candle_core::backprop::GradStore;
use candle_nn::{ParamsAdamW, VarMap};
use std::collections::HashMap;
use std::path::Path;

const STEP_KEY: &str = "__step_t__";

struct AdamVar {
    name: String,
    var: Var,
    first_moment: Var,
    second_moment: Var,
}

/// AdamW with the same update rule as candle 0.11's, whose running averages and step count
/// can't be read from outside. This one can save them, so training can resume where it stopped.
pub struct ResumableAdamW {
    vars: Vec<AdamVar>,
    params: ParamsAdamW,
    step_t: usize,
}

impl ResumableAdamW {
    pub fn new(vars: &VarMap, params: ParamsAdamW) -> Result<Self> {
        let data = vars.data().lock().unwrap();
        let vars = data
            .iter()
            .filter(|(_, var)| var.dtype().is_float())
            .map(|(name, var)| {
                Ok(AdamVar {
                    name: name.clone(),
                    var: var.clone(),
                    first_moment: Var::zeros(var.shape(), var.dtype(), var.device())?,
                    second_moment: Var::zeros(var.shape(), var.dtype(), var.device())?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { vars, params, step_t: 0 })
    }

    pub fn set_learning_rate(&mut self, lr: f64) {
        self.params.lr = lr;
    }

    pub fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.step_t += 1;
        let lr = self.params.lr;
        let lr_lambda = lr * self.params.weight_decay;
        let (beta1, beta2) = (self.params.beta1, self.params.beta2);
        let scale_m = 1f64 / (1f64 - beta1.powi(self.step_t as i32));
        let scale_v = 1f64 / (1f64 - beta2.powi(self.step_t as i32));
        for var in &self.vars {
            let theta = &var.var;
            let (m, v) = (&var.first_moment, &var.second_moment);
            if let Some(g) = grads.get(theta) {
                let next_m = ((m.as_tensor() * beta1)? + (g * (1.0 - beta1))?)?;
                let next_v = ((v.as_tensor() * beta2)? + (g.sqr()? * (1.0 - beta2))?)?;
                let m_hat = (&next_m * scale_m)?;
                let v_hat = (&next_v * scale_v)?;
                let next_theta = (theta.as_tensor() * (1f64 - lr_lambda))?;
                let adjusted_grad = (m_hat / (v_hat.sqrt()? + self.params.eps)?)?;
                let next_theta = (next_theta - (adjusted_grad * lr)?)?;
                m.set(&next_m)?;
                v.set(&next_v)?;
                theta.set(&next_theta)?;
            }
        }
        Ok(())
    }

    /// Writes the running averages, by parameter name, and the step count.
    pub fn save_state(&self, path: &Path) -> Result<()> {
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for var in &self.vars {
            tensors.insert(format!("{}.m", var.name), var.first_moment.as_tensor().clone());
            tensors.insert(format!("{}.v", var.name), var.second_moment.as_tensor().clone());
        }
        tensors.insert(STEP_KEY.to_string(), Tensor::new(&[self.step_t as i64], &Device::Cpu)?);
        candle_core::safetensors::save(&tensors, path)
    }

    /// Reads back what `save_state` wrote. Nothing changes if anything is missing or the wrong
    /// shape, so a checkpoint from a different network can't leave it half loaded.
    pub fn load_state(&mut self, path: &Path, device: &Device) -> Result<()> {
        let tensors = candle_core::safetensors::load(path, device)?;
        let find = |key: &str| {
            tensors.get(key).ok_or_else(|| candle_core::Error::Msg(format!("{key} is missing from the optimizer state in {}", path.display())))
        };
        for var in &self.vars {
            for key in [format!("{}.m", var.name), format!("{}.v", var.name)] {
                let found = find(&key)?;
                if found.dims() != var.var.dims() {
                    candle_core::bail!("{key} has shape {:?} in {}, but the network has {:?}", found.dims(), path.display(), var.var.dims());
                }
            }
        }
        let step_t = find(STEP_KEY)?.to_vec1::<i64>()?[0] as usize;
        for var in &self.vars {
            var.first_moment.set(find(&format!("{}.m", var.name))?)?;
            var.second_moment.set(find(&format!("{}.v", var.name))?)?;
        }
        self.step_t = step_t;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn step_count(&self) -> usize {
        self.step_t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use candle_nn::{AdamW, Init, Optimizer, VarBuilder};

    // Two parameters with fixed values, and a loss whose gradients keep changing as they move
    fn network(start: f32) -> (VarMap, Vec<Var>) {
        let map = VarMap::new();
        let builder = VarBuilder::from_varmap(&map, DType::F32, &Device::Cpu);
        builder.get_with_hints((2, 3), "weights", Init::Const(start as f64)).unwrap();
        builder.get_with_hints(4, "bias", Init::Const(start as f64 / 2.0)).unwrap();
        let vars = map.all_vars();
        (map, vars)
    }

    fn gradients(vars: &[Var], round: usize) -> GradStore {
        let mut loss = Tensor::new(0.0_f32, &Device::Cpu).unwrap();
        for var in vars {
            let target = (round as f64 * 0.1).sin();
            let term = (var.as_tensor() - target).unwrap().sqr().unwrap().sum_all().unwrap();
            loss = (loss + term).unwrap();
        }
        loss.backward().unwrap()
    }

    fn values(map: &VarMap) -> Vec<(String, Vec<f32>)> {
        let data = map.data().lock().unwrap();
        let mut values: Vec<_> = data.iter()
            .map(|(name, var)| (name.clone(), var.as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap()))
            .collect();
        values.sort_by(|a, b| a.0.cmp(&b.0));
        values
    }

    fn params() -> ParamsAdamW {
        ParamsAdamW { lr: 0.01, weight_decay: 0.0, ..Default::default() }
    }

    #[test]
    fn it_moves_exactly_like_candles_adamw() {
        for weight_decay in [0.0, 0.01] {
            let settings = ParamsAdamW { weight_decay, ..params() };
            let (candle_map, candle_vars) = network(0.5);
            let (our_map, our_vars) = network(0.5);
            let mut candle_optimizer = AdamW::new(candle_vars.clone(), settings.clone()).unwrap();
            let mut ours = ResumableAdamW::new(&our_map, settings).unwrap();
            for round in 0..50 {
                candle_optimizer.step(&gradients(&candle_vars, round)).unwrap();
                ours.step(&gradients(&our_vars, round)).unwrap();
                if round == 25 {
                    candle_optimizer.set_learning_rate(0.003);
                    ours.set_learning_rate(0.003);
                }
                assert_eq!(values(&our_map), values(&candle_map), "round {round}");
            }
        }
    }

    #[test]
    fn stopping_and_resuming_gives_the_same_result_as_carrying_on() {
        let path = std::env::temp_dir().join(format!("dal2_optim_test_{}.safetensors", std::process::id()));
        let (whole_map, whole_vars) = network(0.5);
        let mut whole = ResumableAdamW::new(&whole_map, params()).unwrap();
        for round in 0..40 {
            whole.step(&gradients(&whole_vars, round)).unwrap();
        }

        let (first_map, first_vars) = network(0.5);
        let mut first = ResumableAdamW::new(&first_map, params()).unwrap();
        for round in 0..20 {
            first.step(&gradients(&first_vars, round)).unwrap();
        }
        first.save_state(&path).unwrap();
        // A new start with other values, then the saved weights and state are put back
        let (resumed_map, resumed_vars) = network(9.0);
        let mut resumed = ResumableAdamW::new(&resumed_map, params()).unwrap();
        for (name, value) in first_map.data().lock().unwrap().iter() {
            resumed_map.data().lock().unwrap()[name].set(value.as_tensor()).unwrap();
        }
        resumed.load_state(&path, &Device::Cpu).unwrap();
        assert_eq!(resumed.step_count(), 20);
        for round in 20..40 {
            resumed.step(&gradients(&resumed_vars, round)).unwrap();
        }
        assert_eq!(values(&resumed_map), values(&whole_map));

        // Without the state, the result differs, so this really tests something
        let (fresh_map, fresh_vars) = network(9.0);
        let mut fresh = ResumableAdamW::new(&fresh_map, params()).unwrap();
        for (name, value) in first_map.data().lock().unwrap().iter() {
            fresh_map.data().lock().unwrap()[name].set(value.as_tensor()).unwrap();
        }
        for round in 20..40 {
            fresh.step(&gradients(&fresh_vars, round)).unwrap();
        }
        assert_ne!(values(&fresh_map), values(&whole_map));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_state_that_does_not_fit_is_refused_and_changes_nothing() {
        let path = std::env::temp_dir().join(format!("dal2_optim_test_misfit_{}.safetensors", std::process::id()));
        let other = VarMap::new();
        VarBuilder::from_varmap(&other, DType::F32, &Device::Cpu)
            .get_with_hints((5, 5), "weights", Init::Const(1.0)).unwrap();
        ResumableAdamW::new(&other, params()).unwrap().save_state(&path).unwrap();

        let (map, vars) = network(0.5);
        let mut optimizer = ResumableAdamW::new(&map, params()).unwrap();
        optimizer.step(&gradients(&vars, 0)).unwrap();
        let error = optimizer.load_state(&path, &Device::Cpu).unwrap_err().to_string();
        assert!(error.contains("shape") || error.contains("missing"), "{error}");
        assert_eq!(optimizer.step_count(), 1);
        let _ = std::fs::remove_file(&path);
    }
}
