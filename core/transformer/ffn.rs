use crate::core::layers::linear::Linear;
use crate::core::transformer::TransformerConfig;

#[derive(Clone, Debug)]
pub struct FeedForwardCache {
    pub x: Vec<f64>,
    pub pre_act: Vec<f64>,
    pub hidden: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl FeedForward {
    pub fn new(cfg: &TransformerConfig) -> Result<Self, &'static str> {
        cfg.validate()?;

        return Ok(Self {
            fc1: Linear::new(cfg.d_model, cfg.d_ff)?,
            fc2: Linear::new(cfg.d_ff, cfg.d_model)?,
        })
    }

    pub fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.fc2.zero_grad();
    }

    pub fn forward(&self, x: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let (out, _) = self.forward_cached(x, tokens)?;
        return Ok(out)
    }

    pub fn forward_cached(&self, x: &[f64], tokens: usize) -> Result<(Vec<f64>, FeedForwardCache), &'static str> {
        let pre_act = self.fc1.forward(x, tokens)?;
        let mut hidden = pre_act.clone();

        for v in &mut hidden {
            let c = 0.797_884_560_8 * (*v + 0.044_715 * v.powi(3));
            *v = 0.5 * *v * (1.0 + c.tanh());
        }

        let out = self.fc2.forward(&hidden, tokens)?;
        let cache = FeedForwardCache {
            x: x.to_vec(),
            pre_act,
            hidden,
        };
        return Ok((out, cache))
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let (_, cache) = self.forward_cached(x, tokens)?;
        return self.backward_cached(&cache, grad_out, tokens)
    }

    pub fn backward_cached(&mut self, cache: &FeedForwardCache, grad_out: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let mut grad_pre = self.fc2.backward(&cache.hidden, grad_out, tokens)?;

        for (value, grad) in cache.pre_act.iter().zip(&mut grad_pre) {
            let u = 0.797_884_560_8 * (value + 0.044_715 * value.powi(3));
            let tanh_u = u.tanh();
            let du = 0.797_884_560_8 * (1.0 + 0.134_145 * value.powi(2));
            let derivative = 0.5 * (1.0 + tanh_u)
                + 0.5 * value * (1.0 - tanh_u.powi(2)) * du;

            *grad *= derivative;
        }

        return self.fc1.backward(&cache.x, &grad_pre, tokens)
    }
}