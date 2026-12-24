use crate::core::layers::linear::Linear;
use crate::core::transformer::TransformerConfig;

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

    pub fn forward(&self, x: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let mut h = self.fc1.forward(x, tokens)?;
        
        for v in &mut h {
            let c = 0.797_884_560_8 * (*v + 0.044_715 * v.powi(3));
            *v = 0.5 * *v * (1.0 + c.tanh());
        }

        return self.fc2.forward(&h, tokens)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let pre_activation = self.fc1.forward(x, tokens)?;
        let mut hidden = pre_activation.clone();

        for value in &mut hidden {
            let c = 0.797_884_560_8 * (*value + 0.044_715 * value.powi(3));
            *value = 0.5 * *value * (1.0 + c.tanh());
        }

        let grad_hidden = self.fc2.backward(&hidden, grad_out, tokens)?;
        let mut grad_pre = grad_hidden;

        for (value, grad) in pre_activation.iter().zip(&mut grad_pre) {
            let u = 0.797_884_560_8 * (value + 0.044_715 * value.powi(3));
            let tanh_u = u.tanh();
            let du = 0.797_884_560_8 * (1.0 + 0.134_145 * value.powi(2));
            let derivative = 0.5 * (1.0 + tanh_u)
                + 0.5 * value * (1.0 - tanh_u.powi(2)) * du;

            *grad *= derivative;
        }

        return self.fc1.backward(x, &grad_pre, tokens)
    }
}