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
}