use super::Optimizer;

#[derive(Debug, Clone)]
pub struct Sdg {
    pub lr: f64,
}

impl Sdg {
    pub fn new(lr: f64) -> Self {
        return Self { lr };
    }
}

impl Optimizer for Sdg {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[])?;

        for (p, &g) in params.iter_mut().zip(grads.iter()) {
            *p -= self.lr * g;
        }

        return Ok(());
    }

    fn reset(&mut self) {}
}