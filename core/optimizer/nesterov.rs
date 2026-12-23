use super::Optimizer;

#[derive(Debug, Clone)]
pub struct Nesterov {
    pub lr: f64,
    pub beta: f64,
    velocity: Vec<f64>
}

impl Nesterov {
    pub fn new(len: usize, lr: f64, beta: f64) -> Self {
        return Self {
            lr, beta,
            velocity: vec![0.0; len],
        }
    }
}

impl Optimizer for Nesterov {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.velocity])?;

        for ((p, &g), v) in params.iter_mut().zip(grads.iter()).zip(self.velocity.iter_mut()) {
            *v = self.beta * *v + g;
            *p -= self.lr * (self.beta * *v + g);
        }

        return Ok(());
    }

    fn reset(&mut self) {
        self.velocity.fill(0.0);
    }
}