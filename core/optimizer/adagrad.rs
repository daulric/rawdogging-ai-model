use super::Optimizer;

#[derive(Debug, Clone)]
pub struct AdaGrad {
    pub lr: f64,
    pub epsilon: f64,
    accum: Vec<f64>,
}

impl AdaGrad {
    pub fn new(len: usize, lr: f64, epsilon: f64) -> Self {
        return Self {
            lr,
            epsilon,
            accum: vec![0.0; len],
        }
    }
}

impl Optimizer for AdaGrad {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.accum])?;

        for ((p, &g), acc) in params.iter_mut().zip(grads.iter()).zip(self.accum.iter_mut()) {
            *acc += g * g;
            *p -= self.lr * g / (acc.sqrt() + self.epsilon);
        }

        return Ok(())
    }

    fn reset(&mut self) {
        self.accum.fill(0.0);
    }
}