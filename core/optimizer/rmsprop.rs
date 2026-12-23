use super::Optimizer;

#[derive(Clone, Debug)]
pub struct RMSProp {
    pub lr: f64,
    pub beta: f64,
    pub epsilon: f64,
    sq_avg: Vec<f64>,
}

impl RMSProp {
    pub fn new(len: usize, lr: f64, beta: f64, epsilon: f64) -> Self {
        Self {
            lr,
            beta,
            epsilon,
            sq_avg: vec![0.0; len],
        }
    }
}

impl Optimizer for RMSProp {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.sq_avg])?;
        for ((p, &g), s) in params.iter_mut().zip(grads.iter()).zip(self.sq_avg.iter_mut()) {
            *s = self.beta * *s + (1.0 - self.beta) * g * g;
            *p -= self.lr * g / (s.sqrt() + self.epsilon);
        }

        return Ok(())
    }

    fn reset(&mut self) {
        self.sq_avg.fill(0.0);
    }
}