use super::Optimizer;

#[derive(Clone, Debug)]
pub struct AdaDelta {
    pub rho: f64,
    pub epsilon: f64,
    sq_grad: Vec<f64>,
    sq_delta: Vec<f64>,
}

impl AdaDelta {
    pub fn new(len: usize, rho: f64, epsilon: f64) -> Self {
        return Self {
            rho,
            epsilon,
            sq_grad: vec![0.0; len],
            sq_delta: vec![0.0; len],
        }
    }
}

impl Optimizer for AdaDelta {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.sq_grad, &self.sq_delta])?;
        for (((p, &g), eg), ed) in params.iter_mut().zip(grads.iter()).zip(self.sq_grad.iter_mut()).zip(self.sq_delta.iter_mut()) {
            *eg = self.rho * *eg + (1.0 - self.rho) * g * g;

            let rms_g = (*eg + self.epsilon).sqrt();
            let rms_d = (*ed + self.epsilon).sqrt();
            let delta = -(rms_d / rms_g) * g;

            *ed = self.rho * *ed + (1.0 - self.rho) * delta * delta;
            *p += delta;
        }

        return Ok(())
    }

    fn reset(&mut self) {
        self.sq_grad.fill(0.0);
        self.sq_delta.fill(0.0);
    }
}