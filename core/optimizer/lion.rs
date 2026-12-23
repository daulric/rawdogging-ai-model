use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Lion {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
    m: Vec<f64>,
}

impl Lion {
    pub fn new(len: usize, lr: f64, beta1: f64, beta2: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            weight_decay,
            m: vec![0.0; len],
        }
    }
}

impl Optimizer for Lion {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m])?;
        
        for ((p, &g), m) in params.iter_mut().zip(grads.iter()).zip(self.m.iter_mut()) {
            
            let update_dir = self.beta1 * *m + (1.0 - self.beta1) * g;
            let sign = if update_dir > 0.0 {
                1.0
            } else if update_dir < 0.0 {
                -1.0
            } else {
                0.0
            };

            if self.weight_decay != 0.0 {
                *p -= self.lr * self.weight_decay * *p;
            }

            *p -= self.lr * sign;
            *m = self.beta2 * *m + (1.0 - self.beta2) * g;
        }
        
        return Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
    }
}