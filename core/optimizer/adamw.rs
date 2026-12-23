use super::Optimizer;

#[derive(Clone, Debug)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl AdamW {
    pub fn new(len: usize, lr: f64, beta1: f64, beta2: f64, epsilon: f64, weight_decay: f64) -> Self {
        return Self {
            lr,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m, &self.v])?;
        self.t += 1;

        let exp = i32::try_from(self.t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(exp);
        let bc2 = 1.0 - self.beta2.powi(exp);

        for (((p, &g), m), v) in params.iter_mut().zip(grads.iter()).zip(self.m.iter_mut()).zip(self.v.iter_mut()) {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;

            let m_hat = *m / bc1;
            let v_hat = *v / bc2;

            *p -= self.lr * self.weight_decay * *p;
            *p -= self.lr * m_hat / (v_hat.sqrt() + self.epsilon);
        }

        return Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
    }
}