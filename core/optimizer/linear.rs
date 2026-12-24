use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    pub weights: Vec<f64>, // [in_features * out_features]
    pub biases: Vec<f64>,  // [out_features]
    pub grad_weights: Vec<f64>,
    pub grad_biases: Vec<f64>,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, lr: f64) -> Result<Self, &'static str> {
        if in_features == 0 || out_features == 0 {
            return Err("Linear layer dimensions must be non-zero");
        }

        let w_len = in_features.checked_mul(out_features).ok_or("Linear weight size overflow")?;
        let total = w_len + out_features;

        return Ok(Self {
            in_features,
            out_features,
            weights: vec![0.0; w_len],
            biases: vec![0.0; out_features],
            grad_weights: vec![0.0; w_len],
            grad_biases: vec![0.0; out_features],
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            m: vec![0.0; total],
            v: vec![0.0; total],
            t: 0,
        })
    }

    pub fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
        self.grad_biases.fill(0.0);
    }

    pub fn forward(&self, x: &[f64], batch: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != batch * self.in_features {
            return Err("Linear::forward input shape mismatch");
        }

        let mut out = vec![0.0; batch * self.out_features];

        for b in 0..batch {
            let x_row = &x[b * self.in_features..(b + 1) * self.in_features];
            let y_row = &mut out[b * self.out_features..(b + 1) * self.out_features];
            for o in 0..self.out_features {
                let mut acc = self.biases[o];
                for i in 0..self.in_features {
                    acc += x_row[i] * self.weights[i * self.out_features + o];
                }
                y_row[o] = acc;
            }
        }

        return Ok(out)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], batch: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != batch * self.in_features {
            return Err("Linear::backward input shape mismatch");
        }

        if grad_out.len() != batch * self.out_features {
            return Err("Linear::backward grad_out shape mismatch");
        }

        let mut grad_input = vec![0.0; batch * self.in_features];
        
        for b in 0..batch {
            let x_row = &x[b * self.in_features..(b + 1) * self.in_features];
            let go_row = &grad_out[b * self.out_features..(b + 1) * self.out_features];
            let gi_row = &mut grad_input[b * self.in_features..(b + 1) * self.in_features];

            for o in 0..self.out_features {
                let go = go_row[o];
                self.grad_biases[o] += go;
                for i in 0..self.in_features {
                    let w_idx = i * self.out_features + o;
                    self.grad_weights[w_idx] += x_row[i] * go;
                    gi_row[i] += self.weights[w_idx] * go;
                }
            }
        }
       
        return Ok(grad_input)
    }

    pub fn apply_optimizer<O: Optimizer>(&mut self, opt: &mut O) -> Result<(), &'static str> {
        let mut params = Vec::with_capacity(self.weights.len() + self.biases.len());
        params.extend_from_slice(&self.weights);
        params.extend_from_slice(&self.biases);

        let mut grads = Vec::with_capacity(self.grad_weights.len() + self.grad_biases.len());
        grads.extend_from_slice(&self.grad_weights);
        grads.extend_from_slice(&self.grad_biases);

        opt.step(&mut params, &grads)?;

        let w_len = self.weights.len();
        self.weights.copy_from_slice(&params[..w_len]);
        self.biases.copy_from_slice(&params[w_len..]);
        self.zero_grad();
        
        return Ok(())
    }
}

impl Optimizer for Linear {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        let total = self.weights.len() + self.biases.len();
        if params.len() != total || grads.len() != total || self.m.len() != total || self.v.len() != total {
            return Err("Linear::step length mismatch across params, grads, and moments");
        }

        self.t += 1;
        let exp = i32::try_from(self.t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(exp);
        let bc2 = 1.0 - self.beta2.powi(exp);

        for (((p, &g), m), v) in params.iter_mut().zip(grads.iter()).zip(self.m.iter_mut()).zip(self.v.iter_mut()) {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;

            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            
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