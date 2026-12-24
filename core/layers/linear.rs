#[derive(Clone, Debug)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    pub weights: Vec<f64>, // [in_features * out_features]
    pub biases: Vec<f64>,  // [out_features]
    pub grad_weights: Vec<f64>,
    pub grad_biases: Vec<f64>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Result<Self, &'static str> {
        
        if in_features == 0 || out_features == 0 {
            return Err("Linear layer dimensions must be non-zero");
        }
        let w_len = in_features
            .checked_mul(out_features)
            .ok_or("Linear weight size overflow")?;
        
        return Ok(Self {
            in_features,
            out_features,
            weights: vec![0.0; w_len],
            biases: vec![0.0; out_features],
            grad_weights: vec![0.0; w_len],
            grad_biases: vec![0.0; out_features],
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
}