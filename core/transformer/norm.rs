#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub dim: usize,
    pub eps: f64,
    pub scale: Vec<f64>,
    pub grad_scale: Vec<f64>,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f64) -> Result<Self, &'static str> {
        if dim == 0 {
            return Err("RmsNorm dim must be non-zero");
        }

        return Ok(Self {
            dim,
            eps,
            scale: vec![1.0; dim],
            grad_scale: vec![0.0; dim],
        })
    }

    pub fn zero_grad(&mut self) {
        self.grad_scale.fill(0.0);
    }

    pub fn forward(&self, x: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != tokens * self.dim {
            return Err("RmsNorm::forward input shape mismatch");
        }

        let mut out = vec![0.0; x.len()];
        let inv_dim = 1.0 / (self.dim as f64);

        for t in 0..tokens {
            let base = t * self.dim;
            let row = &x[base..base + self.dim];
            let mut mean_sq = 0.0;
            for &v in row {
                mean_sq += v * v;
            }
            let inv_rms = 1.0 / (mean_sq * inv_dim + self.eps).sqrt();
            for d in 0..self.dim {
                out[base + d] = row[d] * inv_rms * self.scale[d];
            }
        }

        return Ok(out)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != tokens * self.dim || grad_out.len() != x.len() {
            return Err("RmsNorm::backward input shape mismatch");
        }

        let mut grad_x = vec![0.0; x.len()];
        let inv_dim = 1.0 / self.dim as f64;

        for t in 0..tokens {
            let base = t * self.dim;
            let mut mean_sq = 0.0;

            for d in 0..self.dim {
                mean_sq += x[base + d] * x[base + d];
            }

            let inv_rms = 1.0 / (mean_sq * inv_dim + self.eps).sqrt();
            let mut correction = 0.0;

            for d in 0..self.dim {
                let scaled_grad = grad_out[base + d] * self.scale[d];
                correction += scaled_grad * x[base + d];
                self.grad_scale[d] += grad_out[base + d] * x[base + d] * inv_rms;
            }
            
            for d in 0..self.dim {
                let scaled_grad = grad_out[base + d] * self.scale[d];
                grad_x[base + d] = scaled_grad * inv_rms
                    - x[base + d] * correction * inv_rms.powi(3) * inv_dim;
            }
        }

        return Ok(grad_x)
    }
}