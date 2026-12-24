use crate::core::layers::linear::Linear;
use crate::core::transformer::{build_causal_mask, TransformerConfig};

#[derive(Clone, Debug)]
pub struct MultiHeadAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
}

impl MultiHeadAttention {
    pub fn new(cfg: &TransformerConfig) -> Result<Self, &'static str> {
        let head_dim = cfg.head_dim()?;
        
        return Ok(Self {
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            head_dim,
            causal: cfg.causal,
            q_proj: Linear::new(cfg.d_model, cfg.d_model)?,
            k_proj: Linear::new(cfg.d_model, cfg.d_model)?,
            v_proj: Linear::new(cfg.d_model, cfg.d_model)?,
            out_proj: Linear::new(cfg.d_model, cfg.d_model)?,
        })
    }

    /// `x` is row-major `[seq_len, d_model]`.
    pub fn forward(&self, x: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != seq_len * self.d_model {
            return Err("MultiHeadAttention::forward input shape mismatch");
        }

        let q = self.q_proj.forward(x, seq_len)?;
        let k = self.k_proj.forward(x, seq_len)?;
        let v = self.v_proj.forward(x, seq_len)?;

        let mask = if self.causal {
            Some(build_causal_mask(seq_len))
        } else {
            None
        };

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut concat = vec![0.0; seq_len * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            let mut scores = vec![0.0; seq_len * seq_len];

            for i in 0..seq_len {
                let mut max_s = f64::NEG_INFINITY;
                
                for j in 0..seq_len {
                    let mut dot = 0.0;
                    for d in 0..self.head_dim {
                        let qi = q[i * self.d_model + h_off + d];
                        let kj = k[j * self.d_model + h_off + d];
                        dot += qi * kj;
                    }
                    let mut s = dot * scale;
                    if let Some(ref m) = mask {
                        s += m[i * seq_len + j];
                    }
                    scores[i * seq_len + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0;

                for j in 0..seq_len {
                    let e = (scores[i * seq_len + j] - max_s).exp();
                    scores[i * seq_len + j] = e;
                    sum_exp += e;
                }

                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                for j in 0..seq_len {
                    scores[i * seq_len + j] *= inv_sum;
                }

                for j in 0..seq_len {
                    let w = scores[i * seq_len + j];
                    for d in 0..self.head_dim {
                        concat[i * self.d_model + h_off + d] +=
                            w * v[j * self.d_model + h_off + d];
                    }
                }
            }
        }

        return self.out_proj.forward(&concat, seq_len)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        
        if x.len() != seq_len * self.d_model || grad_out.len() != x.len() {
            return Err("MultiHeadAttention::backward input shape mismatch");
        }

        let q = self.q_proj.forward(x, seq_len)?;
        let k = self.k_proj.forward(x, seq_len)?;
        let v = self.v_proj.forward(x, seq_len)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        let mut concat = vec![0.0; x.len()];
        let mut all_weights = vec![0.0; self.n_heads * seq_len * seq_len];

        for h in 0..self.n_heads {
            let head_offset = h * self.head_dim;

            for i in 0..seq_len {
                let mut max_score = f64::NEG_INFINITY;

                for j in 0..seq_len {
                    let index = h * seq_len * seq_len + i * seq_len + j;

                    if self.causal && j > i {
                        all_weights[index] = f64::NEG_INFINITY;
                        continue;
                    }

                    let mut score = 0.0;

                    for d in 0..self.head_dim {
                        score += q[i * self.d_model + head_offset + d]
                            * k[j * self.d_model + head_offset + d];
                    }

                    score *= scale;
                    all_weights[index] = score;
                    max_score = max_score.max(score);
                }

                let mut sum = 0.0;

                for j in 0..seq_len {
                    let index = h * seq_len * seq_len + i * seq_len + j;

                    let weight = if all_weights[index].is_finite() {
                        (all_weights[index] - max_score).exp()
                    } else {
                        0.0
                    };

                    all_weights[index] = weight;
                    sum += weight;
                }

                for j in 0..seq_len {
                    let index = h * seq_len * seq_len + i * seq_len + j;
                    all_weights[index] /= sum;

                    let weight = all_weights[index];

                    for d in 0..self.head_dim {
                        concat[i * self.d_model + head_offset + d] +=
                            weight * v[j * self.d_model + head_offset + d];
                    }
                }
            }
        }

        let grad_concat = self.out_proj.backward(&concat, grad_out, seq_len)?;
        let mut grad_q = vec![0.0; x.len()];
        let mut grad_k = vec![0.0; x.len()];
        let mut grad_v = vec![0.0; x.len()];

        for h in 0..self.n_heads {
            let head_offset = h * self.head_dim;

            for i in 0..seq_len {
                let mut grad_weights = vec![0.0; seq_len];
                
                for j in 0..seq_len {
                    let weight = all_weights[h * seq_len * seq_len + i * seq_len + j];
                    for d in 0..self.head_dim {
                        let grad_context = grad_concat[i * self.d_model + head_offset + d];
                        grad_weights[j] += grad_context * v[j * self.d_model + head_offset + d];
                        grad_v[j * self.d_model + head_offset + d] +=
                            weight * grad_context;
                    }
                }

                let weighted_sum: f64 = (0..seq_len)
                    .map(|j| all_weights[h * seq_len * seq_len + i * seq_len + j] * grad_weights[j])
                    .sum();

                for j in 0..seq_len {
                    let weight = all_weights[h * seq_len * seq_len + i * seq_len + j];
                    let grad_score = weight * (grad_weights[j] - weighted_sum) * scale;

                    for d in 0..self.head_dim {
                        grad_q[i * self.d_model + head_offset + d] +=
                            grad_score * k[j * self.d_model + head_offset + d];
                        grad_k[j * self.d_model + head_offset + d] +=
                            grad_score * q[i * self.d_model + head_offset + d];
                    }
                }
            }
        }

        let dq = self.q_proj.backward(x, &grad_q, seq_len)?;
        let dk = self.k_proj.backward(x, &grad_k, seq_len)?;
        let dv = self.v_proj.backward(x, &grad_v, seq_len)?;

        return Ok(dq.iter().zip(dk).zip(dv).map(|((a, b), c)| a + b + c).collect())
    }
}