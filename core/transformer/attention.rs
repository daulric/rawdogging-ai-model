use crate::core::layers::linear::Linear;
use crate::core::transformer::{build_causal_mask, TransformerConfig};

#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    pub keys: Vec<f64>,   // [seq_len * d_model]
    pub values: Vec<f64>, // [seq_len * d_model]
    pub seq_len: usize,
}

impl LayerKvCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.seq_len = 0;
    }
}

#[derive(Clone, Debug)]
pub struct AttentionCache {
    pub x: Vec<f64>,
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub attn_weights: Vec<f64>, // [n_heads * seq_len * seq_len]
    pub concat: Vec<f64>,       // [seq_len * d_model]
}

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

    pub fn zero_grad(&mut self) {
        self.q_proj.zero_grad();
        self.k_proj.zero_grad();
        self.v_proj.zero_grad();
        self.out_proj.zero_grad();
    }

    /// `x` is row-major `[seq_len, d_model]`.
    pub fn forward(&self, x: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        let (out, _) = self.forward_cached(x, seq_len)?;
        return Ok(out)
    }

    /// Forward pass returning intermediate tensors for `backward_cached`.
    pub fn forward_cached(&self, x: &[f64], seq_len: usize) -> Result<(Vec<f64>, AttentionCache), &'static str> {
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
        let mut attn_weights = vec![0.0; self.n_heads * seq_len * seq_len];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            let head_base = h * seq_len * seq_len;

            for i in 0..seq_len {
                let row_base = head_base + i * seq_len;
                let mut max_s = f64::NEG_INFINITY;

                for j in 0..seq_len {
                    let mut dot = 0.0;
                    for d in 0..self.head_dim {
                        dot += q[i * self.d_model + h_off + d]
                            * k[j * self.d_model + h_off + d];
                    }
                    let mut s = dot * scale;
                    if let Some(ref m) = mask {
                        s += m[i * seq_len + j];
                    }
                    attn_weights[row_base + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0;
                for j in 0..seq_len {
                    let raw = attn_weights[row_base + j];
                    let e = if raw.is_finite() {
                        (raw - max_s).exp()
                    } else {
                        0.0
                    };
                    attn_weights[row_base + j] = e;
                    sum_exp += e;
                }

                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for j in 0..seq_len {
                    attn_weights[row_base + j] *= inv_sum;
                }

                for j in 0..seq_len {
                    let w = attn_weights[row_base + j];
                    for d in 0..self.head_dim {
                        concat[i * self.d_model + h_off + d] +=
                            w * v[j * self.d_model + h_off + d];
                    }
                }
            }
        }

        let out = self.out_proj.forward(&concat, seq_len)?;
        let cache = AttentionCache {
            x: x.to_vec(),
            q,
            k,
            v,
            attn_weights,
            concat,
        };

        return Ok((out, cache))
    }

    /// Incremental single-token forward pass using `kv_cache` for causal inference.
    /// `x_token` must have length `d_model`.
    pub fn forward_step(&self, x_token: &[f64], kv_cache: &mut LayerKvCache) -> Result<Vec<f64>, &'static str> {
        if x_token.len() != self.d_model {
            return Err("MultiHeadAttention::forward_step input shape mismatch");
        }
        
        if !self.causal {
            return Err("MultiHeadAttention::forward_step requires causal=true");
        }

        let q = self.q_proj.forward(x_token, 1)?;
        let k = self.k_proj.forward(x_token, 1)?;
        let v = self.v_proj.forward(x_token, 1)?;

        kv_cache.keys.extend_from_slice(&k);
        kv_cache.values.extend_from_slice(&v);
        kv_cache.seq_len += 1;

        let total_len = kv_cache.seq_len;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut concat = vec![0.0; self.d_model];
        let mut scores = vec![0.0; total_len];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            let mut max_s = f64::NEG_INFINITY;

            for j in 0..total_len {
                let mut dot = 0.0;
                for d in 0..self.head_dim {
                    dot += q[h_off + d] * kv_cache.keys[j * self.d_model + h_off + d];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0;
            
            for j in 0..total_len {
                let e = (scores[j] - max_s).exp();
                scores[j] = e;
                sum_exp += e;
            }

            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            
            for j in 0..total_len {
                let w = scores[j] * inv_sum;
                for d in 0..self.head_dim {
                    concat[h_off + d] += w * kv_cache.values[j * self.d_model + h_off + d];
                }
            }
        }

        return self.out_proj.forward(&concat, 1)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != seq_len * self.d_model || grad_out.len() != x.len() {
            return Err("MultiHeadAttention::backward input shape mismatch");
        }
        
        let (_, cache) = self.forward_cached(x, seq_len)?;
        return self.backward_cached(&cache, grad_out, seq_len)
    }

    pub fn backward_cached(&mut self, cache: &AttentionCache, grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if cache.x.len() != seq_len * self.d_model || grad_out.len() != cache.x.len() {
            return Err("MultiHeadAttention::backward input shape mismatch");
        }

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let grad_concat = self.out_proj.backward(&cache.concat, grad_out, seq_len)?;
        let mut grad_q = vec![0.0; cache.x.len()];
        let mut grad_k = vec![0.0; cache.x.len()];
        let mut grad_v = vec![0.0; cache.x.len()];
        let mut grad_weights = vec![0.0; seq_len];

        for h in 0..self.n_heads {
            let head_offset = h * self.head_dim;
            let head_base = h * seq_len * seq_len;

            for i in 0..seq_len {
                let row_base = head_base + i * seq_len;
                grad_weights.fill(0.0);

                for j in 0..seq_len {
                    let weight = cache.attn_weights[row_base + j];
                    for d in 0..self.head_dim {
                        let grad_context = grad_concat[i * self.d_model + head_offset + d];
                        grad_weights[j] += grad_context * cache.v[j * self.d_model + head_offset + d];
                        grad_v[j * self.d_model + head_offset + d] += weight * grad_context;
                    }
                }

                let mut weighted_sum = 0.0;
                for j in 0..seq_len {
                    weighted_sum += cache.attn_weights[row_base + j] * grad_weights[j];
                }

                for j in 0..seq_len {
                    let weight = cache.attn_weights[row_base + j];
                    let grad_score = weight * (grad_weights[j] - weighted_sum) * scale;

                    for d in 0..self.head_dim {
                        grad_q[i * self.d_model + head_offset + d] +=
                            grad_score * cache.k[j * self.d_model + head_offset + d];
                        grad_k[j * self.d_model + head_offset + d] +=
                            grad_score * cache.q[i * self.d_model + head_offset + d];
                    }
                }
            }
        }

        let dq = self.q_proj.backward(&cache.x, &grad_q, seq_len)?;
        let dk = self.k_proj.backward(&cache.x, &grad_k, seq_len)?;
        let dv = self.v_proj.backward(&cache.x, &grad_v, seq_len)?;

        return Ok(dq.iter().zip(dk).zip(dv).map(|((a, b), c)| a + b + c).collect())
    }
}