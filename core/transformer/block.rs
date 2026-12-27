use rand::Rng;

use crate::core::layers::linear::Linear;
use crate::core::transformer::attention::{AttentionCache, LayerKvCache};
use crate::core::transformer::ffn::FeedForwardCache;
use crate::core::transformer::{FeedForward, MultiHeadAttention, RmsNorm, TransformerConfig};

#[derive(Clone, Debug)]
pub struct TransformerBlockCache {
    pub x: Vec<f64>,
    pub attn_cache: AttentionCache,
    pub h1: Vec<f64>,
    pub ffn_cache: FeedForwardCache,
}

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub attn: MultiHeadAttention,
    pub norm2: RmsNorm,
    pub ffn: FeedForward,
}

fn init_linear_xavier(layer: &mut Linear, rng: &mut impl Rng, residual_scale: f64) {
    let scale = (2.0 / (layer.in_features + layer.out_features) as f64).sqrt() * residual_scale;
    for weight in &mut layer.weights {
        *weight = rng.random_range(-scale..scale);
    }
}

impl TransformerBlock {
    pub fn new(cfg: &TransformerConfig) -> Result<Self, &'static str> {
        cfg.validate()?;
        
        return Ok(Self {
            norm1: RmsNorm::new(cfg.d_model, cfg.eps)?,
            attn: MultiHeadAttention::new(cfg)?,
            norm2: RmsNorm::new(cfg.d_model, cfg.eps)?,
            ffn: FeedForward::new(cfg)?,
        })
    }

    /// Initializes projection weights with Xavier scaling and GPT-style residual output scaling.
    pub fn init_weights(&mut self, rng: &mut impl Rng, n_layers: usize) {
        let residual_scale = 1.0 / (2.0 * n_layers.max(1) as f64).sqrt();
        init_linear_xavier(&mut self.attn.q_proj, rng, 1.0);
        init_linear_xavier(&mut self.attn.k_proj, rng, 1.0);
        init_linear_xavier(&mut self.attn.v_proj, rng, 1.0);
        init_linear_xavier(&mut self.attn.out_proj, rng, residual_scale);
        init_linear_xavier(&mut self.ffn.fc1, rng, 1.0);
        init_linear_xavier(&mut self.ffn.fc2, rng, residual_scale);
    }

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.attn.zero_grad();
        self.norm2.zero_grad();
        self.ffn.zero_grad();
    }

    pub fn forward(&self, x: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        let (out, _) = self.forward_cached(x, seq_len)?;
        return Ok(out)
    }

    pub fn forward_cached(&self, x: &[f64], seq_len: usize) -> Result<(Vec<f64>, TransformerBlockCache), &'static str> {
        let n1 = self.norm1.forward(x, seq_len)?;
        let (a, attn_cache) = self.attn.forward_cached(&n1, seq_len)?;
        let mut h1 = vec![0.0; x.len()];
        for i in 0..x.len() {
            h1[i] = x[i] + a[i];
        }

        let n2 = self.norm2.forward(&h1, seq_len)?;
        let (f, ffn_cache) = self.ffn.forward_cached(&n2, seq_len)?;
        let mut out = vec![0.0; h1.len()];
        for i in 0..h1.len() {
            out[i] = h1[i] + f[i];
        }

        let cache = TransformerBlockCache {
            x: x.to_vec(),
            attn_cache,
            h1,
            ffn_cache,
        };
        return Ok((out, cache))
    }

    pub fn forward_step(&self, x_token: &[f64], kv_cache: &mut LayerKvCache) -> Result<Vec<f64>, &'static str> {
        let n1 = self.norm1.forward(x_token, 1)?;
        let a = self.attn.forward_step(&n1, kv_cache)?;
        let mut h1 = vec![0.0; x_token.len()];
        for i in 0..x_token.len() {
            h1[i] = x_token[i] + a[i];
        }

        let n2 = self.norm2.forward(&h1, 1)?;
        let f = self.ffn.forward(&n2, 1)?;
        let mut out = vec![0.0; h1.len()];
        for i in 0..h1.len() {
            out[i] = h1[i] + f[i];
        }

        Ok(out)
    }

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != grad_out.len() {
            return Err("TransformerBlock::backward input shape mismatch");
        }
        let (_, cache) = self.forward_cached(x, seq_len)?;
        return self.backward_cached(&cache, grad_out, seq_len)
    }

    pub fn backward_cached(&mut self, cache: &TransformerBlockCache, grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if cache.x.len() != grad_out.len() {
            return Err("TransformerBlock::backward input shape mismatch");
        }

        let grad_ffn = self.ffn.backward_cached(&cache.ffn_cache, grad_out, seq_len)?;
        let grad_h1_from_ffn = self.norm2.backward(&cache.h1, &grad_ffn, seq_len)?;
        let grad_h1: Vec<f64> = grad_out
            .iter()
            .zip(grad_h1_from_ffn)
            .map(|(a, b)| a + b)
            .collect();

        let grad_n1 = self.attn.backward_cached(&cache.attn_cache, &grad_h1, seq_len)?;
        let grad_x_from_attention = self.norm1.backward(&cache.x, &grad_n1, seq_len)?;

        return Ok(grad_h1
            .iter()
            .zip(grad_x_from_attention)
            .map(|(a, b)| a + b)
            .collect())
    }
}