#![allow(dead_code)]

pub mod norm;
pub mod attention;
pub mod ffn;
pub mod block;
pub mod model;

pub use attention::{AttentionCache, LayerKvCache, MultiHeadAttention};
pub use block::{TransformerBlock, TransformerBlockCache};
pub use ffn::{FeedForward, FeedForwardCache};
pub use model::{Transformer, TransformerCache, TransformerKvCache};
pub use norm::RmsNorm;

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub causal: bool,
    pub eps: f64,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), &'static str> {

        if self.d_model == 0 || self.n_heads == 0 || self.n_layers == 0 || self.d_ff == 0 {
            return Err("Transformer Configuration dimensions cant be 0");
        }

        if self.d_model % self.n_heads != 0 {
            return Err("Transformer Configuration d_model must be divisible by n_heads");
        }

        return Ok(());
    }

    pub fn head_dim(&self) -> Result<usize, &'static str> {
        self.validate()?;
        return Ok(self.d_model / self.n_heads);
    }
}

pub(crate) fn build_causal_mask(seq_len: usize) -> Vec<f64> {
    let mut mask = vec![0.0; seq_len * seq_len];

    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            mask[i * seq_len + j] = f64::NEG_INFINITY;
        }
    }

    return mask;
}
