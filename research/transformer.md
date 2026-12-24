# Transformer Implementation Guide (`src/core/transformer/`)

A modular, non-asserting (`Result`-based) Transformer guide built on top of your existing `Optimizer` trait and `Linear` layer.

## Directory Layout

```text
src/core/
├── layers/
│   ├── mod.rs
│   └── linear.rs
├── optimizers/
│   └── ...
└── transformer/
    ├── mod.rs
    ├── norm.rs
    ├── attention.rs
    ├── ffn.rs
    └── block.rs
```

## Architecture Variants

| Variant | Attention Mask | Best For | Key Differences |
| :--- | :--- | :--- | :--- |
| **Encoder-Only** | Bidirectional | Embeddings, classification, tagging | Full context; no causal mask |
| **Decoder-Only** | Causal (lower-triangular) | Autoregressive text/code generation | Adds KV-cache for inference |
| **Encoder-Decoder** | Bidirectional src + causal tgt | Translation, summarization | Adds cross-attention to encoder states |
| **Vision / Patch** | Bidirectional over patches | Image classification, detection | Replaces token embeddings with patch projections |

## Core Math

1. **Scaled Dot-Product Attention**
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$
2. **Multi-Head Projections:** Split `d_model` into `n_heads` of `head_dim = d_model / n_heads`, compute attention per head, concatenate, and project with `out_proj`.
3. **Pre-LN Residual Block:** Normalize before attention and before the feed-forward network so gradient flow stays stable.

## Module Code

### `src/core/transformer/mod.rs`

```rust
pub mod attention;
pub mod block;
pub mod ffn;
pub mod norm;

pub use attention::MultiHeadAttention;
pub use block::TransformerBlock;
pub use ffn::FeedForward;
pub use norm::RmsNorm;

#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub causal: bool,
    pub eps: f64,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.d_model == 0 || self.n_heads == 0 || self.d_ff == 0 {
            return Err("TransformerConfig dimensions must be non-zero");
        }
        if self.d_model % self.n_heads != 0 {
            return Err("TransformerConfig d_model must be divisible by n_heads");
        }
        Ok(())
    }

    pub fn head_dim(&self) -> Result<usize, &'static str> {
        self.validate()?;
        Ok(self.d_model / self.n_heads)
    }
}

pub(crate) fn build_causal_mask(seq_len: usize) -> Vec<f64> {
    let mut mask = vec![0.0; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            mask[i * seq_len + j] = f64::NEG_INFINITY;
        }
    }
    mask
}
```

### `src/core/transformer/norm.rs`

```rust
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
        Ok(Self {
            dim,
            eps,
            scale: vec![1.0; dim],
            grad_scale: vec![0.0; dim],
        })
    }

    pub fn zero_grad(&mut self) {
        self.grad_scale.fill(0.0);
    }

    /// Row-major `x` of shape `[tokens, dim]`.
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
        Ok(out)
    }
}
```

### `src/core/transformer/attention.rs`

```rust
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
    pub fn new(cfg: &TransformerConfig, lr: f64) -> Result<Self, &'static str> {
        let head_dim = cfg.head_dim()?;
        Ok(Self {
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            head_dim,
            causal: cfg.causal,
            q_proj: Linear::new(cfg.d_model, cfg.d_model, lr)?,
            k_proj: Linear::new(cfg.d_model, cfg.d_model, lr)?,
            v_proj: Linear::new(cfg.d_model, cfg.d_model, lr)?,
            out_proj: Linear::new(cfg.d_model, cfg.d_model, lr)?,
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

        self.out_proj.forward(&concat, seq_len)
    }
}
```

### `src/core/transformer/ffn.rs`

```rust
use crate::core::layers::linear::Linear;
use crate::core::transformer::TransformerConfig;

#[derive(Clone, Debug)]
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl FeedForward {
    pub fn new(cfg: &TransformerConfig, lr: f64) -> Result<Self, &'static str> {
        cfg.validate()?;
        Ok(Self {
            fc1: Linear::new(cfg.d_model, cfg.d_ff, lr)?,
            fc2: Linear::new(cfg.d_ff, cfg.d_model, lr)?,
        })
    }

    pub fn forward(&self, x: &[f64], tokens: usize) -> Result<Vec<f64>, &'static str> {
        let mut h = self.fc1.forward(x, tokens)?;
        for v in &mut h {
            let c = 0.797_884_560_8 * (*v + 0.044_715 * v.powi(3));
            *v = 0.5 * *v * (1.0 + c.tanh());
        }
        self.fc2.forward(&h, tokens)
    }
}
```

### `src/core/transformer/block.rs`

```rust
use crate::core::transformer::{FeedForward, MultiHeadAttention, RmsNorm, TransformerConfig};

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub attn: MultiHeadAttention,
    pub norm2: RmsNorm,
    pub ffn: FeedForward,
}

impl TransformerBlock {
    pub fn new(cfg: &TransformerConfig, lr: f64) -> Result<Self, &'static str> {
        cfg.validate()?;
        Ok(Self {
            norm1: RmsNorm::new(cfg.d_model, cfg.eps)?,
            attn: MultiHeadAttention::new(cfg, lr)?,
            norm2: RmsNorm::new(cfg.d_model, cfg.eps)?,
            ffn: FeedForward::new(cfg, lr)?,
        })
    }

    /// `x` is row-major `[seq_len, d_model]`.
    pub fn forward(&self, x: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        let n1 = self.norm1.forward(x, seq_len)?;
        let a = self.attn.forward(&n1, seq_len)?;
        let mut h1 = vec![0.0; x.len()];
        for i in 0..x.len() {
            h1[i] = x[i] + a[i];
        }

        let n2 = self.norm2.forward(&h1, seq_len)?;
        let f = self.ffn.forward(&n2, seq_len)?;
        let mut out = vec![0.0; h1.len()];
        for i in 0..h1.len() {
            out[i] = h1[i] + f[i];
        }
        Ok(out)
    }
}
```

## Bring-Up Checklist

- [ ] Add token + positional embeddings (or RoPE) before the first `TransformerBlock`.
- [ ] Initialize `Linear` weights with scaled random values (zero weights stall gradients).
- [ ] Implement backward passes for `RmsNorm`, softmax/attention, and residual additions.
- [ ] Average gradients across batch/sequence tokens before calling optimizer updates.
- [ ] Port `f32` matmul, softmax, and elementwise optimizer steps to `wgpu` once CPU shape/finite-difference tests pass.