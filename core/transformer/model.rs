use crate::core::transformer::attention::LayerKvCache;
use crate::core::transformer::block::TransformerBlockCache;
use crate::core::transformer::{RmsNorm, TransformerBlock, TransformerConfig};

#[derive(Clone, Debug)]
pub struct TransformerKvCache {
    pub layers: Vec<LayerKvCache>,
}

impl TransformerKvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::new(); n_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len())
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }
}

#[derive(Clone, Debug)]
pub struct TransformerCache {
    pub block_caches: Vec<TransformerBlockCache>,
    pub pre_final_norm: Vec<f64>,
}

/// Multi-layer Pre-Norm Transformer stack built from `cfg.n_layers` `TransformerBlock`s
/// followed by a final `RmsNorm`.
#[derive(Clone, Debug)]
pub struct Transformer {
    pub cfg: TransformerConfig,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
}

impl Transformer {
    pub fn new(cfg: &TransformerConfig) -> Result<Self, &'static str> {
        cfg.validate()?;

        let mut rng = rand::rng();
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let mut block = TransformerBlock::new(cfg)?;
            block.init_weights(&mut rng, cfg.n_layers);
            blocks.push(block);
        }

        return Ok(Self {
            cfg: cfg.clone(),
            blocks,
            final_norm: RmsNorm::new(cfg.d_model, cfg.eps)?,
        })
    }

    pub fn num_layers(&self) -> usize {
        return self.blocks.len()
    }

    pub fn parameter_count(&self) -> usize {
        let mut total = self.final_norm.scale.len();

        for block in &self.blocks {
            total += block.norm1.scale.len() + block.norm2.scale.len();
            for layer in [
                &block.attn.q_proj,
                &block.attn.k_proj,
                &block.attn.v_proj,
                &block.attn.out_proj,
                &block.ffn.fc1,
                &block.ffn.fc2,
            ] {
                total += layer.weights.len() + layer.biases.len();
            }
        }

        return total
    }

    pub fn zero_grad(&mut self) {
        for block in &mut self.blocks {
            block.zero_grad();
        }

        return self.final_norm.zero_grad();
    }

    pub fn forward(&self, x: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        let (out, _) = self.forward_cached(x, seq_len)?;
        return Ok(out)
    }

    pub fn forward_cached(&self, x: &[f64], seq_len: usize) -> Result<(Vec<f64>, TransformerCache), &'static str> {
        if x.len() != seq_len * self.cfg.d_model {
            return Err("Transformer::forward input shape mismatch");
        }

        let mut h = x.to_vec();
        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let (next, cache) = block.forward_cached(&h, seq_len)?;
            block_caches.push(cache);
            h = next;
        }

        let out = self.final_norm.forward(&h, seq_len)?;
        let cache = TransformerCache {
            block_caches,
            pre_final_norm: h,
        };
        
        return Ok((out, cache))
    }

    pub fn forward_step(&self, x_token: &[f64], kv_cache: &mut TransformerKvCache) -> Result<Vec<f64>, &'static str> {
        if x_token.len() != self.cfg.d_model {
            return Err("Transformer::forward_step input shape mismatch");
        }
        
        if kv_cache.layers.len() != self.blocks.len() {
            return Err("Transformer::forward_step kv_cache layer count mismatch");
        }

        let mut h = x_token.to_vec();
        
        for (block, layer_cache) in self.blocks.iter().zip(kv_cache.layers.iter_mut()) {
            h = block.forward_step(&h, layer_cache)?;
        }

        return self.final_norm.forward(&h, 1)
    }

    pub fn backward_cached(&mut self, cache: &TransformerCache, grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if cache.block_caches.len() != self.blocks.len() {
            return Err("Transformer::backward cache layer count mismatch");
        }

        let mut grad = self.final_norm.backward(&cache.pre_final_norm, grad_out, seq_len)?;
        
        for (block, block_cache) in self.blocks.iter_mut().zip(cache.block_caches.iter()).rev() {
            grad = block.backward_cached(block_cache, &grad, seq_len)?;
        }

        return Ok(grad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformer_stack_respects_n_layers_and_matches_numerical_grad() {
        let cfg = TransformerConfig {
            d_model: 4,
            n_heads: 2,
            n_layers: 3,
            d_ff: 8,
            causal: true,
            eps: 1e-5,
        };
        let mut model = Transformer::new(&cfg).unwrap();
        assert_eq!(model.num_layers(), 3);
        assert!(model.parameter_count() > 0);

        let seq_len = 3;
        let x: Vec<f64> = (0..seq_len * cfg.d_model)
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let target_grad: Vec<f64> = (0..seq_len * cfg.d_model)
            .map(|i| ((i as f64) * 0.53).cos())
            .collect();

        model.zero_grad();
        let (_, cache) = model.forward_cached(&x, seq_len).unwrap();
        let analytic_dx = model.backward_cached(&cache, &target_grad, seq_len).unwrap();

        let eps = 1e-6;
        let loss_fn = |m: &Transformer, inp: &[f64]| -> f64 {
            let y = m.forward(inp, seq_len).unwrap();
            y.iter().zip(&target_grad).map(|(a, b)| a * b).sum()
        };

        // Check input gradient
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (loss_fn(&model, &xp) - loss_fn(&model, &xm)) / (2.0 * eps);
            assert!(
                (num - analytic_dx[i]).abs() < 1e-5,
                "dx[{i}] mismatch: numeric={num}, analytic={}",
                analytic_dx[i]
            );
        }

        // Check a weight gradient in the first block (tests gradient flow through all 3 layers)
        let analytic_dw = model.blocks[0].attn.q_proj.grad_weights[0];
        let orig = model.blocks[0].attn.q_proj.weights[0];
        model.blocks[0].attn.q_proj.weights[0] = orig + eps;
        let lp = loss_fn(&model, &x);
        model.blocks[0].attn.q_proj.weights[0] = orig - eps;
        let lm = loss_fn(&model, &x);
        model.blocks[0].attn.q_proj.weights[0] = orig;
        let num_dw = (lp - lm) / (2.0 * eps);
        assert!(
            (num_dw - analytic_dw).abs() < 1e-5,
            "layer 0 q_proj dw[0] mismatch: numeric={num_dw}, analytic={analytic_dw}"
        );
    }
}
