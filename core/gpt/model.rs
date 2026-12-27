use rand::Rng;

use crate::core::gpt::vocab::Vocab;
use crate::core::layers::linear::Linear;
use crate::core::transformer::{Transformer, TransformerConfig, TransformerKvCache};

#[derive(Clone, Debug)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub context: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub eps: f64,
}

pub struct GptModel {
    pub token_embedding: Vec<f64>,
    pub grad_token_embedding: Vec<f64>,
    pub pos_embedding: Vec<f64>,
    pub grad_pos_embedding: Vec<f64>,
    pub transformer: Transformer,
    pub lm_head: Linear,
    pub vocab_size: usize,
    pub d_model: usize,
    pub context: usize,
}

impl GptModel {
    pub fn new(cfg: &GptConfig) -> Result<Self, &'static str> {
        if cfg.vocab_size == 0 || cfg.context == 0 {
            return Err("GptConfig vocab_size and context must be non-zero");
        }

        let t_cfg = TransformerConfig {
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            n_layers: cfg.n_layers,
            d_ff: cfg.d_ff,
            causal: true,
            eps: cfg.eps,
        };
        let transformer = Transformer::new(&t_cfg)?;

        let mut rng = rand::rng();
        let emb_scale = 0.02;
        let token_embedding = (0..cfg.vocab_size * cfg.d_model)
            .map(|_| rng.random_range(-emb_scale..emb_scale))
            .collect();
        let pos_embedding = (0..cfg.context * cfg.d_model)
            .map(|_| rng.random_range(-emb_scale..emb_scale))
            .collect();

        let mut lm_head = Linear::new(cfg.d_model, cfg.vocab_size)?;
        let head_scale = (2.0 / (cfg.d_model + cfg.vocab_size) as f64).sqrt();
        
        for weight in &mut lm_head.weights {
            *weight = rng.random_range(-head_scale..head_scale);
        }

        return Ok(Self {
            grad_token_embedding: vec![0.0; cfg.vocab_size * cfg.d_model],
            token_embedding,
            grad_pos_embedding: vec![0.0; cfg.context * cfg.d_model],
            pos_embedding,
            transformer,
            lm_head,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            context: cfg.context,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.transformer.num_layers()
    }

    pub fn parameter_count(&self) -> usize {
        self.token_embedding.len()
            + self.pos_embedding.len()
            + self.transformer.parameter_count()
            + self.lm_head.weights.len()
            + self.lm_head.biases.len()
    }

    pub fn zero_grad(&mut self) {
        self.grad_token_embedding.fill(0.0);
        self.grad_pos_embedding.fill(0.0);
        self.transformer.zero_grad();
        self.lm_head.zero_grad();
    }

    pub fn scale_and_clip_grads(&mut self, inv_scale: f64, max_norm: f64) {
        let mut norm_sq = 0.0;
        let mut accum_slice = |g: &mut [f64]| {
            for v in g.iter_mut() {
                *v *= inv_scale;
                norm_sq += *v * *v;
            }
        };

        accum_slice(&mut self.grad_token_embedding);
        accum_slice(&mut self.grad_pos_embedding);
        accum_slice(&mut self.lm_head.grad_weights);
        accum_slice(&mut self.lm_head.grad_biases);
        accum_slice(&mut self.transformer.final_norm.grad_scale);

        for block in &mut self.transformer.blocks {
            accum_slice(&mut block.norm1.grad_scale);
            accum_slice(&mut block.norm2.grad_scale);
            for layer in [
                &mut block.attn.q_proj,
                &mut block.attn.k_proj,
                &mut block.attn.v_proj,
                &mut block.attn.out_proj,
                &mut block.ffn.fc1,
                &mut block.ffn.fc2,
            ] {
                accum_slice(&mut layer.grad_weights);
                accum_slice(&mut layer.grad_biases);
            }
        }

        let norm = norm_sq.sqrt();

        if norm > max_norm && norm > 0.0 {
            let clip = max_norm / norm;
            let scale_slice = |g: &mut [f64]| {
                for v in g.iter_mut() {
                    *v *= clip;
                }
            };

            scale_slice(&mut self.grad_token_embedding);
            scale_slice(&mut self.grad_pos_embedding);
            scale_slice(&mut self.lm_head.grad_weights);
            scale_slice(&mut self.lm_head.grad_biases);
            scale_slice(&mut self.transformer.final_norm.grad_scale);
            
            for block in &mut self.transformer.blocks {
                scale_slice(&mut block.norm1.grad_scale);
                scale_slice(&mut block.norm2.grad_scale);
                for layer in [
                    &mut block.attn.q_proj,
                    &mut block.attn.k_proj,
                    &mut block.attn.v_proj,
                    &mut block.attn.out_proj,
                    &mut block.ffn.fc1,
                    &mut block.ffn.fc2,
                ] {
                    scale_slice(&mut layer.grad_weights);
                    scale_slice(&mut layer.grad_biases);
                }
            }
        }
    }

    pub fn embed_context(&self, context: &[usize]) -> Vec<f64> {
        let start = context.len().saturating_sub(self.context);
        let tokens = &context[start..];
        let mut x = vec![0.0; tokens.len() * self.d_model];

        for (pos, &token_id) in tokens.iter().enumerate() {
            let tok_off = token_id * self.d_model;
            let pos_off = pos * self.d_model;
            for d in 0..self.d_model {
                x[pos_off + d] = self.token_embedding[tok_off + d] + self.pos_embedding[pos_off + d];
            }
        }

        return x
    }

    pub fn next_logits(&self, context: &[usize]) -> Result<Vec<f64>, &'static str> {
        let x = self.embed_context(context);
        let token_count = x.len() / self.d_model;
        let h = self.transformer.forward(&x, token_count)?;
        let last = &h[(token_count - 1) * self.d_model..token_count * self.d_model];
        
        return self.lm_head.forward(last, 1)
    }

    pub fn new_kv_cache(&self) -> TransformerKvCache {
        return TransformerKvCache::new(self.num_layers())
    }

    /// Incremental single-token forward pass at `pos` using `kv_cache`.
    pub fn next_logits_cached(&self, token_id: usize, pos: usize, kv_cache: &mut TransformerKvCache) -> Result<Vec<f64>, &'static str> {
        if token_id >= self.vocab_size {
            return Err("token_id out of vocabulary bounds");
        }

        if pos >= self.context {
            return Err("pos exceeds model context window");
        }

        if pos != kv_cache.seq_len() {
            return Err("pos must match kv_cache sequence length");
        }

        let tok_off = token_id * self.d_model;
        let pos_off = pos * self.d_model;
        let mut x_token = vec![0.0; self.d_model];
        
        for d in 0..self.d_model {
            x_token[d] = self.token_embedding[tok_off + d] + self.pos_embedding[pos_off + d];
        }

        let h = self.transformer.forward_step(&x_token, kv_cache)?;
        return self.lm_head.forward(&h, 1)
    }

    pub fn accumulate_sequence_grad(&mut self, inputs: &[usize], targets: &[usize]) -> Result<f64, &'static str> {
        let seq_len = inputs.len();

        if seq_len == 0 || seq_len != targets.len() || seq_len > self.context {
            return Err("invalid sequence length for accumulate_sequence_grad");
        }

        let x = self.embed_context(inputs);
        let (h, cache) = self.transformer.forward_cached(&x, seq_len)?;
        let logits = self.lm_head.forward(&h, seq_len)?;

        let mut grad_logits = vec![0.0; seq_len * self.vocab_size];
        let inv_seq = 1.0 / seq_len as f64;
        let mut total_loss = 0.0;

        for t in 0..seq_len {
            let base = t * self.vocab_size;
            let row = &logits[base..base + self.vocab_size];
            let max_logit = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0;
            for v in 0..self.vocab_size {
                let e = (row[v] - max_logit).exp();
                grad_logits[base + v] = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            for v in 0..self.vocab_size {
                grad_logits[base + v] *= inv_sum;
            }
            let target = targets[t];
            total_loss += -grad_logits[base + target].max(1e-12).ln();
            grad_logits[base + target] -= 1.0;
            for v in 0..self.vocab_size {
                grad_logits[base + v] *= inv_seq;
            }
        }

        let grad_h = self.lm_head.backward(&h, &grad_logits, seq_len)?;
        let grad_x = self.transformer.backward_cached(&cache, &grad_h, seq_len)?;

        for (pos, &token_id) in inputs.iter().enumerate() {
            let tok_off = token_id * self.d_model;
            let pos_off = pos * self.d_model;
            for d in 0..self.d_model {
                let g = grad_x[pos_off + d];
                self.grad_token_embedding[tok_off + d] += g;
                self.grad_pos_embedding[pos_off + d] += g;
            }
        }

        return Ok(total_loss * inv_seq)
    }

    pub fn sequence_loss(&self, inputs: &[usize], targets: &[usize]) -> Result<f64, &'static str> {
        let seq_len = inputs.len();

        if seq_len == 0 || seq_len != targets.len() || seq_len > self.context {
            return Err("invalid sequence length for sequence_loss");
        }

        let x = self.embed_context(inputs);
        let h = self.transformer.forward(&x, seq_len)?;
        let logits = self.lm_head.forward(&h, seq_len)?;
        let mut total_loss = 0.0;

        for t in 0..seq_len {
            let base = t * self.vocab_size;
            let row = &logits[base..base + self.vocab_size];
            let max_logit = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = row.iter().map(|v| (v - max_logit).exp()).sum();
            let log_prob = (row[targets[t]] - max_logit) - sum_exp.max(1e-12).ln();
            total_loss += -log_prob;
        }

        return Ok(total_loss / seq_len as f64)
    }

    pub fn generate(&self, vocab: &Vocab, seed: &str,  steps: usize, temperature: f64,) -> Result<String, &'static str> {
        return self.generate_top_p(vocab, seed, steps, temperature, 0.9, false)
    }

    pub fn generate_top_p(&self, vocab: &Vocab, seed: &str, max_steps: usize, temperature: f64, top_p: f64, stop_at_sentence: bool) -> Result<String, &'static str> {
        self.generate_with_sampling(vocab, seed, max_steps, temperature, None, top_p, stop_at_sentence)
    }

    pub fn generate_with_sampling(&self, vocab: &Vocab, seed: &str, max_steps: usize, temperature: f64, top_k: Option<usize>, top_p: f64, stop_at_sentence: bool) -> Result<String, &'static str> {
        let mut ids = vocab.encode(seed);

        if ids.is_empty() {
            ids.push(vocab.fallback_id);
        }

        let seed_len = ids.len();
        let mut kv_cache = self.new_kv_cache();
        let mut cached_logits: Option<Vec<f64>> = None;

        // Prefill KV-cache when the seed fits within the context window.
        if seed_len <= self.context {
            for (pos, &tok) in ids.iter().enumerate() {
                cached_logits = Some(self.next_logits_cached(tok, pos, &mut kv_cache)?);
            }
        }

        for _ in 0..max_steps {
            let mut logits = if let Some(l) = cached_logits.take() {
                l
            } else {
                self.next_logits(&ids)?
            };

            // Break 5-token phrase loops without penalizing normal spaces/vowels.
            let gen_len = ids.len() - seed_len;
            if gen_len >= 8 {
                let tail = &ids[ids.len() - 5..];
                let history = &ids[seed_len..ids.len() - 1];
                for pos in (0..history.len().saturating_sub(5)).rev() {
                    if &history[pos..pos + 5] == tail {
                        let repeat_id = history[pos + 5];
                        if let Some(l) = logits.get_mut(repeat_id) {
                            *l -= 4.0;
                        }
                        break;
                    }
                }
            }

            let next_id = sample_top_k_top_p(&logits, temperature, top_k, top_p);
            ids.push(next_id);

            if stop_at_sentence && ids.len() > seed_len + 2 {
                if let Some(&ch) = vocab.chars.get(next_id) {
                    if matches!(ch, '.' | '?' | '!' | '\n') {
                        break;
                    }
                }
            }

            let next_pos = kv_cache.seq_len();
            
            if next_pos > 0 && next_pos < self.context {
                cached_logits = Some(self.next_logits_cached(next_id, next_pos, &mut kv_cache)?);
            }
        }

        return Ok(vocab.decode(&ids))
    }
}

pub fn sample_top_k_top_p(logits: &[f64], temperature: f64, top_k: Option<usize>, top_p: f64) -> usize {
    let temperature = temperature.max(1e-6);
    let top_p = top_p.clamp(0.05, 1.0);
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_logit) / temperature).exp()))
        .collect();
    let total: f64 = probs.iter().map(|(_, p)| *p).sum();
    
    if total <= 0.0 {
        return 0;
    }
    
    for (_, p) in &mut probs {
        *p /= total;
    }
    
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    if let Some(k) = top_k {
        if k > 0 && k < probs.len() {
            probs.truncate(k);
        }
    }

    let mut cumulative = 0.0;
    let mut cutoff = probs.len();
    
    for (idx, (_, p)) in probs.iter().enumerate() {
        cumulative += *p;
        if cumulative >= top_p {
            cutoff = idx + 1;
            break;
        }
    }
    
    let kept = &probs[..cutoff.max(1)];
    let kept_sum: f64 = kept.iter().map(|(_, p)| *p).sum();
    let mut draw = rand::rng().random_range(0.0..kept_sum);
    
    for &(token_id, p) in kept {
        if draw < p {
            return token_id;
        }
        draw -= p;
    }
    
    return kept[kept.len() - 1].0
}

pub fn sample_top_p(logits: &[f64], temperature: f64, top_p: f64) -> usize {
    return sample_top_k_top_p(logits, temperature, None, top_p)
}

pub fn sample(logits: &[f64], temperature: f64) -> usize {
    return sample_top_p(logits, temperature, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gpt::optimizer::GptOptimizer;

    #[test]
    fn kv_cache_matches_full_forward_logits() {
        let cfg = GptConfig {
            vocab_size: 12,
            context: 8,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            eps: 1e-5,
        };
        let model = GptModel::new(&cfg).unwrap();
        let tokens = [1usize, 4, 7, 2, 9, 3];
        let mut cache = model.new_kv_cache();

        for (pos, &tok) in tokens.iter().enumerate() {
            let cached_logits = model.next_logits_cached(tok, pos, &mut cache).unwrap();
            let full_logits = model.next_logits(&tokens[..=pos]).unwrap();
            assert_eq!(cached_logits.len(), full_logits.len());

            for (i, (c, f)) in cached_logits.iter().zip(&full_logits).enumerate() {
                assert!(
                    (c - f).abs() < 1e-10,
                    "pos={pos} logit[{i}] mismatch: cached={c}, full={f}"
                );
            }
        }
    }

    #[test]
    fn sample_top_k_restricts_candidates() {
        // Only token 2 (10.0) and token 4 (9.5) are in top-2.
        let logits = [0.1, 0.2, 10.0, 0.3, 9.5, 0.0];
        for _ in 0..32 {
            let picked = sample_top_k_top_p(&logits, 1.0, Some(2), 1.0);
            assert!(
                picked == 2 || picked == 4,
                "expected top-2 token (2 or 4), got {picked}"
            );
        }
    }

    #[test]
    fn overfit_one_batch_drops_loss_toward_zero() {
        let cfg = GptConfig {
            vocab_size: 12,
            context: 8,
            d_model: 24,
            n_heads: 2,
            n_layers: 2,
            d_ff: 48,
            eps: 1e-5,
        };
        let mut model = GptModel::new(&cfg).unwrap();
        let mut opt = GptOptimizer::new(&model, 1e-2, 0.0);

        let inputs = [0usize, 1, 2, 3, 4, 5, 6, 7];
        let targets = [1usize, 2, 3, 4, 5, 6, 7, 8];

        let initial_loss = model.sequence_loss(&inputs, &targets).unwrap();
        let mut final_loss = initial_loss;

        for _ in 0..120 {
            model.zero_grad();
            final_loss = model.accumulate_sequence_grad(&inputs, &targets).unwrap();
            model.scale_and_clip_grads(1.0, 1.0);
            opt.step(&mut model).unwrap();
        }

        assert!(
            initial_loss > 1.5,
            "unexpectedly low initial_loss={initial_loss}"
        );
        assert!(
            final_loss < 0.05,
            "expected overfit loss < 0.05, got final_loss={final_loss}"
        );
    }
}
