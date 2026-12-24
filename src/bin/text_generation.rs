use rand::Rng;
use rawdogging_ai_model::aggregation::get_data_set::get_data_set_txt;
use rawdogging_ai_model::core::layers::linear::Linear;
use rawdogging_ai_model::core::transformer::{RmsNorm, TransformerBlock, TransformerConfig};

const VOCAB: &str = "abcdefghijklmnopqrstuvwxyz .";
const CONTEXT: usize = 12;
const SPACE_ID: usize = 26;

struct TransformerTextModel {
    token_embedding: Vec<f64>,
    blocks: Vec<TransformerBlock>,
    final_norm: RmsNorm,
    lm_head: Linear,
    d_model: usize,
}

impl TransformerTextModel {
    fn new(d_model: usize, n_heads: usize, n_layers: usize, d_ff: usize) -> Result<Self, &'static str> {
        let cfg = TransformerConfig {
            d_model,
            n_heads,
            n_layers,
            d_ff,
            causal: true,
            eps: 1e-5,
        };

        let mut rng = rand::rng();
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let mut block = TransformerBlock::new(&cfg)?;
            // Linear::new starts with zero weights, so initialize every projection
            // before using each transformer block.
            for layer in [
                &mut block.attn.q_proj,
                &mut block.attn.k_proj,
                &mut block.attn.v_proj,
                &mut block.attn.out_proj,
                &mut block.ffn.fc1,
                &mut block.ffn.fc2,
            ] {
                let scale = (2.0 / (layer.in_features + layer.out_features) as f64).sqrt();
                for weight in &mut layer.weights {
                    *weight = rng.random_range(-scale..scale);
                }
            }
            blocks.push(block);
        }

        let embedding_scale = 1.0 / (d_model as f64).sqrt();
        let token_embedding = (0..VOCAB.len() * d_model)
            .map(|_| rng.random_range(-embedding_scale..embedding_scale))
            .collect();

        let mut lm_head = Linear::new(d_model, VOCAB.len())?;
        let head_scale = (2.0 / (d_model + VOCAB.len()) as f64).sqrt();
        for weight in &mut lm_head.weights {
            *weight = rng.random_range(-head_scale..head_scale);
        }

        return Ok(Self {
            token_embedding,
            blocks,
            final_norm: RmsNorm::new(d_model, cfg.eps)?,
            lm_head,
            d_model,
        })
    }

    fn next_logits(&self, context: &[usize]) -> Result<Vec<f64>, &'static str> {
        let x = self.embed_context(context);
        let token_count = x.len() / self.d_model;
        let mut h = x;
        for block in &self.blocks {
            h = block.forward(&h, token_count)?;
        }
        let h = self.final_norm.forward(&h, token_count)?;
        self.lm_head.forward(
            &h[(token_count - 1) * self.d_model..token_count * self.d_model],
            1,
        )
    }

    fn embed_context(&self, context: &[usize]) -> Vec<f64> {
        let start = context.len().saturating_sub(CONTEXT);
        let tokens = &context[start..];
        let mut x = vec![0.0; tokens.len() * self.d_model];

        for (position, &token_id) in tokens.iter().enumerate() {
            let offset = token_id * self.d_model;
            for d in 0..self.d_model {
                let angle = position as f64
                    / 10_000_f64.powf((2 * (d / 2)) as f64 / self.d_model as f64);
                let pos = if d % 2 == 0 { angle.sin() } else { angle.cos() };
                x[position * self.d_model + d] = self.token_embedding[offset + d] + pos;
            }
        }
        x
    }

    fn train_step(&mut self, token_ids: &[usize], target: usize, learning_rate: f64) -> Result<f64, &'static str> {
        let x = self.embed_context(token_ids);
        let tokens = x.len() / self.d_model;
        let mut block_inputs = Vec::with_capacity(self.blocks.len());
        let mut block_out = x.clone();
        for block in &self.blocks {
            block_inputs.push(block_out.clone());
            block_out = block.forward(&block_out, tokens)?;
        }
        let normalized = self.final_norm.forward(&block_out, tokens)?;
        let last = &normalized[(tokens - 1) * self.d_model..tokens * self.d_model];
        let logits = self.lm_head.forward(last, 1)?;

        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probs: Vec<f64> = logits.iter().map(|v| (v - max_logit).exp()).collect();
        let sum: f64 = probs.iter().sum();
        for probability in &mut probs {
            *probability /= sum;
        }
        let loss = -probs[target].max(1e-12).ln();
        probs[target] -= 1.0;

        self.lm_head.zero_grad();
        self.final_norm.zero_grad();
        for block in &mut self.blocks {
            block.attn.q_proj.zero_grad();
            block.attn.k_proj.zero_grad();
            block.attn.v_proj.zero_grad();
            block.attn.out_proj.zero_grad();
            block.ffn.fc1.zero_grad();
            block.ffn.fc2.zero_grad();
            block.norm1.zero_grad();
            block.norm2.zero_grad();
        }

        let grad_last = self.lm_head.backward(last, &probs, 1)?;
        let mut grad_normalized = vec![0.0; normalized.len()];
        grad_normalized[(tokens - 1) * self.d_model..tokens * self.d_model]
            .copy_from_slice(&grad_last);
        let grad_block = self.final_norm.backward(&block_out, &grad_normalized, tokens)?;
        let mut grad_embedding = grad_block;
        for (block, input) in self.blocks.iter_mut().zip(&block_inputs).rev() {
            grad_embedding = block.backward(input, &grad_embedding, tokens)?;
        }

        update_linear(&mut self.lm_head, learning_rate);
        update_norm(&mut self.final_norm, learning_rate);
        for block in &mut self.blocks {
            update_linear(&mut block.attn.q_proj, learning_rate);
            update_linear(&mut block.attn.k_proj, learning_rate);
            update_linear(&mut block.attn.v_proj, learning_rate);
            update_linear(&mut block.attn.out_proj, learning_rate);
            update_linear(&mut block.ffn.fc1, learning_rate);
            update_linear(&mut block.ffn.fc2, learning_rate);
            update_norm(&mut block.norm1, learning_rate);
            update_norm(&mut block.norm2, learning_rate);
        }
        let start = token_ids.len().saturating_sub(CONTEXT);
        for (position, &token_id) in token_ids[start..].iter().enumerate() {
            for d in 0..self.d_model {
                self.token_embedding[token_id * self.d_model + d] -=
                    learning_rate * grad_embedding[position * self.d_model + d].clamp(-1.0, 1.0);
            }
        }
        Ok(loss)
    }
}

fn update_linear(layer: &mut Linear, learning_rate: f64) {
    for (weight, grad) in layer.weights.iter_mut().zip(&layer.grad_weights) {
        *weight -= learning_rate * grad.clamp(-1.0, 1.0);
    }
    for (bias, grad) in layer.biases.iter_mut().zip(&layer.grad_biases) {
        *bias -= learning_rate * grad.clamp(-1.0, 1.0);
    }
}

fn update_norm(norm: &mut RmsNorm, learning_rate: f64) {
    for (scale, grad) in norm.scale.iter_mut().zip(&norm.grad_scale) {
        *scale -= learning_rate * grad.clamp(-1.0, 1.0);
    }
}

fn sample(logits: &[f64], temperature: f64) -> usize {
    let temperature = temperature.max(1e-6);
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|logit| ((logit - max_logit) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut draw = rand::rng().random_range(0.0..total);
    for (index, weight) in weights.iter().enumerate() {
        if draw < *weight {
            return index;
        }
        draw -= weight;
    }
    weights.len() - 1
}

fn generate(model: &TransformerTextModel, seed: &str, steps: usize) -> Result<String, &'static str> {
    let mut ids: Vec<usize> = seed
        .to_lowercase()
        .chars()
        .map(|ch| VOCAB.chars().position(|v| v == ch).unwrap_or(SPACE_ID))
        .collect();
    if ids.is_empty() {
        ids.push(VOCAB.chars().position(|ch| ch == ' ').unwrap());
    }

    for _ in 0..steps {
        let logits = model.next_logits(&ids)?;
        ids.push(sample(&logits, 0.8));
    }
    Ok(ids.into_iter().filter_map(|id| VOCAB.chars().nth(id)).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let content = get_data_set_txt("./data/Random English Sentences.txt")?;
    let tokens: Vec<usize> = content
        .to_lowercase()
        .chars()
        .map(|ch| VOCAB.chars().position(|v| v == ch).unwrap_or(SPACE_ID))
        .collect();

    if tokens.len() <= CONTEXT {
        return Err("training text must contain more characters than the context length".into());
    }

    let mut model = TransformerTextModel::new(32, 4, 4, 64)?;
    let sample_count = tokens.len() - CONTEXT;
    let steps_per_epoch = sample_count.min(3_000);
    let epochs = std::env::var("TRANSFORMER_EPOCHS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(100);
    let learning_rate = 0.002;
    let mut rng = rand::rng();
    
    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        for _ in 0..steps_per_epoch {
            let start = rng.random_range(0..sample_count);
            total_loss += model.train_step(
                &tokens[start..start + CONTEXT],
                tokens[start + CONTEXT],
                learning_rate,
            )?;
        }
        println!("epoch {} loss: {:.4}", epoch + 1, total_loss / steps_per_epoch as f64);
    }

    println!("trained {} transformer layers on {} characters", model.blocks.len(), tokens.len());
    println!("generated text: {}", generate(&model, "the ", 80)?);
    Ok(())
}
