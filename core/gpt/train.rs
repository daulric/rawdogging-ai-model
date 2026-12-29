use std::io::{self, Write};
use rand::seq::SliceRandom;
use rand::Rng;

use crate::aggregation::get_data_set::save_to_file;
use crate::core::gpt::export::export_gpt_weights;
use crate::core::gpt::model::GptModel;
use crate::core::gpt::optimizer::GptOptimizer;
use crate::core::gpt::vocab::Vocab;

#[derive(Clone, Debug)]
pub struct GptTrainConfig {
    pub epochs: usize,
    pub steps_per_epoch: usize,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub lr_max: f64,
    pub lr_min: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub use_gpu: bool,
    pub shuffle_windows: bool,
    pub save_best_val: bool,
    pub eval_every: usize,
    pub checkpoint_every: usize,
}

impl Default for GptTrainConfig {
    fn default() -> Self {
        return Self {
            epochs: 60,
            steps_per_epoch: 40,
            batch_size: 8,
            grad_accum_steps: 1,
            lr_max: 3e-3,
            lr_min: 3e-4,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            use_gpu: true,
            shuffle_windows: true,
            save_best_val: true,
            eval_every: 10,
            checkpoint_every: 0,
        }
    }
}

pub fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, lr_max: f64, lr_min: f64) -> f64 {
    if step < warmup_steps && warmup_steps > 0 {
        return lr_max * ((step + 1) as f64 / warmup_steps as f64);
    }

    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress = ((step.saturating_sub(warmup_steps)) as f64 / decay_steps as f64).min(1.0);
    
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn split_train_val(tokens: &[usize], context: usize) -> (&[usize], Option<&[usize]>) {
    let min_val = context + 2;
    if tokens.len() < min_val * 5 {
        return (tokens, None);
    }
    let val_len = (tokens.len() / 100).max(min_val).min(50_000);
    let split = tokens.len() - val_len;
    (&tokens[..split], Some(&tokens[split..]))
}

fn compute_val_loss(model: &GptModel, val_tokens: &[usize], num_windows: usize) -> Option<f64> {
    if val_tokens.len() <= model.context + 1 {
        return None;
    }
    let max_start = val_tokens.len() - model.context - 1;
    let count = num_windows.max(1);
    let stride = (max_start / count).max(1);
    let mut sum = 0.0;
    let mut seen = 0usize;
    for i in 0..count {
        let start = (i * stride).min(max_start);
        if let Ok(loss) = model.sequence_loss(
            &val_tokens[start..start + model.context],
            &val_tokens[start + 1..start + model.context + 1],
        ) {
            sum += loss;
            seen += 1;
        }
    }
    (seen > 0).then_some(sum / seen as f64)
}

fn save_checkpoint_as(model: &GptModel, vocab: &Vocab, epoch: usize, out_name: &str) {
    let exported = export_gpt_weights(model, vocab);
    if let Ok(json) = serde_json::to_string_pretty(&exported) {
        if let Err(err) = save_to_file(out_name, "json", &json) {
            eprintln!("Warning: checkpoint save failed at epoch {}: {}", epoch, err);
        } else {
            println!("  [checkpoint saved at epoch {} -> out/{}.json]", epoch, out_name);
        }
    }
}

fn save_checkpoint(model: &GptModel, vocab: &Vocab, epoch: usize) {
    return save_checkpoint_as(model, vocab, epoch, "natural_language/gpt_weights");
}

struct WindowBatchSampler {
    offsets: Vec<usize>,
    cursor: usize,
    max_start: usize,
    stride: usize,
    shuffle: bool,
}

impl WindowBatchSampler {
    fn new(max_start: usize, context: usize, shuffle: bool) -> Self {
        let stride = (context / 2).max(1);
        let mut sampler = Self {
            offsets: Vec::new(),
            cursor: 0,
            max_start,
            stride,
            shuffle,
        };
        
        sampler.refill(&mut rand::rng());
        return sampler
    }

    fn refill(&mut self, rng: &mut impl Rng) {
        self.offsets.clear();
        let mut pos = 0usize;
        
        while pos <= self.max_start {
            self.offsets.push(pos);
            pos += self.stride;
        }
        
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        
        if self.shuffle {
            self.offsets.shuffle(rng);
        }

        self.cursor = 0;
    }

    fn next_start(&mut self, rng: &mut impl Rng) -> usize {
        if !self.shuffle {
            return rng.random_range(0..=self.max_start);
        }
        
        if self.cursor >= self.offsets.len() {
            self.refill(rng);
        }
        
        let start = self.offsets[self.cursor];
        self.cursor += 1;
       
        return start
    }
}

pub fn train_gpt(model: &mut GptModel, tokens: &[usize], cfg: &GptTrainConfig) -> Result<(), &'static str> {
    return train_gpt_with_checkpoints(model, tokens, cfg, None)
}

pub fn train_gpt_with_checkpoints(model: &mut GptModel, tokens: &[usize], cfg: &GptTrainConfig, vocab: Option<&Vocab>) -> Result<(), &'static str> {
    if tokens.len() <= model.context + 1 {
        return Err("training text must contain more characters than the context length");
    }

    if cfg.batch_size == 0 || cfg.grad_accum_steps == 0 || cfg.epochs == 0 || cfg.steps_per_epoch == 0 {
        return Err("epochs, steps_per_epoch, batch_size, and grad_accum_steps must be non-zero");
    }

    let (train_tokens, val_tokens) = split_train_val(tokens, model.context);
    let max_start = train_tokens.len() - model.context - 1;
    let total_steps = cfg.epochs * cfg.steps_per_epoch;
    let warmup_steps = (total_steps / 20).max(1);
    let mut rng = rand::rng();
    let mut sampler = WindowBatchSampler::new(max_start, model.context, cfg.shuffle_windows);
    let mut global_step = 0usize;
    let mut best_val_loss = f64::INFINITY;

    if cfg.use_gpu {
        if let Some(mut gpu) = crate::core::gpu::GpuGptTrainer::try_new(
            model,
            cfg.batch_size,
            cfg.lr_max,
            cfg.weight_decay,
            cfg.max_grad_norm,
        ) {
            println!(
                "Training on GPU with {} train chars ({} val chars) | {} epochs x {} AdamW steps x batch {} = {} tokens/epoch",
                train_tokens.len(),
                val_tokens.map_or(0, |v| v.len()),
                cfg.epochs,
                cfg.steps_per_epoch,
                cfg.batch_size,
                cfg.steps_per_epoch * cfg.batch_size * model.context
            );
            let mut batch_inputs = vec![0u32; cfg.batch_size * model.context];
            let mut batch_labels = vec![0u32; cfg.batch_size * model.context];

            for epoch in 0..cfg.epochs {
                let mut epoch_loss = 0.0;
                let mut lr = cfg.lr_max;

                for step_idx in 0..cfg.steps_per_epoch {
                    lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
                    for b in 0..cfg.batch_size {
                        let start = sampler.next_start(&mut rng);
                        let off = b * model.context;
                        for s in 0..model.context {
                            batch_inputs[off + s] = train_tokens[start + s] as u32;
                            batch_labels[off + s] = train_tokens[start + s + 1] as u32;
                        }
                    }
                    let step_loss = gpu.train_step(&batch_inputs, &batch_labels, lr)?;
                    epoch_loss += step_loss;
                    global_step += 1;
                    if (step_idx + 1) % 5 == 0 || step_idx + 1 == cfg.steps_per_epoch {
                        print!(
                            "\r  epoch {}/{} | step {}/{} | step_loss: {:.4}",
                            epoch + 1,
                            cfg.epochs,
                            step_idx + 1,
                            cfg.steps_per_epoch,
                            step_loss
                        );
                        let _ = io::stdout().flush();
                    }
                }
                print!("\r\x1b[2K");
                let _ = io::stdout().flush();

                let epoch_num = epoch + 1;
                let need_eval =
                    cfg.eval_every > 0 && (epoch_num % cfg.eval_every == 0 || epoch_num == cfg.epochs);
                let need_ckpt =
                    cfg.checkpoint_every > 0 && epoch_num % cfg.checkpoint_every == 0 && epoch_num < cfg.epochs;

                if need_eval || need_ckpt {
                    gpu.sync_weights_to_model(model);
                }

                let mut saved_this_epoch = false;
                if need_eval {
                    if let Some(vt) = val_tokens {
                        if let Some(val_loss) = compute_val_loss(model, vt, 16) {
                            let is_best = val_loss < best_val_loss;
                            if is_best {
                                best_val_loss = val_loss;
                            }
                            println!(
                                "epoch {}/{} | lr: {:.5} | train_loss: {:.4} | val_loss: {:.4}{}",
                                epoch_num,
                                cfg.epochs,
                                lr,
                                epoch_loss / cfg.steps_per_epoch as f64,
                                val_loss,
                                if is_best { " *" } else { "" }
                            );
                            if cfg.save_best_val && is_best {
                                if let Some(v) = vocab {
                                    save_checkpoint(model, v, epoch_num);
                                    saved_this_epoch = true;
                                }
                            }
                        }
                    } else {
                        println!(
                            "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                            epoch_num,
                            cfg.epochs,
                            lr,
                            epoch_loss / cfg.steps_per_epoch as f64
                        );
                    }
                } else {
                    println!(
                        "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                        epoch_num,
                        cfg.epochs,
                        lr,
                        epoch_loss / cfg.steps_per_epoch as f64
                    );
                }

                if need_ckpt && !saved_this_epoch {
                    if let Some(v) = vocab {
                        save_checkpoint(model, v, epoch_num);
                    }
                }
            }

            gpu.sync_weights_to_model(model);
            return Ok(());
        } else {
            println!("No suitable GPU found; falling back to CPU for GPT training.");
        }
    }

    let mut optimizer = GptOptimizer::new(model, cfg.lr_max, cfg.weight_decay);

    let effective_batch = cfg.batch_size * cfg.grad_accum_steps;
    println!(
        "Training on CPU with {} train chars ({} val chars) | {} epochs x {} AdamW steps x batch {} (accum {}) = {} tokens/epoch",
        train_tokens.len(),
        val_tokens.map_or(0, |v| v.len()),
        cfg.epochs,
        cfg.steps_per_epoch,
        cfg.batch_size,
        cfg.grad_accum_steps,
        cfg.steps_per_epoch * effective_batch * model.context
    );

    for epoch in 0..cfg.epochs {
        let mut epoch_loss = 0.0;
        let mut lr = cfg.lr_max;

        for _ in 0..cfg.steps_per_epoch {
            lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
            optimizer.set_lr(lr);
            model.zero_grad();

            let mut step_loss = 0.0;
            for _ in 0..cfg.grad_accum_steps {
                for _ in 0..cfg.batch_size {
                    let start = sampler.next_start(&mut rng);
                    step_loss += model.accumulate_sequence_grad(
                        &train_tokens[start..start + model.context],
                        &train_tokens[start + 1..start + model.context + 1],
                    )?;
                }
            }

            model.scale_and_clip_grads(1.0 / effective_batch as f64, cfg.max_grad_norm);
            optimizer.step(model)?;

            epoch_loss += step_loss / effective_batch as f64;
            global_step += 1;
        }

        let epoch_num = epoch + 1;
        let need_eval =
            cfg.eval_every > 0 && (epoch_num % cfg.eval_every == 0 || epoch_num == cfg.epochs);
        let mut saved_this_epoch = false;
        if need_eval {
            if let Some(vt) = val_tokens {
                if let Some(val_loss) = compute_val_loss(model, vt, 16) {
                    let is_best = val_loss < best_val_loss;
                    if is_best {
                        best_val_loss = val_loss;
                    }
                    println!(
                        "epoch {}/{} | lr: {:.5} | train_loss: {:.4} | val_loss: {:.4}{}",
                        epoch_num,
                        cfg.epochs,
                        lr,
                        epoch_loss / cfg.steps_per_epoch as f64,
                        val_loss,
                        if is_best { " *" } else { "" }
                    );
                    if cfg.save_best_val && is_best {
                        if let Some(v) = vocab {
                            save_checkpoint(model, v, epoch_num);
                            saved_this_epoch = true;
                        }
                    }
                }
            } else {
                println!(
                    "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                    epoch_num,
                    cfg.epochs,
                    lr,
                    epoch_loss / cfg.steps_per_epoch as f64
                );
            }
        } else {
            println!(
                "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                epoch_num,
                cfg.epochs,
                lr,
                epoch_loss / cfg.steps_per_epoch as f64
            );
        }

        if cfg.checkpoint_every > 0 && epoch_num % cfg.checkpoint_every == 0 && epoch_num < cfg.epochs && !saved_this_epoch {
            if let Some(v) = vocab {
                save_checkpoint(model, v, epoch_num);
            }
        }
    }

    Ok(())
}

/// Trains `GptModel` using a bounded-RAM `StreamingTokenLoader` so large datasets are
/// streamed chunk-by-chunk from disk and freed immediately after feeding.
pub fn train_gpt_streaming(model: &mut GptModel, loader: &mut crate::core::gpt::stream::StreamingTokenLoader, vocab: &Vocab, val_tokens: Option<&[usize]>, cfg: &GptTrainConfig, ckpt_name: &str) -> Result<(), &'static str> {
    if cfg.batch_size == 0 || cfg.grad_accum_steps == 0 || cfg.epochs == 0 || cfg.steps_per_epoch == 0 {
        return Err("epochs, steps_per_epoch, batch_size, and grad_accum_steps must be non-zero");
    }

    let total_steps = cfg.epochs * cfg.steps_per_epoch;
    let warmup_steps = (total_steps / 20).max(1);
    let mut rng = rand::rng();
    let mut global_step = 0usize;
    let mut best_val_loss = f64::INFINITY;

    if cfg.use_gpu {
        if let Some(mut gpu) = crate::core::gpu::GpuGptTrainer::try_new(
            model,
            cfg.batch_size,
            cfg.lr_max,
            cfg.weight_decay,
            cfg.max_grad_norm,
        ) {
            println!(
                "Streaming training on GPU ({} val tokens) | {} epochs x {} AdamW steps x batch {} = {} tokens/epoch",
                val_tokens.map_or(0, |v| v.len()),
                cfg.epochs,
                cfg.steps_per_epoch,
                cfg.batch_size,
                cfg.steps_per_epoch * cfg.batch_size * model.context
            );
            let mut batch_inputs = vec![0u32; cfg.batch_size * model.context];
            let mut batch_labels = vec![0u32; cfg.batch_size * model.context];

            for epoch in 0..cfg.epochs {
                let mut epoch_loss = 0.0;
                let mut lr = cfg.lr_max;

                for step_idx in 0..cfg.steps_per_epoch {
                    lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
                    for b in 0..cfg.batch_size {
                        let (inp, tgt) = loader.next_window(vocab, &mut rng)?;
                        let off = b * model.context;
                        for s in 0..model.context {
                            batch_inputs[off + s] = inp[s] as u32;
                            batch_labels[off + s] = tgt[s] as u32;
                        }
                    }
                    let step_loss = gpu.train_step(&batch_inputs, &batch_labels, lr)?;
                    epoch_loss += step_loss;
                    global_step += 1;
                    if (step_idx + 1) % 5 == 0 || step_idx + 1 == cfg.steps_per_epoch {
                        print!(
                            "\r  epoch {}/{} | step {}/{} | step_loss: {:.4} | streamed: {} tok",
                            epoch + 1,
                            cfg.epochs,
                            step_idx + 1,
                            cfg.steps_per_epoch,
                            step_loss,
                            loader.total_tokens_streamed
                        );
                        let _ = io::stdout().flush();
                    }
                }
                print!("\r\x1b[2K");
                let _ = io::stdout().flush();

                let epoch_num = epoch + 1;
                let need_eval =  cfg.eval_every > 0 && (epoch_num % cfg.eval_every == 0 || epoch_num == cfg.epochs);
                let need_ckpt = cfg.checkpoint_every > 0 && epoch_num % cfg.checkpoint_every == 0 && epoch_num < cfg.epochs;

                if need_eval || need_ckpt {
                    gpu.sync_weights_to_model(model);
                }

                let mut saved_this_epoch = false;

                if need_eval {
                    if let Some(vt) = val_tokens {
                        if let Some(val_loss) = compute_val_loss(model, vt, 16) {
                            let is_best = val_loss < best_val_loss;
                            if is_best {
                                best_val_loss = val_loss;
                            }
                            println!(
                                "epoch {}/{} | lr: {:.5} | train_loss: {:.4} | val_loss: {:.4}{} | streamed: {} tok",
                                epoch_num,
                                cfg.epochs,
                                lr,
                                epoch_loss / cfg.steps_per_epoch as f64,
                                val_loss,
                                if is_best { " *" } else { "" },
                                loader.total_tokens_streamed
                            );
                            if cfg.save_best_val && is_best {
                                save_checkpoint_as(model, vocab, epoch_num, ckpt_name);
                                saved_this_epoch = true;
                            }
                        }
                    } else {
                        println!(
                            "epoch {}/{} | lr: {:.5} | loss: {:.4} | streamed: {} tok",
                            epoch_num,
                            cfg.epochs,
                            lr,
                            epoch_loss / cfg.steps_per_epoch as f64,
                            loader.total_tokens_streamed
                        );
                    }
                } else {
                    println!(
                        "epoch {}/{} | lr: {:.5} | loss: {:.4} | streamed: {} tok",
                        epoch_num,
                        cfg.epochs,
                        lr,
                        epoch_loss / cfg.steps_per_epoch as f64,
                        loader.total_tokens_streamed
                    );
                }

                if need_ckpt && !saved_this_epoch {
                    save_checkpoint_as(model, vocab, epoch_num, ckpt_name);
                }
            }

            gpu.sync_weights_to_model(model);
            return Ok(());
        } else {
            println!("No suitable GPU found; falling back to CPU for streaming GPT training.");
        }
    }

    let mut optimizer = GptOptimizer::new(model, cfg.lr_max, cfg.weight_decay);
    let effective_batch = cfg.batch_size * cfg.grad_accum_steps;
    
    println!(
        "Streaming training on CPU ({} val tokens) | {} epochs x {} AdamW steps x batch {} (accum {})",
        val_tokens.map_or(0, |v| v.len()),
        cfg.epochs,
        cfg.steps_per_epoch,
        cfg.batch_size,
        cfg.grad_accum_steps
    );

    for epoch in 0..cfg.epochs {
        let mut epoch_loss = 0.0;
        let mut lr = cfg.lr_max;

        for _ in 0..cfg.steps_per_epoch {
            lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
            optimizer.set_lr(lr);
            model.zero_grad();

            let mut step_loss = 0.0;
            for _ in 0..cfg.grad_accum_steps {
                for _ in 0..cfg.batch_size {
                    let (inp, tgt) = loader.next_window(vocab, &mut rng)?;
                    step_loss += model.accumulate_sequence_grad(inp, tgt)?;
                }
            }

            model.scale_and_clip_grads(1.0 / effective_batch as f64, cfg.max_grad_norm);
            optimizer.step(model)?;

            epoch_loss += step_loss / effective_batch as f64;
            global_step += 1;
        }

        let epoch_num = epoch + 1;
        let need_eval = cfg.eval_every > 0 && (epoch_num % cfg.eval_every == 0 || epoch_num == cfg.epochs);
        let mut saved_this_epoch = false;
        
        if need_eval {
            if let Some(vt) = val_tokens {
                if let Some(val_loss) = compute_val_loss(model, vt, 16) {
                    let is_best = val_loss < best_val_loss;
                    if is_best {
                        best_val_loss = val_loss;
                    }
                    println!(
                        "epoch {}/{} | lr: {:.5} | train_loss: {:.4} | val_loss: {:.4}{}",
                        epoch_num,
                        cfg.epochs,
                        lr,
                        epoch_loss / cfg.steps_per_epoch as f64,
                        val_loss,
                        if is_best { " *" } else { "" }
                    );
                    if cfg.save_best_val && is_best {
                        save_checkpoint_as(model, vocab, epoch_num, ckpt_name);
                        saved_this_epoch = true;
                    }
                }
            } else {
                println!(
                    "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                    epoch_num,
                    cfg.epochs,
                    lr,
                    epoch_loss / cfg.steps_per_epoch as f64
                );
            }
        } else {
            println!(
                "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                epoch_num,
                cfg.epochs,
                lr,
                epoch_loss / cfg.steps_per_epoch as f64
            );
        }

        if cfg.checkpoint_every > 0 && epoch_num % cfg.checkpoint_every == 0 && epoch_num < cfg.epochs && !saved_this_epoch {
            save_checkpoint_as(model, vocab, epoch_num, ckpt_name);
        }
    }

    return Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gpt::model::GptConfig;

    #[test]
    fn train_gpt_with_grad_accum_and_shuffled_batches_reduces_loss() {
        let cfg = GptConfig {
            vocab_size: 8,
            context: 6,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            eps: 1e-5,
        };
        let mut model = GptModel::new(&cfg).unwrap();
        let tokens: Vec<usize> = (0..64).map(|i| i % 8).collect();
        let initial_loss = model.sequence_loss(&tokens[0..6], &tokens[1..7]).unwrap();

        let train_cfg = GptTrainConfig {
            epochs: 4,
            steps_per_epoch: 5,
            batch_size: 2,
            grad_accum_steps: 2,
            lr_max: 1e-2,
            lr_min: 1e-3,
            use_gpu: false,
            shuffle_windows: true,
            save_best_val: false,
            eval_every: 0,
            checkpoint_every: 0,
            ..GptTrainConfig::default()
        };

        train_gpt(&mut model, &tokens, &train_cfg).unwrap();
        let final_loss = model.sequence_loss(&tokens[0..6], &tokens[1..7]).unwrap();
        assert!(
            final_loss < initial_loss,
            "expected loss to drop: initial={initial_loss}, final={final_loss}"
        );
    }
}
