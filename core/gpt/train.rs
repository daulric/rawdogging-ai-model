use rand::Rng;

use crate::core::gpt::model::GptModel;
use crate::core::gpt::optimizer::GptOptimizer;

#[derive(Clone, Debug)]
pub struct GptTrainConfig {
    pub epochs: usize,
    pub steps_per_epoch: usize,
    pub batch_size: usize,
    pub lr_max: f64,
    pub lr_min: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub use_gpu: bool,
}

impl Default for GptTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 60,
            steps_per_epoch: 40,
            batch_size: 8,
            lr_max: 3e-3,
            lr_min: 3e-4,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            use_gpu: true,
        }
    }
}

pub fn cosine_lr(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    lr_max: f64,
    lr_min: f64,
) -> f64 {
    if step < warmup_steps && warmup_steps > 0 {
        return lr_max * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress = ((step.saturating_sub(warmup_steps)) as f64 / decay_steps as f64).min(1.0);
    lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos())
}

pub fn train_gpt(
    model: &mut GptModel,
    tokens: &[usize],
    cfg: &GptTrainConfig,
) -> Result<(), &'static str> {
    if tokens.len() <= model.context + 1 {
        return Err("training text must contain more characters than the context length");
    }
    if cfg.batch_size == 0 || cfg.epochs == 0 || cfg.steps_per_epoch == 0 {
        return Err("epochs, steps_per_epoch, and batch_size must be non-zero");
    }

    let max_start = tokens.len() - model.context - 1;
    let total_steps = cfg.epochs * cfg.steps_per_epoch;
    let warmup_steps = (total_steps / 20).max(1);
    let mut rng = rand::rng();
    let mut global_step = 0usize;

    if cfg.use_gpu {
        if let Some(mut gpu) = crate::core::gpu::GpuGptTrainer::try_new(
            model,
            cfg.batch_size,
            cfg.lr_max,
            cfg.weight_decay,
            cfg.max_grad_norm,
        ) {
            println!(
                "Training on GPU with {} chars ({} epochs x {} AdamW steps x batch {} = {} tokens/epoch)...",
                tokens.len(),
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

                for _ in 0..cfg.steps_per_epoch {
                    lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
                    for b in 0..cfg.batch_size {
                        let start = rng.random_range(0..=max_start);
                        let off = b * model.context;
                        for s in 0..model.context {
                            batch_inputs[off + s] = tokens[start + s] as u32;
                            batch_labels[off + s] = tokens[start + s + 1] as u32;
                        }
                    }
                    epoch_loss += gpu.train_step(&batch_inputs, &batch_labels, lr)?;
                    global_step += 1;
                }

                println!(
                    "epoch {}/{} | lr: {:.5} | loss: {:.4}",
                    epoch + 1,
                    cfg.epochs,
                    lr,
                    epoch_loss / cfg.steps_per_epoch as f64
                );
            }

            gpu.sync_weights_to_model(model);
            return Ok(());
        } else {
            println!("No suitable GPU found; falling back to CPU for GPT training.");
        }
    }

    let mut optimizer = GptOptimizer::new(model, cfg.lr_max, cfg.weight_decay);

    println!(
        "Training on CPU with {} chars ({} epochs x {} AdamW steps x batch {} = {} tokens/epoch)...",
        tokens.len(),
        cfg.epochs,
        cfg.steps_per_epoch,
        cfg.batch_size,
        cfg.steps_per_epoch * cfg.batch_size * model.context
    );

    for epoch in 0..cfg.epochs {
        let mut epoch_loss = 0.0;
        let mut lr = cfg.lr_max;

        for _ in 0..cfg.steps_per_epoch {
            lr = cosine_lr(global_step, total_steps, warmup_steps, cfg.lr_max, cfg.lr_min);
            optimizer.set_lr(lr);
            model.zero_grad();

            let mut batch_loss = 0.0;
            for _ in 0..cfg.batch_size {
                let start = rng.random_range(0..=max_start);
                batch_loss += model.accumulate_sequence_grad(
                    &tokens[start..start + model.context],
                    &tokens[start + 1..start + model.context + 1],
                )?;
            }

            model.scale_and_clip_grads(1.0 / cfg.batch_size as f64, cfg.max_grad_norm);
            optimizer.step(model)?;

            epoch_loss += batch_loss / cfg.batch_size as f64;
            global_step += 1;
        }

        println!(
            "epoch {}/{} | lr: {:.5} | loss: {:.4}",
            epoch + 1,
            cfg.epochs,
            lr,
            epoch_loss / cfg.steps_per_epoch as f64
        );
    }

    Ok(())
}
