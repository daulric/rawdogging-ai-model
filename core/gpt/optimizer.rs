use crate::core::gpt::model::GptModel;
use crate::core::layers::linear::Linear;
use crate::core::optimizer::adamw::AdamW;
use crate::core::optimizer::Optimizer;
use crate::core::transformer::TransformerBlock;

struct LinearOpt {
    w: AdamW,
    b: AdamW,
}

impl LinearOpt {
    fn new(layer: &Linear, lr: f64, weight_decay: f64) -> Self {
        Self {
            w: AdamW::new(layer.weights.len(), lr, 0.9, 0.999, 1e-8, weight_decay),
            b: AdamW::new(layer.biases.len(), lr, 0.9, 0.999, 1e-8, 0.0),
        }
    }

    fn set_lr(&mut self, lr: f64) {
        self.w.lr = lr;
        self.b.lr = lr;
    }

    fn step(&mut self, layer: &mut Linear) -> Result<(), &'static str> {
        self.w.step(&mut layer.weights, &layer.grad_weights)?;
        self.b.step(&mut layer.biases, &layer.grad_biases)?;
        Ok(())
    }
}

struct BlockOpt {
    norm1: AdamW,
    norm2: AdamW,
    q: LinearOpt,
    k: LinearOpt,
    v: LinearOpt,
    out: LinearOpt,
    fc1: LinearOpt,
    fc2: LinearOpt,
}

impl BlockOpt {
    fn new(block: &TransformerBlock, lr: f64, weight_decay: f64) -> Self {
        Self {
            norm1: AdamW::new(block.norm1.scale.len(), lr, 0.9, 0.999, 1e-8, 0.0),
            norm2: AdamW::new(block.norm2.scale.len(), lr, 0.9, 0.999, 1e-8, 0.0),
            q: LinearOpt::new(&block.attn.q_proj, lr, weight_decay),
            k: LinearOpt::new(&block.attn.k_proj, lr, weight_decay),
            v: LinearOpt::new(&block.attn.v_proj, lr, weight_decay),
            out: LinearOpt::new(&block.attn.out_proj, lr, weight_decay),
            fc1: LinearOpt::new(&block.ffn.fc1, lr, weight_decay),
            fc2: LinearOpt::new(&block.ffn.fc2, lr, weight_decay),
        }
    }

    fn set_lr(&mut self, lr: f64) {
        self.norm1.lr = lr;
        self.norm2.lr = lr;
        self.q.set_lr(lr);
        self.k.set_lr(lr);
        self.v.set_lr(lr);
        self.out.set_lr(lr);
        self.fc1.set_lr(lr);
        self.fc2.set_lr(lr);
    }

    fn step(&mut self, block: &mut TransformerBlock) -> Result<(), &'static str> {
        self.norm1.step(&mut block.norm1.scale, &block.norm1.grad_scale)?;
        self.norm2.step(&mut block.norm2.scale, &block.norm2.grad_scale)?;
        self.q.step(&mut block.attn.q_proj)?;
        self.k.step(&mut block.attn.k_proj)?;
        self.v.step(&mut block.attn.v_proj)?;
        self.out.step(&mut block.attn.out_proj)?;
        self.fc1.step(&mut block.ffn.fc1)?;
        self.fc2.step(&mut block.ffn.fc2)?;
        Ok(())
    }
}

pub struct GptOptimizer {
    token_emb: AdamW,
    pos_emb: AdamW,
    blocks: Vec<BlockOpt>,
    final_norm: AdamW,
    lm_head: LinearOpt,
}

impl GptOptimizer {
    pub fn new(model: &GptModel, lr: f64, weight_decay: f64) -> Self {
        Self {
            token_emb: AdamW::new(model.token_embedding.len(), lr, 0.9, 0.999, 1e-8, 0.0),
            pos_emb: AdamW::new(model.pos_embedding.len(), lr, 0.9, 0.999, 1e-8, 0.0),
            blocks: model
                .transformer
                .blocks
                .iter()
                .map(|b| BlockOpt::new(b, lr, weight_decay))
                .collect(),
            final_norm: AdamW::new(
                model.transformer.final_norm.scale.len(),
                lr,
                0.9,
                0.999,
                1e-8,
                0.0,
            ),
            lm_head: LinearOpt::new(&model.lm_head, lr, weight_decay),
        }
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.token_emb.lr = lr;
        self.pos_emb.lr = lr;
        for block in &mut self.blocks {
            block.set_lr(lr);
        }
        self.final_norm.lr = lr;
        self.lm_head.set_lr(lr);
    }

    pub fn step(&mut self, model: &mut GptModel) -> Result<(), &'static str> {
        self.token_emb
            .step(&mut model.token_embedding, &model.grad_token_embedding)?;
        self.pos_emb
            .step(&mut model.pos_embedding, &model.grad_pos_embedding)?;
        for (opt, block) in self.blocks.iter_mut().zip(&mut model.transformer.blocks) {
            opt.step(block)?;
        }
        self.final_norm.step(
            &mut model.transformer.final_norm.scale,
            &model.transformer.final_norm.grad_scale,
        )?;
        self.lm_head.step(&mut model.lm_head)?;
        Ok(())
    }
}
