use serde::{Deserialize, Serialize};

use crate::core::gpt::model::{GptConfig, GptModel};
use crate::core::gpt::vocab::Vocab;
use crate::core::layers::linear::Linear;
use crate::core::transformer::RmsNorm;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedGptConfig {
    pub vocab_size: usize,
    pub context: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub causal: bool,
    pub eps: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub weights: Vec<f64>,
    pub biases: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedRmsNorm {
    pub dim: usize,
    pub eps: f64,
    pub scale: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedAttention {
    pub q_proj: SerializedLinear,
    pub k_proj: SerializedLinear,
    pub v_proj: SerializedLinear,
    pub out_proj: SerializedLinear,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedFeedForward {
    pub fc1: SerializedLinear,
    pub fc2: SerializedLinear,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedTransformerBlock {
    pub layer_index: usize,
    pub norm1: SerializedRmsNorm,
    pub attn: SerializedAttention,
    pub norm2: SerializedRmsNorm,
    pub ffn: SerializedFeedForward,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedGptModel {
    pub config: SerializedGptConfig,
    #[serde(default)]
    pub vocab: Vec<char>,
    #[serde(default)]
    pub bpe_tokens: Vec<String>,
    #[serde(default)]
    pub bpe_merges: Vec<(usize, usize)>,
    pub token_embedding: Vec<f64>,
    pub pos_embedding: Vec<f64>,
    pub blocks: Vec<SerializedTransformerBlock>,
    pub final_norm: SerializedRmsNorm,
    pub lm_head: SerializedLinear,
}

fn serialize_linear(layer: &Linear) -> SerializedLinear {
    SerializedLinear {
        in_features: layer.in_features,
        out_features: layer.out_features,
        weights: layer.weights.clone(),
        biases: layer.biases.clone(),
    }
}

fn serialize_norm(norm: &RmsNorm) -> SerializedRmsNorm {
    SerializedRmsNorm {
        dim: norm.dim,
        eps: norm.eps,
        scale: norm.scale.clone(),
    }
}

pub fn export_gpt_weights(model: &GptModel, vocab: &Vocab) -> SerializedGptModel {
    let t_cfg = &model.transformer.cfg;
    let blocks = model
        .transformer
        .blocks
        .iter()
        .enumerate()
        .map(|(layer_index, block)| SerializedTransformerBlock {
            layer_index,
            norm1: serialize_norm(&block.norm1),
            attn: SerializedAttention {
                q_proj: serialize_linear(&block.attn.q_proj),
                k_proj: serialize_linear(&block.attn.k_proj),
                v_proj: serialize_linear(&block.attn.v_proj),
                out_proj: serialize_linear(&block.attn.out_proj),
            },
            norm2: serialize_norm(&block.norm2),
            ffn: SerializedFeedForward {
                fc1: serialize_linear(&block.ffn.fc1),
                fc2: serialize_linear(&block.ffn.fc2),
            },
        })
        .collect();

    SerializedGptModel {
        config: SerializedGptConfig {
            vocab_size: model.vocab_size,
            context: model.context,
            d_model: model.d_model,
            n_heads: t_cfg.n_heads,
            n_layers: t_cfg.n_layers,
            d_ff: t_cfg.d_ff,
            causal: t_cfg.causal,
            eps: t_cfg.eps,
        },
        vocab: if vocab.is_bpe() { Vec::new() } else { vocab.chars.clone() },
        bpe_tokens: if vocab.is_bpe() { vocab.tokens.clone() } else { Vec::new() },
        bpe_merges: vocab.merges.clone(),
        token_embedding: model.token_embedding.clone(),
        pos_embedding: model.pos_embedding.clone(),
        blocks,
        final_norm: serialize_norm(&model.transformer.final_norm),
        lm_head: serialize_linear(&model.lm_head),
    }
}

fn deserialize_linear(dst: &mut Linear, src: &SerializedLinear) -> Result<(), &'static str> {
    if dst.in_features != src.in_features
        || dst.out_features != src.out_features
        || dst.weights.len() != src.weights.len()
        || dst.biases.len() != src.biases.len()
    {
        return Err("SerializedLinear shape mismatch");
    }
    dst.weights.copy_from_slice(&src.weights);
    dst.biases.copy_from_slice(&src.biases);
    Ok(())
}

fn deserialize_norm(dst: &mut RmsNorm, src: &SerializedRmsNorm) -> Result<(), &'static str> {
    if dst.dim != src.dim || dst.scale.len() != src.scale.len() {
        return Err("SerializedRmsNorm shape mismatch");
    }
    dst.scale.copy_from_slice(&src.scale);
    Ok(())
}

pub fn import_gpt_weights(serialized: &SerializedGptModel) -> Result<(GptModel, Vocab), &'static str> {
    let cfg = GptConfig {
        vocab_size: serialized.config.vocab_size,
        context: serialized.config.context,
        d_model: serialized.config.d_model,
        n_heads: serialized.config.n_heads,
        n_layers: serialized.config.n_layers,
        d_ff: serialized.config.d_ff,
        eps: serialized.config.eps,
    };

    let vocab = if !serialized.bpe_tokens.is_empty() {
        if serialized.bpe_tokens.len() != cfg.vocab_size {
            return Err("SerializedGptModel bpe_tokens length mismatch");
        }
        Vocab::from_bpe(serialized.bpe_tokens.clone(), serialized.bpe_merges.clone())
    } else {
        if serialized.vocab.len() != cfg.vocab_size {
            return Err("SerializedGptModel vocab length mismatch");
        }
        Vocab::from_chars(serialized.vocab.clone())
    };
    let mut model = GptModel::new(&cfg)?;
    if model.token_embedding.len() != serialized.token_embedding.len()
        || model.pos_embedding.len() != serialized.pos_embedding.len()
        || model.transformer.blocks.len() != serialized.blocks.len()
    {
        return Err("SerializedGptModel buffer size mismatch");
    }

    model.token_embedding.copy_from_slice(&serialized.token_embedding);
    model.pos_embedding.copy_from_slice(&serialized.pos_embedding);

    for (block, sb) in model.transformer.blocks.iter_mut().zip(&serialized.blocks) {
        deserialize_norm(&mut block.norm1, &sb.norm1)?;
        deserialize_linear(&mut block.attn.q_proj, &sb.attn.q_proj)?;
        deserialize_linear(&mut block.attn.k_proj, &sb.attn.k_proj)?;
        deserialize_linear(&mut block.attn.v_proj, &sb.attn.v_proj)?;
        deserialize_linear(&mut block.attn.out_proj, &sb.attn.out_proj)?;
        deserialize_norm(&mut block.norm2, &sb.norm2)?;
        deserialize_linear(&mut block.ffn.fc1, &sb.ffn.fc1)?;
        deserialize_linear(&mut block.ffn.fc2, &sb.ffn.fc2)?;
    }

    deserialize_norm(&mut model.transformer.final_norm, &serialized.final_norm)?;
    deserialize_linear(&mut model.lm_head, &serialized.lm_head)?;

    return Ok((model, vocab))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_and_import_gpt_weights_round_trip() {
        let vocab = Vocab::from_text("hello world.");
        let cfg = GptConfig {
            vocab_size: vocab.len(),
            context: 8,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            eps: 1e-5,
        };
        let model = GptModel::new(&cfg).unwrap();
        let exported = export_gpt_weights(&model, &vocab);
        let json = serde_json::to_string(&exported).unwrap();
        let decoded: SerializedGptModel = serde_json::from_str(&json).unwrap();
        let (restored, restored_vocab) = import_gpt_weights(&decoded).unwrap();
        assert_eq!(restored_vocab.chars, vocab.chars);
        for (&a, &b) in restored.token_embedding.iter().zip(&model.token_embedding) {
            assert!((a - b).abs() < 1e-15);
        }
        for (&a, &b) in restored.lm_head.weights.iter().zip(&model.lm_head.weights) {
            assert!((a - b).abs() < 1e-15);
        }
        for (&a, &b) in restored.transformer.blocks[0]
            .attn
            .q_proj
            .weights
            .iter()
            .zip(&model.transformer.blocks[0].attn.q_proj.weights)
        {
            assert!((a - b).abs() < 1e-15);
        }
    }
}
