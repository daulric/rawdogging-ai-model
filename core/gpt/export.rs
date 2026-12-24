use serde::{Deserialize, Serialize};

use crate::core::gpt::model::GptModel;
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
    pub vocab: Vec<char>,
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
        vocab: vocab.chars.clone(),
        token_embedding: model.token_embedding.clone(),
        pos_embedding: model.pos_embedding.clone(),
        blocks,
        final_norm: serialize_norm(&model.transformer.final_norm),
        lm_head: serialize_linear(&model.lm_head),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gpt::model::GptConfig;

    #[test]
    fn export_gpt_weights_serializes_full_architecture() {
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
        assert_eq!(decoded.blocks.len(), 2);
        assert_eq!(decoded.vocab.len(), vocab.len());
        assert_eq!(decoded.config.n_layers, 2);
        assert_eq!(decoded.lm_head.out_features, vocab.len());
    }
}
