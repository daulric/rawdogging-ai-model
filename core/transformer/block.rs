use crate::core::transformer::{ FeedForward, MultiHeadAttention, RmsNorm, TransformerConfig };

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub attn: MultiHeadAttention,
    pub norm2: RmsNorm,
    pub ffn: FeedForward,
}

impl TransformerBlock {
    pub fn new(cfg: &TransformerConfig) -> Result<Self, &'static str> {
        cfg.validate()?;
        
        return Ok(Self {
            norm1: RmsNorm::new(cfg.d_model, cfg.eps)?,
            attn: MultiHeadAttention::new(cfg)?,
            norm2: RmsNorm::new(cfg.d_model, cfg.eps)?,
            ffn: FeedForward::new(cfg)?,
        })
    }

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
        
        return Ok(out)
    }
}