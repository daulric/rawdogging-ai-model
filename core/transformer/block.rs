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

    pub fn backward(&mut self, x: &[f64], grad_out: &[f64], seq_len: usize) -> Result<Vec<f64>, &'static str> {
        if x.len() != grad_out.len() {
            return Err("TransformerBlock::backward input shape mismatch");
        }

        let n1 = self.norm1.forward(x, seq_len)?;
        let attention = self.attn.forward(&n1, seq_len)?;
        let h1: Vec<f64> = x.iter().zip(attention).map(|(a, b)| a + b).collect();

        let n2 = self.norm2.forward(&h1, seq_len)?;
        let grad_ffn = self.ffn.backward(&n2, grad_out, seq_len)?;
        let grad_h1_from_ffn = self.norm2.backward(&h1, &grad_ffn, seq_len)?;
        let grad_h1: Vec<f64> = grad_out
            .iter()
            .zip(grad_h1_from_ffn)
            .map(|(a, b)| a + b)
            .collect();

        let grad_n1 = self.attn.backward(&n1, &grad_h1, seq_len)?;
        let grad_x_from_attention = self.norm1.backward(x, &grad_n1, seq_len)?;
        
        return Ok(grad_h1
            .iter()
            .zip(grad_x_from_attention)
            .map(|(a, b)| a + b)
            .collect())
    }
}