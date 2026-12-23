pub mod adam;
pub mod sdg;
pub mod momentum;

pub trait Optimizer {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str>;
    fn reset(&mut self);
}

fn validate_lengths(params: &[f64], grads: &[f64], states: &[&[f64]]) -> Result<(), &'static str> {
    if params.len() != grads.len() {
        return Err("Optimizer step length mismatch between params and grads");
    }
    for s in states {
        if s.len() != params.len() {
            return Err("Optimizer state length mismatch with params");
        }
    }
    Ok(())
}