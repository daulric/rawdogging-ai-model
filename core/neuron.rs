#![allow(dead_code)]
use rand::Rng;
use crate::core::matrix::Matrix;
use crate::core::activation::relu;

pub type ActivationFn = fn(matrix: &Matrix) -> Matrix;

pub struct Neuron {
    pub(crate) weights: Matrix,
    pub(crate) bias: f64,
    pub(crate) activation_fn: ActivationFn,
    pub(crate) last_z: Matrix,
    pub(crate) last_output: Option<Matrix>
}

impl Neuron {
    pub fn new(size: usize, activation_fn: Option<ActivationFn>) -> Result<Self, &'static str> {
        if size <= 0 {
            return Err("Neuron input size must be greater than 0.");
        }

        let activate_fn = activation_fn.unwrap_or(relu);
        
        let scale = if std::ptr::fn_addr_eq(activate_fn, relu as ActivationFn) {
            (2.0 / size as f64).sqrt()
        } else {
            1.0 / (size as f64).sqrt()
        };
        let mut rng = rand::rng();

        let row = (0..size).map(
            |_| rng.random_range(-1.0..1.0) * scale
        ).collect();

        Ok(Self { 
            weights: vec![row],
            bias: 0.0,
            activation_fn: activate_fn,
            last_z: vec![vec![0.0]],
            last_output: None
        })
    }

    // set the bias manually
    pub fn set_bias(&mut self, bias: f64) -> Result<(), &'static str> {
        self.bias = bias;
        return Ok(());
    }

    // set the weights manually
    pub fn set_weights(&mut self, weights: Matrix) -> Result<(), &'static str> {
        if weights.len() != 1 || weights[0].len() != self.weights[0].len() {
            return Err("Weights matrix must be of shape [1, inputSize].");
        }

        self.weights = weights;
        return Ok(());
    }

    pub fn activate(&mut self, inputs: &Matrix) -> Matrix {
        let w = &self.weights[0];
        let mut z = self.bias;

        for (&weight, row) in w.iter().zip(inputs.iter()) {
            let input_val = row.first().copied().unwrap_or(0.0);
            z += weight * input_val;
        }

        self.last_z = vec![vec![z]];
        
        let output = (self.activation_fn)(&self.last_z);
        self.last_output = Some(output.clone());
        
        return output;
    }
}