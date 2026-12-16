#![allow(dead_code)]
use rand::Rng;
use std::ptr;

use crate::core::activation::softmax;
use crate::core::matrix::Matrix;
use crate::core::neuron::Neuron;
use crate::core::neuron::ActivationFn;
use crate::core::activation::relu;

pub struct Layer {
    pub(crate) neurons: Vec<Neuron>,
    pub(crate) activation_fn: ActivationFn,
}

impl Layer {
    pub fn new(number_of_nuerons: usize, input_size: usize, activation_fn: Option<ActivationFn>) -> Result<Self, &'static str> {
        if number_of_nuerons <= 0 || input_size <= 0 {
            return Err("Number of neurons and input size must be greater than 0.")
        }

        let activate_fn = activation_fn.unwrap_or(relu);

        let neurons = (0..number_of_nuerons)
            .map(|_| Neuron::new(input_size, Some(activate_fn)))
            .collect::<Result<Vec<Neuron>, _>>()?;

        return Ok(Self {
            activation_fn: activate_fn,
            neurons: neurons,
        })
    }

    pub fn get_layer_length(&self) -> usize {
        return self.neurons.len();
    }

    pub fn get_weights(&self) -> Matrix {
        return self.neurons
            .iter()
            .flat_map(|n| n.weights.clone())
            .collect();
    }

    pub fn set_weights(&mut self, weights: Vec<Matrix>) -> Result<(), &'static str> {
        if weights.len() != self.neurons.len() {
            return Err("Weights array length must match the number of neurons.");
        }

        for (neuron, weight) in self.neurons.iter_mut().zip(weights) {
            neuron.set_weights(weight)?;
        }

        return Ok(());
    }

    pub fn generate_random_weights(&self, scale: Option<f64>) -> Vec<Matrix> {
        let scaled_num = scale.unwrap_or(1.0);
        let mut rng = rand::rng();

        return self.neurons
            .iter()
            .map(|neuron| {
                let weights = (0..neuron.weights[0].len())
                    .map(|_| rng.random_range(-1.0..1.0) * scaled_num)
                    .collect();

                return vec![weights];
            })
            .collect();
    }

    pub fn set_biases(&mut self, biases: Vec<f64>) -> Result<(), &'static str> {
        if biases.len() != self.neurons.len() {
            return Err("Biases array length must match the number of neurons.");
        }

        for (neuron, bias) in self.neurons.iter_mut().zip(biases) {
            neuron.set_bias(bias)?;
        }

        return Ok(());
    }

    pub fn generate_random_biases(&self, scale: f64) -> Vec<f64> {
        let mut rng = rand::rng();
        
        return self.neurons
            .iter()
            .map(|_| rng.random_range(-1.0..1.0) * scale )
            .collect();
    }

    pub fn activate(&mut self, inputs: &Matrix) -> Matrix {
        if ptr::fn_addr_eq(self.activation_fn, softmax as ActivationFn) {
            let logits: Matrix = self
                .neurons
                .iter_mut()
                .map(|neuron| {
                    let w = &neuron.weights[0];
                    let mut z = neuron.bias;

                    for i in 0..w.len() {
                        let input_val = inputs
                            .get(i)
                            .and_then(|row| row.first())
                            .copied()
                            .unwrap_or(0.0);

                        z += w[i] * input_val;
                    }

                    neuron.last_z = vec![vec![z]];
                    vec![z]
                })
                .collect();

            let probs = softmax(&logits);

            for (neuron, prob) in self.neurons.iter_mut().zip(&probs) {
                neuron.last_output = Some(vec![prob.clone()]);
            }

            return probs;

        }

        return self.neurons
            .iter_mut()
            .flat_map(|neuron| neuron.activate(&inputs))
            .collect();

    }


}
