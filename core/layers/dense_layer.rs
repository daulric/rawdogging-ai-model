#![allow(dead_code)]
// linear layers is the same as dense layer but the difference is that this uses neurons
use rand::Rng;

use crate::core::activation::{relu, softmax};
use crate::core::activation::{classify_activation, ActivationKind, ActivationFn};
use crate::core::matrix::Matrix;
use crate::core::neuron::Neuron;

pub struct Dense {
    pub(crate) neurons: Vec<Neuron>,
    pub(crate) activation_fn: ActivationFn,
    pub(crate) activation_kind: ActivationKind,
}

impl Dense {
    pub fn new(number_of_nuerons: usize, input_size: usize, activation_fn: Option<ActivationFn>) -> Result<Self, &'static str> {
        if number_of_nuerons == 0 || input_size == 0 {
            return Err("Number of neurons and input size must be greater than 0.");
        }

        let activate_fn = activation_fn.unwrap_or(relu);
        let activation_kind = classify_activation(activate_fn);

        let neurons = (0..number_of_nuerons)
            .map(|_| Neuron::new(input_size, Some(activate_fn)))
            .collect::<Result<Vec<Neuron>, _>>()?;

        return Ok(Self {
            activation_fn: activate_fn,
            activation_kind,
            neurons,
        })
    }

    pub fn get_layer_length(&self) -> usize {
        self.neurons.len()
    }

    pub fn get_weights(&self) -> Matrix {
        self.neurons
            .iter()
            .flat_map(|n| n.weights.clone())
            .collect()
    }

    pub fn set_weights(&mut self, weights: Vec<Matrix>) -> Result<(), &'static str> {
        if weights.len() != self.neurons.len() {
            return Err("Weights array length must match the number of neurons.");
        }

        for (neuron, weight) in self.neurons.iter_mut().zip(weights) {
            neuron.set_weights(weight)?;
        }

        Ok(())
    }

    pub fn generate_random_weights(&self, scale: Option<f64>) -> Vec<Matrix> {
        let scaled_num = scale.unwrap_or(1.0);
        let mut rng = rand::rng();

        self.neurons
            .iter()
            .map(|neuron| {
                let weights = (0..neuron.weights[0].len())
                    .map(|_| rng.random_range(-1.0..1.0) * scaled_num)
                    .collect();

                vec![weights]
            })
            .collect()
    }

    pub fn set_biases(&mut self, biases: Vec<f64>) -> Result<(), &'static str> {
        if biases.len() != self.neurons.len() {
            return Err("Biases array length must match the number of neurons.");
        }

        for (neuron, bias) in self.neurons.iter_mut().zip(biases) {
            neuron.set_bias(bias)?;
        }

        Ok(())
    }

    pub fn generate_random_biases(&self, scale: f64) -> Vec<f64> {
        let mut rng = rand::rng();

        self.neurons
            .iter()
            .map(|_| rng.random_range(-1.0..1.0) * scale)
            .collect()
    }

    pub fn activate(&mut self, inputs: &Matrix) -> Matrix {
        if self.activation_kind == ActivationKind::Softmax {
            let logits: Matrix = self
                .neurons
                .iter_mut()
                .map(|neuron| {
                    let w = &neuron.weights[0];
                    let mut z = neuron.bias;

                    for (&weight, row) in w.iter().zip(inputs.iter()) {
                        let input_val = row.first().copied().unwrap_or(0.0);
                        z += weight * input_val;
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

        self.neurons
            .iter_mut()
            .flat_map(|neuron| neuron.activate(inputs))
            .collect()
    }
}

pub use Dense as Layer;