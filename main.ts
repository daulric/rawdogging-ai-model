import { Layer } from './layer';

// Example usage:
const size = 3; // Number of inputs to the neuron

// Create a sample input matrix (e.g., 3 inputs)
const inputs = [
    [0.5],
    [0.2],
    [0.8]
];

const layer_1 = new Layer(inputs.length, size); // Create a layer with (number of inputs) neurons, each expecting 3 inputs
layer_1.set_weights(layer_1.generate_random_weights(0.5)); // Set random weights for each neuron
layer_1.set_biases(layer_1.generate_random_biases(0.5)); // Set random biases for each neuron

const activated_1 = layer_1.activate(inputs);
console.log("Activated outputs from layer 1:", activated_1);