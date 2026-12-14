import { Layer } from './layer';
import { sigmoid } from './activation';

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

const layer_2 = new Layer(activated_1.length, size);
layer_2.set_weights(layer_2.generate_random_weights(0.5))
layer_2.set_biases(layer_2.generate_random_biases(0.5));

const activated_2 = layer_2.activate(activated_1);
console.log("Activated outputs from layer 2:", activated_2);

// Final Layer
const final_layer = new Layer(1, size, sigmoid);
final_layer.set_weights(final_layer.generate_random_weights(0.5));
final_layer.set_biases(final_layer.generate_random_biases(0.5));

const final_output = final_layer.activate(activated_2);
console.log("Final output from the network:", final_output);

console.log("Final Layer Weights:", final_layer.get_weights());