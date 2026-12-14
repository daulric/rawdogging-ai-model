import { Neuron } from "./neuron";
import { ReLU, sigmoid } from "./activation";

// Example usage:
const size = 3; // Number of inputs to the neuron
const neuron = new Neuron(size);


// Create a sample input matrix (e.g., 3 inputs)
const inputs = [
    [0.5],
    [0.2],
    [0.8]
];