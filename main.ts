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

// Activate the neuron with the inputs
const activatedOutput_1 = neuron.activate(inputs);

// Apply activation functions
const reluOutput_1 = ReLU(activatedOutput_1);
console.log("Activated Output (ReLU):", reluOutput_1);

// Activate the second neuron with the ReLU output
const neuron_2 = new Neuron(reluOutput_1.length); // Assuming the second neuron has the same number of inputs as the ReLU output
const activated_output_2 = neuron_2.activate(reluOutput_1);
console.log("Activated Output (Neuron 2):", activated_output_2);

//const sigmoidOutput_2 = sigmoid(activated_output_2);

//console.log("Final Predicted Output: n2", sigmoidOutput_2);