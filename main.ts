import { train, sigmoid, Layer , split, test } from './core';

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

const layer_2 = new Layer(inputs.length, size);
layer_2.set_weights(layer_2.generate_random_weights(0.5))
layer_2.set_biases(layer_2.generate_random_biases(0.5));

// Final Layer
const final_layer = new Layer(1, size, sigmoid);
final_layer.set_weights(final_layer.generate_random_weights(0.5));
final_layer.set_biases(final_layer.generate_random_biases(0.5));

const training_data = [
  { input: [[0.95], [0.90], [0.92]], target: [[1]] },
  { input: [[0.85], [0.78], [0.80]], target: [[1]] },
  { input: [[0.72], [0.75], [0.70]], target: [[1]] },
  { input: [[0.88], [0.68], [0.74]], target: [[1]] },
  { input: [[0.40], [0.45], [0.38]], target: [[0]] },
  { input: [[0.55], [0.35], [0.42]], target: [[0]] },
  { input: [[0.30], [0.25], [0.33]], target: [[0]] },
  { input: [[0.62], [0.40], [0.45]], target: [[0]] },
];

const layers = [layer_1, layer_2, final_layer];
const { trainSet, testSet } = split(training_data, 0.8);

const trained_model = train(layers, trainSet, {
    epochs: 100,
    learningRate: 0.1,
    logEvery: 0
});

console.log("Output:", trained_model?.value);
console.log("Shape:", trained_model.shape.rows, trained_model.shape.cols);
console.log("Params:", trained_model.params())
console.log("Trained Model Weights", JSON.stringify(trained_model.get_exported_weights()));

const test_final = test(layers, testSet);
console.log("Test Result:", test_final);