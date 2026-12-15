import { train, sigmoid, Layer, generate_self_text, build_text_samples, WINDOW_SIZE } from './core';
// text generation
const text_samples = build_text_samples(["cat ran far", "bat sat on mat"]);

const layer_1 = new Layer(12, WINDOW_SIZE, sigmoid);
layer_1.set_weights(layer_1.generate_random_weights(0.3)); // Set random weights for each neuron
layer_1.set_biases(layer_1.generate_random_biases(0.3)); // Set random biases for each neuron

const layer_2 = new Layer(12, 12, sigmoid);
layer_2.set_weights(layer_2.generate_random_weights(0.3))
layer_2.set_biases(layer_2.generate_random_biases(0.3));

// Final Layer
const final_layer = new Layer(1, 12, sigmoid);
final_layer.set_weights(final_layer.generate_random_weights(0.3));
final_layer.set_biases(final_layer.generate_random_biases(0.3));

const Layers = [layer_1, layer_2, final_layer];

train(Layers, text_samples, {
    epochs: 500,
    learningRate: 0.5,
    logEvery: 1000
});

const generated_txt = generate_self_text(Layers, "cat", 20);
console.log("generated text:", generated_txt);