import { train, sigmoid, ReLU, Layer, generate_self_text, build_text_samples, WINDOW_SIZE, VOCAB } from './core';

// text generation
const text_samples = build_text_samples([
    "the cat sat on the mat. ",
    "the bat ran far away. ",
    "a cat ran on the mat. ",
    "a bat sat near the cat. ",
]);

const inputSize = WINDOW_SIZE * VOCAB.length;

const layer_1 = new Layer(32, inputSize, ReLU);
layer_1.set_weights(layer_1.generate_random_weights(0.2)); // Set random weights for each neuron
layer_1.set_biases(layer_1.generate_random_biases(0.1)); // Set random biases for each neuron

const layer_2 = new Layer(32, 32, ReLU);
layer_2.set_weights(layer_2.generate_random_weights(0.2))
layer_2.set_biases(layer_2.generate_random_biases(0.1));

// Final Layer (one output neuron per character in VOCAB)
const final_layer = new Layer(VOCAB.length, 32, sigmoid);
final_layer.set_weights(final_layer.generate_random_weights(0.2));
final_layer.set_biases(final_layer.generate_random_biases(0.1));

const Layers = [layer_1, layer_2, final_layer];

train(Layers, text_samples, {
    epochs: 300,
    learningRate: 0.1,
    logEvery: 50
});

const generated_txt = generate_self_text(Layers, "the cat", 20);
console.log("generated text:", generated_txt);