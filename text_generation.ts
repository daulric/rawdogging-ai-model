import { train, softmax, ReLU, Layer, generate_self_text, build_text_samples, WINDOW_SIZE, VOCAB, split } from './core';
import { get_data_set_txt, get_text_to_arr } from "./aggregation"

// text generation
const content = get_data_set_txt("./data/Random English Sentences.txt");
const seperated_txt = get_text_to_arr(content);

const text_samples = build_text_samples(seperated_txt);

const inputSize = WINDOW_SIZE * VOCAB.length;

const layer_1 = new Layer(128, inputSize, ReLU);
const layer_2 = new Layer(64, 128, ReLU);

// Final Layer (one output neuron per character in VOCAB, softmax for next-char probabilities)
const final_layer = new Layer(VOCAB.length, 64, softmax);

const Layers = [layer_1, layer_2, final_layer];
const { trainSet } = split(text_samples, 0.5);

const model = train(Layers, trainSet, {
    epochs: 100,
    learningRate: 0.01,
});

const generated_txt = generate_self_text(Layers, "the ", 80, 0.7);
console.log("generated text:", generated_txt);
console.log("params:", model.params());
console.log("Trained Model Weights", JSON.stringify(model.get_exported_weights())); // man its a lot of weights