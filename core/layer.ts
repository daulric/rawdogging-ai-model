import { Neuron, type ActivationFn } from './neuron';
import { type Matrix } from './matrix';
import { softmax } from './activation';

export class Layer {
    neurons: Neuron[];
    activationFn?: ActivationFn;

    constructor(num_of_neurons: number, inputSize: number, activationFn?: ActivationFn) {
        if (num_of_neurons <= 0 || inputSize <= 0) {
            throw new Error("Number of neurons and input size must be greater than 0.");
        }
        this.activationFn = activationFn;
        this.neurons = Array.from({ length: num_of_neurons }, () => new Neuron(inputSize, activationFn));
    }

    get_layer_length(): number {
        return this.neurons.length;
    }

    get_weights(): Matrix {
        return this.neurons.flatMap(neuron => neuron.weights);
    }

    // Handling Weights;
    set_weights(weights: Matrix[]): void {
        if (weights.length !== this.neurons.length) {
            throw new Error("Weights array length must match the number of neurons.");
        }
        this.neurons.forEach((neuron, index) => neuron.set_weights(weights[index]));
    }

    // Generates random weights to set;
    generate_random_weights(scale: number = 1): Matrix[] {
        return this.neurons.map(neuron => {
            const weights = neuron.weights[0].map(() => (Math.random() * 2 - 1) * scale);
            return [weights];
        });
    }

    // Handling Biases;
    set_biases(biases: number[]): void {
        if (biases.length !== this.neurons.length) {
            throw new Error("Biases array length must match the number of neurons.");
        }
        this.neurons.forEach((neuron, index) => neuron.set_bias(biases[index]));
    }

    // generates random biases to set;
    generate_random_biases(scale: number = 1): number[] {
        return this.neurons.map(() => (Math.random() * 2 - 1) * scale);
    }

    activate(inputs: Matrix): Matrix {
        if (this.activationFn === softmax) {
            const logits: Matrix = this.neurons.map((neuron) => {
                const w = neuron.weights[0];
                let z = neuron.bias;
                for (let i = 0; i < w.length; i++) {
                    z += w[i] * (inputs[i]?.[0] ?? 0);
                }
                neuron.last_z = [[z]];
                return [z];
            });
            const probs = softmax(logits);
            for (let i = 0; i < this.neurons.length; i++) {
                this.neurons[i].last_output = [probs[i]];
            }
            return probs;
        }
        return this.neurons.flatMap((neuron) => neuron.activate(inputs));
    }
}