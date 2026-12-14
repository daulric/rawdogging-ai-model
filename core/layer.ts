import { Neuron, type ActivationFn } from './neuron';
import { type Matrix } from './matrix';

export class Layer {
    neurons: Neuron[];

    constructor(num_of_neurons: number, inputSize: number, activationFn?: ActivationFn) {
        if (num_of_neurons <= 0 || inputSize <= 0) {
            throw new Error("Number of neurons and input size must be greater than 0.");
        }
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
        return this.neurons.flatMap((neuron) => neuron.activate(inputs));
    }
}