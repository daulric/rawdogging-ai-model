import { ReLU } from './activation';
import { type Matrix } from './matrix';

export type ActivationFn = (matrix: Matrix) => Matrix;

export class Neuron {
    weights: Matrix;
    bias: number;
    activationFn: ActivationFn;
    last_z: Matrix = [[0]];
    last_output: Matrix = [[0]];

    constructor(size: number, activationFn: ActivationFn = ReLU) {
        if (size <= 0) {
            throw new Error("Neuron input size must be greater than 0.");
        }
        const scale = 1 / Math.sqrt(size);
        this.weights = [
            Array.from({ length: size }, () => (Math.random() * 2 - 1) * scale),
        ];

        this.bias = 0;
        this.activationFn = activationFn;
    }

    set_bias(bias: number): void {
        this.bias = bias;
    }

    // If you want to set the weights manually, you can use this method
    set_weights(weights: Matrix): void {
        if (weights.length !== 1 || weights[0].length !== this.weights[0].length) {
            throw new Error("Weights matrix must be of shape [1, inputSize].");
        }
        this.weights = weights;
    }

    activate(inputs: Matrix): Matrix {
        const w = this.weights[0];
        let z = this.bias;
        for (let i = 0; i < w.length; i++) {
            z += w[i] * (inputs[i]?.[0] ?? 0);
        }

        this.last_z = [[z]];
        const output = this.activationFn(this.last_z);
        this.last_output = output;
        return output;
    }
}