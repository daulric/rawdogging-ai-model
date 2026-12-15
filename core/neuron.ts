import { ReLU } from './activation';
import { multiplyMatrix, type Matrix } from './matrix';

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
        const weightedSum = multiplyMatrix(this.weights, inputs);
        const withBias = weightedSum.map((row) => row.map((value) => value + this.bias));
        const output = this.activationFn(withBias);

        this.last_z = withBias;
        this.last_output = output;
        return output;
    }
}