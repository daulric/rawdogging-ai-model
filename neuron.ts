import { ReLU } from './activation';
import { multiplyMatrix, type Matrix } from './matrix'

export class Neuron {
    weights: Matrix;
    bias: number;

    constructor(size: number) {
        if (size <= 0) {
            throw new Error("Neuron input size must be greater than 0.");
        }
        const scale = 1 / Math.sqrt(size);
        this.weights = [
            Array.from({ length: size }, () => (Math.random() * 2 - 1) * scale),
        ];
        this.bias = 0;
    }

    activate(inputs: Matrix): Matrix {
        const weightedSum = multiplyMatrix(this.weights, inputs);
        const withBias = weightedSum.map((row) => row.map((value) => value + this.bias));
        return ReLU(withBias);
    }
}