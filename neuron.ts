import { multiplyMatrix, type Matrix } from './matrix'

export class Neuron {
    weights: Matrix;
    bias: number;

    constructor(size: number) {
        // Initialize weights and bias with random values
        this.weights = Array.from({ length: 1 }, () => Array(size).fill(Math.random()));
        this.bias = Math.random();
    }

    activate(inputs: Matrix): Matrix {
        const weightedSum = multiplyMatrix(this.weights, inputs);
        return weightedSum.map(row => row.map(value => value + this.bias));
    }
}