import { type Matrix } from "./matrix"

export function ReLU(matrix: Matrix): Matrix {
    // ReLU (Rectified Linear Unit) activation function: f(x) = max(0, x)
    return matrix.map(row => row.map(value => Math.max(0, value)));
}

export function sigmoid(matrix: Matrix): Matrix {
    // Sigmoid activation function: f(x) = 1 / (1 + e^(-x))
    // converts to a value between 0 and 1, useful for binary classification
    return matrix.map((row) =>
        row.map((value) => {
            if (value >= 0) {
                return 1 / (1 + Math.exp(-value));
            }
            const expVal = Math.exp(value);
            return expVal / (1 + expVal);
        })
    );
}