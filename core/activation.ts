import { type Matrix } from "./matrix"

export function ReLU(matrix: Matrix): Matrix {
    // ReLU (Rectified Linear Unit) activation function: f(x) = max(0, x)
    return matrix.map(row => row.map(value => Math.max(0, value)));
}

export function reluDerivative(preActivation: Matrix): Matrix {
    return preActivation.map(row => row.map(value => (value > 0 ? 1 : 0)));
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

export function sigmoidDerivative(activatedOutput: Matrix): Matrix {
    return activatedOutput.map(row => row.map(a => a * (1 - a)));
}

// formula: f(x) = e^x / e^x while e = 2.718
// used when the ai have to pick the best answer from a set of choices 
export function softmax(matrix: Matrix): Matrix {
    const flat = matrix.map(row => row[0] ?? 0);
    const maxVal = Math.max(...flat);
    const exps = flat.map(v => Math.exp(v - maxVal));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map(e => [e / sum]);
}