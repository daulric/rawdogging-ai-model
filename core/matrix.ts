export type Matrix = number[][];

export function createMatrix(rows: number, cols: number, fillValue: number = 0): Matrix {
    if (rows <= 0 || cols <= 0) {
        throw new Error("Matrix dimensions must be positive numbers.");
    }
    return Array.from({ length: rows }, () => Array(cols).fill(fillValue));
}

export function multiplyMatrix(a: Matrix, b: Matrix): Matrix {
    if (a.length === 0 || a[0].length === 0 || b.length === 0 || b[0].length === 0) {
        throw new Error("Cannot multiply empty matrices.");
    }
    if (a[0].length !== b.length) {
        throw new Error("Incompatible matrix dimensions for multiplication.");
    }

    const result = createMatrix(a.length, b[0].length, 0);

    for (let i = 0; i < a.length; i++) {
        for (let k = 0; k < b.length; k++) {
            const aVal = a[i][k];
            for (let j = 0; j < b[0].length; j++) {
                result[i][j] += aVal * b[k][j];
            }
        }
    }

    return result;
}

export function transposeMatrix(matrix: Matrix): Matrix {
    if (matrix.length === 0 || matrix[0].length === 0) {
        throw new Error("Cannot transpose an empty matrix.");
    }

    const rows = matrix.length;
    const cols = matrix[0].length;
    const transposed = createMatrix(cols, rows, 0);

    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
            transposed[j][i] = matrix[i][j];
        }
    }

    return transposed;
}

export function generateRandomMatrix(rows: number, cols: number, scale: number = 1): Matrix {
    if (rows <= 0 || cols <= 0) {
        throw new Error("Matrix dimensions must be positive numbers.");
    }
    return Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
    );
}