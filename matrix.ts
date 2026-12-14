export type Matrix = number[][];

export function multiplyMatrix(a: Matrix, b: Matrix): Matrix {
    if (a[0].length !== 0 && b.length !== 0 && a[0].length !== b.length) {
        throw new Error("Incompatible matrix dimensions for multiplication.");
    }

    const result: Matrix = Array.from({ length: a.length }, () => Array(b[0].length).fill(0));

    for (let i = 0; i < a.length; i++) {
        for (let j = 0; j < b[0].length; j++) {
            for (let k = 0; k < b.length; k++) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    return result;
}

export function createMatrix(rows: number, cols: number, fillValue: number = 0): Matrix {
    return Array.from({ length: rows }, () => Array(cols).fill(fillValue));
}

export function transposeMatrix(matrix: Matrix): Matrix {
    const rows = matrix.length;
    const cols = matrix[0].length;
    const transposed: Matrix = createMatrix(cols, rows);

    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
            transposed[j][i] = matrix[i][j];
        }
    }

    return transposed;
}