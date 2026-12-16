#![allow(dead_code)]

pub type Matrix = Vec<Vec<f64>>;

pub fn create_matrix(rows: usize, cols: usize, fill_value: Option<f64>) -> Matrix {
    let value = match fill_value {
        Some(n) => n,
        None => 0.0
    };

    if rows <= 0 || cols <= 0 {
        panic!("Matrix dimensions must be positive numbers.");
    }

    return vec![vec![value; cols]; rows]
}

fn validate_matrix(m: &Matrix) -> (usize, usize) {
    if m.is_empty() || m[0].is_empty() {
        panic!("Matrix cannot be empty.");
    }

    let rows = m.len();
    let cols = m[0].len();

    if m.iter().any(|row| row.len() != cols) {
        panic!("Matrix cannot have jagged rows.");
    }

    return (rows, cols)
}

pub fn multiply_matrix(a: &Matrix, b: &Matrix) -> Matrix {
    let (rows_a, cols_a) = validate_matrix(a);
    let (rows_b, cols_b) = validate_matrix(b);

    if cols_a != rows_b {
        panic!(
            "Incompatible dimensions: Matrix A columns ({}) must match Matrix B rows ({}).",
            cols_a, rows_b
        );
    }

    let mut result = create_matrix(rows_a, cols_b,None);

    for i in 0..rows_a {
        for j in 0..cols_b {
            let mut sum = 0.0;

            for k in 0..cols_a {
                sum += a[i][k] * b[k][j];
            }

            result[i][j] = sum;
        }
    }

    return result;

}