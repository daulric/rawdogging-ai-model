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