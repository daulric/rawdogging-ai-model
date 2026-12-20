#![allow(dead_code)]
use crate::core::matrix::Matrix;

pub fn relu_raw(value: f64) -> f64 {
    return value.max(0.0);
}

pub fn sigmoid_raw(value: f64) -> f64 {
    if value >= 0.0 {
        return 1.0 / ( 1.0 + (-value).exp() );
    }

    let exp_value = (value).exp();
    return exp_value / (1.0 + exp_value);
}

pub fn relu(matrix: &Matrix) -> Matrix {
    return matrix.iter()
        .map(|row| row.iter().map(|&value| relu_raw(value)).collect())
        .collect();
}

pub fn relu_derivative(pre_activation: &Matrix) -> Matrix {
    return pre_activation.iter()
        .map(|row| row.iter().map(|&value| if value > 0.0 { 1.0 } else { 0.0 }).collect())
        .collect()
}

pub fn sigmoid(matrix: &Matrix) -> Matrix {
    return matrix.iter()
        .map( 
            |row| row.iter()
                .map(
                    |&value| 
                    if value >= 0.0 { return 1.0 / (1.0 + (-value).exp()) }
                    else {
                        let exp_value = (value).exp();
                        return exp_value / ( 1.0 + exp_value ) 
                    }
                )
                .collect()
        )
        .collect();
}
pub fn sigmoid_derivative(activated_output: &Matrix) -> Matrix {
    return activated_output.iter()
        .map(|row| row.iter().map(|&a| a * (1.0 - a)).collect() )
        .collect()
}

// f(x) = e^x while e = 2.718
pub fn softmax(matrix: &Matrix) -> Matrix {
    let flat: Vec<f64> = matrix.iter()
        .map(|row| row.get(0).copied().unwrap_or(0.0) )
        .collect();

    let max_val = flat.iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let exps: Vec<f64> = flat.iter().map(|&value| (value - max_val).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let safe_sum: f64 = if sum_exp <= 0.0 { 1.0 } else { sum_exp };
    return exps.iter().map(|&e| vec![e / safe_sum]).collect();
}