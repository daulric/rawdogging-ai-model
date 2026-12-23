#![allow(dead_code)]
use crate::core::matrix::Matrix;

pub type ActivationFn = fn(matrix: &Matrix) -> Matrix;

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
    let flat: Vec<f64> = matrix.iter().flat_map(|row| row.iter().copied()).collect();

    if flat.is_empty() {
        return matrix.iter().map(|row| vec![0.0; row.len()]).collect();
    }

    let max_val = flat.iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let exps: Vec<f64> = flat.iter().map(|&value| (value - max_val).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let safe_sum: f64 = if sum_exp <= 0.0 { 1.0 } else { sum_exp };
    let mut probabilities = exps.into_iter().map(|e| e / safe_sum);
    matrix
        .iter()
        .map(|row| (0..row.len()).map(|_| probabilities.next().unwrap()).collect())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActivationKind {
    Relu,
    Sigmoid,
    Softmax,
    Linear,
}

pub(crate) fn classify_activation(activation_fn: ActivationFn) -> ActivationKind {
    if std::ptr::fn_addr_eq(activation_fn, softmax as ActivationFn) {
        return ActivationKind::Softmax;
    }

    let probe = vec![vec![-2.0_f64], vec![0.0_f64], vec![2.0_f64]];
    let out = activation_fn(&probe);
    if out.len() == 3 && out[0][0] == 0.0 && out[1][0] == 0.0 && (out[2][0] - 2.0).abs() < 1e-9 {
        return ActivationKind::Relu;
    }
    if out.len() == 3
        && out[0][0] > 0.0
        && out[0][0] < 0.2
        && (out[1][0] - 0.5).abs() < 1e-9
        && out[2][0] > 0.8
        && out[2][0] < 1.0
    {
        return ActivationKind::Sigmoid;
    }

    let softmax_probe = vec![vec![1.0_f64], vec![2.0_f64], vec![3.0_f64]];
    let expected = softmax(&softmax_probe);
    let candidate = activation_fn(&softmax_probe);
    if expected.len() == candidate.len()
        && expected.iter().zip(candidate.iter()).all(|(a, b)| {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-9)
        })
    {
        return ActivationKind::Softmax;
    }

    return ActivationKind::Linear
}
