#![allow(dead_code)]

use crate::core::activation::{relu, classify_activation, ActivationKind, ActivationFn };
use crate::core::matrix::Matrix;
use crate::core::neuron::Neuron;

pub type Tensor3D = Vec<Matrix>;

pub struct Conv2DLayer {
    pub(crate) filters: Vec<Neuron>,
    pub(crate) in_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) activation_fn: ActivationFn,
    pub(crate) activation_kind: ActivationKind,
    pub(crate) last_input: Option<Tensor3D>,

    pub(crate) last_zs: Tensor3D,
    pub(crate) last_outputs: Tensor3D,
}

impl Conv2DLayer {
    pub fn new(num_of_filters: usize, in_channels: usize, kernel_size: usize, stride: usize, padding: usize, activation_fn: Option<ActivationFn>) -> Result<Self, &'static str> {
        if num_of_filters == 0 || in_channels == 0 || kernel_size == 0 || stride == 0 {
            return Err("filters, channels, kernel size and stride needs to be greater than 0");
        }

        let activate_fn = activation_fn.unwrap_or(relu);
        let activation_kind = classify_activation(activate_fn);
        let patch_size = in_channels * kernel_size * kernel_size;

        let filters = (0..num_of_filters)
            .map(|_| Neuron::new(patch_size, Some(activate_fn)))
            .collect::<Result<Vec<Neuron>, _>>()?;

        return Ok(Self {
            filters,
            in_channels,
            kernel_size,
            stride,
            padding,
            activation_fn: activate_fn,
            activation_kind,
            last_input: None,
            last_zs: Vec::new(),
            last_outputs: Vec::new(),
        })
    }

    pub fn in_channels(&self) -> usize {
        return self.in_channels
    }

    pub fn num_filters(&self) -> usize {
        return self.filters.len()
    }

    fn pad_input(&self, inputs: &Tensor3D) -> Tensor3D {
        if self.padding == 0 {
            return inputs.clone();
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        let padded_h = in_h + 2 * self.padding;
        let padded_w = in_w + 2 * self.padding;

        let mut padded = vec![vec![vec![0.0; padded_w]; padded_h]; self.in_channels];

        for c in 0..self.in_channels {
            for y in 0..in_h {
                for x in 0..in_w {
                    padded[c][y + self.padding][x + self.padding] = inputs[c][y][x];
                }
            }
        }

        return padded
    }

    fn extract_patch(&self, padded: &Tensor3D, start_y: usize, start_x: usize) -> Matrix {
        let mut patch = Vec::with_capacity(self.in_channels * self.kernel_size * self.kernel_size);

        for c in 0..self.in_channels {
            for ky in 0..self.kernel_size {
                for kx in 0..self.kernel_size {
                    patch.push(vec![padded[c][start_y + ky][start_x + kx]]);
                }
            }
        }

        patch
    }

    pub fn activate(&mut self, inputs: &Tensor3D) -> Result<Tensor3D, &'static str> {
        if inputs.len() != self.in_channels || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must has shape like input channels, height, width where the height and width is more than 0");
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        if inputs
            .iter()
            .any(|ch| ch.len() != in_h || ch.iter().any(|row| row.len() != in_w))
        {
            return Err("inputs channels must have matching height and width shapes that are not jagged");
        }

        self.last_input = Some(inputs.clone());

        let padded = self.pad_input(inputs);
        let padded_h = padded[0].len();
        let padded_w = padded[0][0].len();

        if padded_h < self.kernel_size || padded_w < self.kernel_size {
            return Err("padded dimensions shouldnt be smaller than the kernel size");
        }

        let out_h = (padded_h - self.kernel_size) / self.stride + 1;
        let out_w = (padded_w - self.kernel_size) / self.stride + 1;

        let num_filters = self.filters.len();

        let mut zs = vec![vec![vec![0.0; out_w]; out_h]; num_filters];
        let mut output = vec![vec![vec![0.0; out_w]; out_h]; num_filters];

        for oy in 0..out_h {
            for ox in 0..out_w {
                let start_y = oy * self.stride;
                let start_x = ox * self.stride;

                let patch = self.extract_patch(&padded, start_y, start_x);

                for (f_idx, filter) in self.filters.iter_mut().enumerate() {
                    let activated = filter.activate(&patch);
                    zs[f_idx][oy][ox] = filter.last_z[0][0];
                    output[f_idx][oy][ox] = activated[0][0];
                }
            }
        }

        self.last_zs = zs;
        self.last_outputs = output.clone();
        Ok(output)
    }

    pub fn backward(&mut self, d_out: &Tensor3D, learning_rate: f64) -> Result<Tensor3D, &'static str> {
        let input = self
            .last_input
            .as_ref()
            .ok_or("you must activate before calling the backward function")?;

        let padded = self.pad_input(input);
        let in_h = input[0].len();
        let in_w = input[0][0].len();

        let padded_h = padded[0].len();
        let padded_w = padded[0][0].len();

        let num_filters = self.filters.len();
        let out_h = self.last_zs[0].len();
        let out_w = self.last_zs[0][0].len();

        if d_out.len() != num_filters
            || d_out
                .iter()
                .any(|ch| ch.len() != out_h || ch.iter().any(|row| row.len() != out_w))
        {
            return Err("Output Dimensions should match num_filters, out_h, out_w from the last activation");
        }

        let patch_size = self.in_channels * self.kernel_size * self.kernel_size;
        let mut d_padded = vec![vec![vec![0.0; padded_w]; padded_h]; self.in_channels];

        for f_idx in 0..num_filters {
            let filter = &mut self.filters[f_idx];
            let w_row = &mut filter.weights[0];
            let mut d_weights = vec![0.0; patch_size];
            let mut d_bias = 0.0;

            for oy in 0..out_h {
                for ox in 0..out_w {
                    let err_val = d_out[f_idx][oy][ox];
                    let z_val = self.last_zs[f_idx][oy][ox];
                    let a_val = self.last_outputs[f_idx][oy][ox];

                    let derivative = match self.activation_kind {
                        ActivationKind::Relu => {
                            if z_val > 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        ActivationKind::Sigmoid => a_val * (1.0 - a_val),
                        ActivationKind::Softmax | ActivationKind::Linear => 1.0,
                    };

                    let delta = err_val * derivative;
                    if delta == 0.0 {
                        continue;
                    }

                    d_bias += delta;

                    let start_y = oy * self.stride;
                    let start_x = ox * self.stride;
                    let mut w_idx = 0;

                    for c in 0..self.in_channels {
                        for ky in 0..self.kernel_size {
                            for kx in 0..self.kernel_size {
                                let py = start_y + ky;
                                let px = start_x + kx;

                                d_padded[c][py][px] += w_row[w_idx] * delta;
                                d_weights[w_idx] += delta * padded[c][py][px];
                                w_idx += 1;
                            }
                        }
                    }
                }
            }

            filter.bias -= learning_rate * d_bias;

            for (weight, dw) in w_row.iter_mut().zip(d_weights.iter()) {
                *weight -= learning_rate * dw;
            }
        }

        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; self.in_channels];

        for c in 0..self.in_channels {
            for y in 0..in_h {
                for x in 0..in_w {
                    d_input[c][y][x] = d_padded[c][y + self.padding][x + self.padding];
                }
            }
        }

        Ok(d_input)
    }

    pub fn flatten(feature_maps: &Tensor3D) -> Matrix {
        feature_maps
            .iter()
            .flat_map(|f| f.iter().flat_map(|row| row.iter().map(|&val| vec![val])))
            .collect()
    }

    pub fn unflatten(flat_grad: &Matrix, channels: usize, height: usize, width: usize) -> Tensor3D {
        let mut tensor = vec![vec![vec![0.0; width]; height]; channels];
        let mut idx = 0;

        for c in 0..channels {
            for y in 0..height {
                for x in 0..width {
                    tensor[c][y][x] = flat_grad[idx][0];
                    idx += 1;
                }
            }
        }

        return tensor
    }
}
