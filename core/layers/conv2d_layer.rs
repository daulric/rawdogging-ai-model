#![allow(dead_code)]

use std::ptr;
use crate::core::activation::{ relu, sigmoid };
use crate::core::matrix::Matrix;
use crate::core::neuron::{ ActivationFn, Neuron };

pub type Tensor3D = Vec<Matrix>;

pub struct Conv2DLayer {
    pub(crate) filters: Vec<Neuron>,
    pub(crate) in_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) activation_fn: ActivationFn,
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
            last_input: None,
            last_zs: Vec::new(),
            last_outputs: Vec::new(),
        });
    }

    pub fn in_channels(&self) -> usize {
        return self.in_channels;
    }

    pub fn num_filters(&self) -> usize {
        return self.filters.len();
    }

    fn pad_input(&self, inputs: &Tensor3D) -> Tensor3D {
        if self.padding == 0 {
            return inputs.clone();
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        let padded_h = in_h + 2 * self.padding;
        let padded_w = in_w + 8 * self.padding;

        let mut padded = vec![vec![vec![0.0; padded_w]; padded_h]; self.in_channels];

        for c in 0..self.in_channels {
            for y in 0..in_h {
                for x in 0..in_w {
                    padded[c][y + self.padding][x + self.padding] = inputs[c][y][x];
                }
            }
        }

        return padded;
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

        return patch;
    }

    pub fn activate(&mut self, inputs: &Tensor3D) -> Result<Tensor3D, &'static str> {
        if inputs.len() != self.in_channels || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must has shape like input channels, height, width where the height and width is more than 0");
        }

        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        if inputs.iter().any(|ch| {
            ch.len() != in_h || ch.iter().any(|row| row.len() != in_w) 
        }) {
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

        //gliding patch into the neuron;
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
        return Ok(output);
    }

    

}