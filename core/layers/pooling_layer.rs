#![allow(dead_code)]
use crate::core::layers::conv2d_layer::Tensor3D;
use crate::core::matrix::Matrix;

pub struct  MaxPool2DLayer {
    pub(crate) pool_size: usize,
    pub(crate) stride: usize,
    pub(crate) last_input_shape: Option<(usize, usize, usize)>,
    pub(crate) last_argmax: Vec<Vec<Vec<(usize, usize)>>>
}

impl MaxPool2DLayer {
    pub fn new(pool_size: usize, stride: usize) -> Result<Self, &'static str> {
        if pool_size == 0 || stride == 0 {
            return Err("pool size and stride should be more than 0");
        }

        return Ok(Self {
            pool_size,
            stride,
            last_input_shape: None,
            last_argmax: Vec::new()
        });

    }

    pub fn pool_size(&self) -> usize {
        return self.pool_size;
    }

    pub fn stride(&self) -> usize {
        return self.stride;
    }

    pub fn output_shape(&self, in_c: usize, in_h: usize, in_w: usize) -> Result<(usize, usize, usize), &'static str> {
        if in_c == 0 || in_h < self.pool_size || in_w < self.pool_size {
            return Err("input dimensions must be at least pool_size and channels should be more than 0");
        }

        let out_h = (in_h - self.pool_size) / self.stride + 1;
        let out_w = (in_w - self.pool_size) / self.stride + 1;

        return Ok(( in_c, out_h, out_w ));
    }

    pub fn forward(&mut self, inputs: &Tensor3D) -> Result<Tensor3D, &'static str> {

        if inputs.is_empty() || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must have the shape of channels, height and width no non-zero dimensions");
        }

        let channels = inputs.len();
        let in_h = inputs[0].len();
        let in_w =inputs[0][0].len();

        if inputs.iter().any(|ch| ch.len() != in_h || ch.iter().any(|row| row.len() != in_w)) {
            return Err("Input channels must have matching non jagged height and. width");
        }

        let (_, out_h, out_w) = self.output_shape(channels, in_h, in_w)?;

        let mut output = vec![vec![vec![0.0; out_w]; out_h]; channels];
        let mut argmax = vec![vec![vec![(0, 0); out_w]; out_h]; channels];

        for c in 0..channels {
            for oy in 0..out_h {
                let start_y = oy * self.stride;

                for ox in 0..out_w {
                    let start_x = ox * self.stride;
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_pos = (start_y, start_x);

                    for ky in 0..self.pool_size {
                        let iy = start_y + ky;

                        for kx in 0..self.pool_size {
                            let ix = start_x + kx;
                            let val = inputs[c][iy][ix];

                            if val > best_val {
                                best_val = val;
                                best_pos = (iy, ix);
                            }

                        }

                    }

                    output[c][oy][ox] = best_val;
                    argmax[c][oy][ox] = best_pos;

                }

            }
        }

        self.last_input_shape = Some((channels, in_h, in_w));
        self.last_argmax = argmax;
        return Ok(output);

    }

    pub fn backward(&self, d_out: &Tensor3D) -> Result<Tensor3D, &'static str> {
        let (channels, in_h, in_w) = self.last_input_shape.ok_or("must call forward before calling backward")?;

        let out_h = self.last_argmax[0].len();
        let out_w = self.last_argmax[0][0].len();

        if d_out.len() != channels || d_out.iter().any(|ch| ch.len() != out_h || ch.iter().any(|row| row.len() != out_w)) {
            return Err("dimensions output should match the output shape from the last forward");
        }

        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; channels];

        for c in 0..channels {
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let (iy, ix) = self.last_argmax[c][oy][ox];
                    d_input[c][iy][ix] += d_out[c][oy][ox];
                }
            }
        }

        return Ok(d_input);

    }

}