#![allow(dead_code)]
use crate::core::layers::convolutional_layer::Tensor3D;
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

pub struct GlobalAvgPool2D {
    pub(crate) last_input_shape: Option<(usize, usize, usize)>
}

impl GlobalAvgPool2D {
    pub fn new() -> Self {
        return Self { last_input_shape: None };
    }

    pub fn forward(&mut self, inputs: &Tensor3D) -> Result<Matrix, &'static str> {
        if inputs.is_empty() || inputs[0].is_empty() || inputs[0][0].is_empty() {
            return Err("Inputs must have a shape in channels, height and width");
        }

        let channels = inputs.len();
        let in_h = inputs[0].len();
        let in_w = inputs[0][0].len();

        if inputs.iter().any(|ch| ch.len() != in_h || ch.iter().any(|row| row.len() != in_w)) {
            return Err("Input channels must have matching non jagged height and width");
        }

        let inv_area = 1.0 / (in_h * in_w) as f64;
        let mut out = Vec::with_capacity(channels);

        for c in 0..channels {
            let mut sum = 0.0;

            for y in 0..in_h {
                for x in 0..in_w {
                    sum += inputs[c][y][x];
                }
            }

            out.push(vec![sum * inv_area]);
        }

        self.last_input_shape = Some((channels, in_h, in_w));
        return Ok(out);

    }

    pub fn backward(&self, d_out: &Matrix) -> Result<Tensor3D, &'static str> {
        let (channels, in_h, in_w) = self.last_input_shape.ok_or("must call forward before calling backward")?;

        if d_out.len() != channels || d_out.iter().any(|row| row.is_empty()) {
            return Err("Dimension output shape must match channels from last forward pass");
        }

        let inv_area = 1.0 / (in_h * in_w) as f64;
        let mut d_input = vec![vec![vec![0.0; in_w]; in_h]; channels];

        for c in 0..channels {
            let shared_grad = d_out[c][0] * inv_area;

            for y in 0..in_h {
                for x in 0..in_w {
                    d_input[c][y][x] = shared_grad;
                }
            }
        }

        return Ok(d_input);
    }
}

impl Default for GlobalAvgPool2D {
    fn default() -> Self {
        return Self::new();
    }
}

// tests
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_pool_forward_and_backward_non_overlapping() {
        let input: Tensor3D = vec![vec![
            vec![1.0, 3.0, 2.0, 0.0],
            vec![4.0, 2.0, 1.0, 5.0],
            vec![0.0, 6.0, 3.0, 2.0],
            vec![1.0, 2.0, 9.0, 4.0],
        ]];

        let mut pool = MaxPool2DLayer::new(2,2).unwrap();
        let out = pool.forward(&input).unwrap();
        assert_eq!(out, vec![vec![vec![4.0, 5.0], vec![6.0, 9.0]]]);

        let d_out: Tensor3D = vec![vec![vec![10.0, 20.0], vec![30.0, 40.0]]];
        let d_in = pool.backward(&d_out).unwrap();

        assert_eq!(
            d_in,
            vec![vec![
                vec![0.0, 0.0, 0.0, 0.0],
                vec![10.0, 0.0, 0.0, 20.0],
                vec![0.0, 30.0, 0.0, 0.0],
                vec![0.0, 0.0, 40.0, 0.0],
            ]]
        );

    }

        #[test]
    fn max_pool_backward_accumulates_when_overlapping() {
        let input: Tensor3D = vec![vec![
            vec![1.0, 5.0, 2.0],
            vec![0.0, 3.0, 1.0],
            vec![2.0, 4.0, 0.0],
        ]];

        let mut pool = MaxPool2DLayer::new(2, 1).unwrap();
        let out = pool.forward(&input).unwrap();
        // Both top windows pick (0, 1) = 5.0; both bottom windows pick (2, 1) = 4.0
        assert_eq!(out, vec![vec![vec![5.0, 5.0], vec![4.0, 4.0]]]);

        let d_out: Tensor3D = vec![vec![vec![1.0, 2.0], vec![3.0, 4.0]]];
        let d_in = pool.backward(&d_out).unwrap();
        assert_eq!(d_in[0][0][1], 3.0); // 1.0 + 2.0
        assert_eq!(d_in[0][2][1], 7.0); // 3.0 + 4.0
    }

    #[test]
    fn global_avg_pool_forward_and_backward() {
        let input: Tensor3D = vec![
            vec![vec![1.0, 3.0], vec![5.0, 7.0]],   // mean = 4.0
            vec![vec![2.0, 2.0], vec![6.0, 6.0]],   // mean = 4.0
        ];

        let mut gap = GlobalAvgPool2D::new();
        let out = gap.forward(&input).unwrap();
        assert_eq!(out, vec![vec![4.0], vec![4.0]]);

        let d_out: Matrix = vec![vec![8.0], vec![-4.0]];
        let d_in = gap.backward(&d_out).unwrap();
        assert_eq!(d_in[0], vec![vec![2.0, 2.0], vec![2.0, 2.0]]);
        assert_eq!(d_in[1], vec![vec![-1.0, -1.0], vec![-1.0, -1.0]]);
    }

}