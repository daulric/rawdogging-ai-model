#![allow(dead_code)]

use std::ptr;

use wgpu::util::DeviceExt;

use crate::core::activation::{relu, sigmoid, softmax};
use crate::core::gpu::helpers::{
    activation_kind, buffer_bgl_entry, read_buffer_f32, request_gpu_device,
};
use crate::core::gpu::shaders::{GpuParams, SHADER_SRC};
use crate::core::layers::dense_layer::Layer;
use crate::core::matrix::Matrix;
use crate::core::run::{BatchTrainStats, FlatSample};

const WORKGROUP_SIZE: u32 = 256;

pub struct GpuLayer0Trainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    forward_pipeline: wgpu::ComputePipeline,
    update_weights_pipeline: wgpu::ComputePipeline,
    update_biases_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    inputs_buf: wgpu::Buffer,
    za_buf: wgpu::Buffer,
    za_staging_buf: wgpu::Buffer,
    deltas_buf: wgpu::Buffer,
    num_neurons: usize,
    input_size: usize,
    max_batch_size: usize,
    act_kind: u32,
}

impl GpuLayer0Trainer {
    /// Attempts to initialize a `wgpu` GPU trainer for Layer 0. Returns `None` if no suitable GPU is available.
    pub fn try_new(layer0: &Layer, max_batch_size: usize) -> Option<Self> {
        let num_neurons = layer0.neurons.len();
        let input_size = layer0
            .neurons
            .first()
            .and_then(|n| n.weights.first())
            .map(|r| r.len())
            .unwrap_or(0);

        if num_neurons == 0 || input_size == 0 || max_batch_size == 0 {
            return None;
        }

        let (adapter, device, queue) = request_gpu_device("rawdogging-gpu-device")?;
        let limits = adapter.limits();

        let weights_bytes = (num_neurons * input_size * std::mem::size_of::<f32>()) as u64;
        let inputs_bytes = (max_batch_size * input_size * std::mem::size_of::<f32>()) as u64;
        if weights_bytes > limits.max_storage_buffer_binding_size as u64
            || inputs_bytes > limits.max_storage_buffer_binding_size as u64
            || weights_bytes > limits.max_buffer_size
            || inputs_bytes > limits.max_buffer_size
        {
            return None;
        }

        let info = adapter.get_info();
        println!(
            "Using GPU: {} ({:?}) [Layer 0 in f32]",
            info.name, info.backend
        );

        let mut flat_weights = Vec::with_capacity(num_neurons * input_size);
        let mut flat_biases = Vec::with_capacity(num_neurons);
        for neuron in &layer0.neurons {
            for &w in &neuron.weights[0] {
                flat_weights.push(w as f32);
            }
            flat_biases.push(neuron.bias as f32);
        }

        let act_kind = activation_kind(layer0.activation_fn);

        let init_params = GpuParams {
            batch_size: max_batch_size as u32,
            input_size: input_size as u32,
            num_neurons: num_neurons as u32,
            act_kind,
            scaled_lr: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_buf"),
            contents: bytemuck::bytes_of(&init_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weights_buf"),
            contents: bytemuck::cast_slice(&flat_weights),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let biases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("biases_buf"),
            contents: bytemuck::cast_slice(&flat_biases),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let inputs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inputs_buf"),
            size: inputs_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let za_bytes = (max_batch_size * num_neurons * 2 * std::mem::size_of::<f32>()) as u64;
        let za_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("za_buf"),
            size: za_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let za_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("za_staging_buf"),
            size: za_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let deltas_bytes = (max_batch_size * num_neurons * std::mem::size_of::<f32>()) as u64;
        let deltas_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deltas_buf"),
            size: deltas_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("layer0_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layer0_bgl"),
            entries: &[
                buffer_bgl_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layer0_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: biases_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: inputs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: za_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: deltas_buf.as_entire_binding() },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layer0_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let forward_pipeline = make_pipeline("forward_l0_pipeline", "forward_l0");
        let update_weights_pipeline = make_pipeline("update_l0_weights_pipeline", "update_l0_weights");
        let update_biases_pipeline = make_pipeline("update_l0_biases_pipeline", "update_l0_biases");

        Some(Self {
            device,
            queue,
            forward_pipeline,
            update_weights_pipeline,
            update_biases_pipeline,
            bind_group,
            params_buf,
            weights_buf,
            biases_buf,
            inputs_buf,
            za_buf,
            za_staging_buf,
            deltas_buf,
            num_neurons,
            input_size,
            max_batch_size,
            act_kind,
        })
    }

    /// Runs a mini-batch on GPU (Layer 0) + CPU (Layers 1..), returning batch stats.
    pub fn train_minibatch(&self, layers: &mut [Layer], batch: &[FlatSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
        if !learning_rate.is_finite() || learning_rate > 1.0 {
            return Err(
                "Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string(),
            );
        }
        if layers.is_empty() {
            return Err("Layers cant be empty".to_string());
        }
        if batch.is_empty() {
            return Ok(BatchTrainStats {
                total_loss: 0.0,
                sample_count: 0,
                last_output: vec![vec![0.0]],
            });
        }
        if batch.len() > self.max_batch_size {
            return Err(format!(
                "Batch size {} exceeds GPU max_batch_size {}.",
                batch.len(),
                self.max_batch_size
            ));
        }

        let batch_len = batch.len();
        let scaled_lr = learning_rate / batch_len as f64;
        let num_layers = layers.len();
        let use_softmax_ce = ptr::fn_addr_eq(
            layers.last().unwrap().activation_fn,
            softmax as fn(&Matrix) -> Matrix,
        );

        // 1. Pack batch inputs as f32 and upload to GPU
        let mut flat_inputs = Vec::with_capacity(batch_len * self.input_size);
        for sample in batch {
            for &v in &sample.input {
                flat_inputs.push(v as f32);
            }
        }
        self.queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(&flat_inputs));

        let params = GpuParams {
            batch_size: batch_len as u32,
            input_size: self.input_size as u32,
            num_neurons: self.num_neurons as u32,
            act_kind: self.act_kind,
            scaled_lr: scaled_lr as f32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        // 2. Dispatch Layer 0 forward pass on GPU
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("forward_l0_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("forward_l0_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.forward_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.num_neurons as u32, batch_len as u32, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let za_byte_len = (batch_len * self.num_neurons * 2 * std::mem::size_of::<f32>()) as u64;
        let za_raw = read_buffer_f32(
            &self.device,
            &self.queue,
            &self.za_buf,
            &self.za_staging_buf,
            za_byte_len,
            "readback_encoder",
        );

        // 3. Layers 1.. forward + backward on CPU
        let mut total_loss = 0.0;
        let mut last_output: Matrix = vec![vec![0.0]];
        let mut l0_deltas = vec![0.0f32; batch_len * self.num_neurons];

        for (s_idx, sample) in batch.iter().enumerate() {
            let l0_out: Matrix = (0..self.num_neurons)
                .map(|n| vec![za_raw[(s_idx * self.num_neurons + n) * 2 + 1] as f64])
                .collect();

            let mut upper_outputs: Vec<Matrix> = Vec::with_capacity(num_layers - 1);
            for layer_idx in 1..num_layers {
                let prev = if layer_idx == 1 {
                    &l0_out
                } else {
                    &upper_outputs[layer_idx - 2]
                };
                upper_outputs.push(layers[layer_idx].activate(prev));
            }

            let output = if num_layers == 1 {
                &l0_out
            } else {
                upper_outputs.last().expect("There are no activations")
            };
            last_output = output.clone();

            if output.len() != sample.target.len() {
                return Err(format!(
                    "Output length {} does not match target length {}.",
                    output.len(),
                    sample.target.len()
                ));
            }

            let sample_loss = if use_softmax_ce {
                -output
                    .iter()
                    .zip(sample.target.iter())
                    .map(|(row, &t)| t * row[0].max(1e-12).ln())
                    .sum::<f64>()
            } else {
                output
                    .iter()
                    .zip(sample.target.iter())
                    .map(|(row, &t)| (row[0] - t).powi(2))
                    .sum::<f64>()
                    / output.len() as f64
            };
            total_loss += sample_loss;

            let mut error: Matrix = output
                .iter()
                .zip(sample.target.iter())
                .map(|(row, &t)| vec![row[0] - t])
                .collect();

            for layer_index in (1..num_layers).rev() {
                let layer = &mut layers[layer_index];
                let prev_activation = if layer_index == 1 {
                    &l0_out
                } else {
                    &upper_outputs[layer_index - 2]
                };

                let deltas: Vec<f64> = layer
                    .neurons
                    .iter()
                    .enumerate()
                    .map(|(neuron_idx, neuron)| {
                        let err_val = error
                            .get(neuron_idx)
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);
                        let z_val = neuron
                            .last_z
                            .first()
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);
                        let a_val = neuron
                            .last_output
                            .as_ref()
                            .and_then(|m| m.first())
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);

                        let is_softmax =
                            ptr::fn_addr_eq(neuron.activation_fn, softmax as fn(&Matrix) -> Matrix);
                        let is_relu =
                            ptr::fn_addr_eq(neuron.activation_fn, relu as fn(&Matrix) -> Matrix);
                        let is_sigmoid =
                            ptr::fn_addr_eq(neuron.activation_fn, sigmoid as fn(&Matrix) -> Matrix);

                        let deriv = if is_softmax && layer_index == num_layers - 1 {
                            1.0
                        } else if is_relu {
                            if z_val > 0.0 { 1.0 } else { 0.0 }
                        } else if is_sigmoid {
                            a_val * (1.0 - a_val)
                        } else {
                            1.0
                        };

                        err_val * deriv
                    })
                    .collect();

                let next_error: Matrix = (0..prev_activation.len())
                    .map(|prev_neuron_idx| {
                        let sum_for_prev: f64 = layer
                            .neurons
                            .iter()
                            .enumerate()
                            .map(|(neuron_idx, neuron)| {
                                let w = neuron
                                    .weights
                                    .first()
                                    .and_then(|row| row.get(prev_neuron_idx))
                                    .copied()
                                    .unwrap_or(0.0);
                                w * deltas[neuron_idx]
                            })
                            .sum();
                        vec![sum_for_prev]
                    })
                    .collect();

                for (neuron_index, neuron) in layer.neurons.iter_mut().enumerate() {
                    let delta = deltas[neuron_index];
                    if delta == 0.0 {
                        continue;
                    }
                    let sd = scaled_lr * delta;
                    if let Some(weight_row) = neuron.weights.first_mut() {
                        for (weight, row) in weight_row.iter_mut().zip(prev_activation.iter()) {
                            *weight -= sd * row.first().copied().unwrap_or(0.0);
                        }
                    }
                    neuron.bias -= sd;
                }

                error = next_error;
            }

            for n in 0..self.num_neurons {
                let err_val = error.get(n).and_then(|r| r.first()).copied().unwrap_or(0.0);
                let z_val = za_raw[(s_idx * self.num_neurons + n) * 2] as f64;
                let a_val = za_raw[(s_idx * self.num_neurons + n) * 2 + 1] as f64;
                let deriv = if self.act_kind == 0 {
                    if z_val > 0.0 { 1.0 } else { 0.0 }
                } else if self.act_kind == 1 {
                    a_val * (1.0 - a_val)
                } else {
                    1.0
                };
                l0_deltas[s_idx * self.num_neurons + n] = (err_val * deriv) as f32;
            }
        }

        // 4. Upload Layer 0 deltas and update Layer 0 weights + biases on GPU
        self.queue
            .write_buffer(&self.deltas_buf, 0, bytemuck::cast_slice(&l0_deltas));

        let mut update_encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("update_l0_encoder"),
            });
        {
            let mut pass = update_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("update_l0_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.update_weights_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                (self.input_size as u32).div_ceil(WORKGROUP_SIZE),
                self.num_neurons as u32,
                1,
            );

            pass.set_pipeline(&self.update_biases_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups((self.num_neurons as u32).div_ceil(64), 1, 1);
        }
        self.queue.submit(Some(update_encoder.finish()));

        Ok(BatchTrainStats {
            total_loss,
            sample_count: batch_len,
            last_output,
        })
    }

    /// Copies the trained `f32` Layer 0 weights and biases from GPU back into `layer0` (`f64`).
    pub fn sync_weights_to_layer(&self, layer0: &mut Layer) {
        let weights_byte_len =
            (self.num_neurons * self.input_size * std::mem::size_of::<f32>()) as u64;
        let weights_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weights_sync_staging"),
            size: weights_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flat_weights = read_buffer_f32(
            &self.device,
            &self.queue,
            &self.weights_buf,
            &weights_staging,
            weights_byte_len,
            "weights_sync_encoder",
        );

        let biases_byte_len = (self.num_neurons * std::mem::size_of::<f32>()) as u64;
        let biases_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("biases_sync_staging"),
            size: biases_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flat_biases = read_buffer_f32(
            &self.device,
            &self.queue,
            &self.biases_buf,
            &biases_staging,
            biases_byte_len,
            "biases_sync_encoder",
        );

        for (n, neuron) in layer0.neurons.iter_mut().enumerate() {
            let base = n * self.input_size;
            if let Some(w_row) = neuron.weights.first_mut() {
                for (i, w) in w_row.iter_mut().enumerate() {
                    *w = flat_weights[base + i] as f64;
                }
            }
            neuron.bias = flat_biases[n] as f64;
        }
    }
}
