#![allow(dead_code)]
use std::ptr;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::core::activation::{relu, sigmoid, softmax};
use crate::core::layer::Layer;
use crate::core::layers::conv2d_layer::{Conv2DLayer, Tensor3D};
use crate::core::matrix::Matrix;
use crate::core::run::{BatchTrainStats, FlatSample, ImageSample};

const WORKGROUP_SIZE: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuParams {
    batch_size: u32,
    input_size: u32,
    num_neurons: u32,
    act_kind: u32, // 0 = relu, 1 = sigmoid, 2 = linear/softmax
    scaled_lr: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const SHADER_SRC: &str = r#"
struct Params {
    batch_size: u32,
    input_size: u32,
    num_neurons: u32,
    act_kind: u32,
    scaled_lr: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> biases: array<f32>;
@group(0) @binding(3) var<storage, read> inputs: array<f32>;
@group(0) @binding(4) var<storage, read_write> za_out: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> deltas: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn forward_l0(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let neuron_idx = wg_id.x;
    let sample_idx = wg_id.y;
    let lid = local_id.x;

    if (neuron_idx >= params.num_neurons || sample_idx >= params.batch_size) {
        return;
    }

    let w_base = neuron_idx * params.input_size;
    let x_base = sample_idx * params.input_size;

    var partial: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= params.input_size) {
            break;
        }
        partial = partial + weights[w_base + i] * inputs[x_base + i];
        i = i + 256u;
    }
    sdata[lid] = partial;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            sdata[lid] = sdata[lid] + sdata[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid == 0u) {
        let z = biases[neuron_idx] + sdata[0];
        var a: f32 = z;
        if (params.act_kind == 0u) {
            a = max(z, 0.0);
        } else if (params.act_kind == 1u) {
            a = 1.0 / (1.0 + exp(-z));
        }
        za_out[sample_idx * params.num_neurons + neuron_idx] = vec2<f32>(z, a);
    }
}

@compute @workgroup_size(256, 1, 1)
fn update_l0_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let input_idx = gid.x;
    let neuron_idx = gid.y;

    if (input_idx >= params.input_size || neuron_idx >= params.num_neurons) {
        return;
    }

    var grad: f32 = 0.0;
    for (var s: u32 = 0u; s < params.batch_size; s = s + 1u) {
        let d = deltas[s * params.num_neurons + neuron_idx];
        if (d != 0.0) {
            grad = grad + d * inputs[s * params.input_size + input_idx];
        }
    }

    if (grad != 0.0) {
        let idx = neuron_idx * params.input_size + input_idx;
        weights[idx] = weights[idx] - params.scaled_lr * grad;
    }
}

@compute @workgroup_size(64, 1, 1)
fn update_l0_biases(@builtin(global_invocation_id) gid: vec3<u32>) {
    let neuron_idx = gid.x;
    if (neuron_idx >= params.num_neurons) {
        return;
    }

    var bias_grad: f32 = 0.0;
    for (var s: u32 = 0u; s < params.batch_size; s = s + 1u) {
        bias_grad = bias_grad + deltas[s * params.num_neurons + neuron_idx];
    }

    if (bias_grad != 0.0) {
        biases[neuron_idx] = biases[neuron_idx] - params.scaled_lr * bias_grad;
    }
}
"#;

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

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;

        let weights_bytes = (num_neurons * input_size * std::mem::size_of::<f32>()) as u64;
        let inputs_bytes = (max_batch_size * input_size * std::mem::size_of::<f32>()) as u64;
        let limits = adapter.limits();
        if weights_bytes > limits.max_storage_buffer_binding_size as u64
            || inputs_bytes > limits.max_storage_buffer_binding_size as u64
            || weights_bytes > limits.max_buffer_size
            || inputs_bytes > limits.max_buffer_size
        {
            return None;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rawdogging-gpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: Default::default(),
        }))
        .ok()?;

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

        let act_kind = if ptr::fn_addr_eq(layer0.activation_fn, relu as fn(&Matrix) -> Matrix) {
            0
        } else if ptr::fn_addr_eq(layer0.activation_fn, sigmoid as fn(&Matrix) -> Matrix) {
            1
        } else {
            2
        };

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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });

        let biases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("biases_buf"),
            contents: bytemuck::cast_slice(&flat_biases),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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

        let forward_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("forward_l0_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("forward_l0"),
            compilation_options: Default::default(),
            cache: None,
        });

        let update_weights_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("update_l0_weights_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("update_l0_weights"),
            compilation_options: Default::default(),
            cache: None,
        });

        let update_biases_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("update_l0_biases_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("update_l0_biases"),
            compilation_options: Default::default(),
            cache: None,
        });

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

    fn read_buffer_f32(&self, src: &wgpu::Buffer, staging: &wgpu::Buffer, byte_len: u64) -> Vec<f32> {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(src, 0, staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok().and_then(|r| r.ok()).expect("GPU buffer map failed");

        let data = slice.get_mapped_range().expect("Failed to map GPU buffer range");
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    /// Runs a mini-batch on GPU (Layer 0) + CPU (Layers 1..), returning batch stats.
    pub fn train_minibatch(&self, layers: &mut [Layer], batch: &[FlatSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
        if !learning_rate.is_finite() || learning_rate > 1.0 {
            return Err("Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string());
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
        self.queue.write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(&flat_inputs));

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
        self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        // 2. Dispatch Layer 0 forward pass on GPU
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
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
        let za_raw = self.read_buffer_f32(&self.za_buf, &self.za_staging_buf, za_byte_len);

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
                        let err_val = error.get(neuron_idx).and_then(|r| r.first()).copied().unwrap_or(0.0);
                        let z_val = neuron.last_z.first().and_then(|r| r.first()).copied().unwrap_or(0.0);
                        let a_val = neuron
                            .last_output
                            .as_ref()
                            .and_then(|m| m.first())
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);

                        let is_softmax = ptr::fn_addr_eq(neuron.activation_fn, softmax as fn(&Matrix) -> Matrix);
                        let is_relu = ptr::fn_addr_eq(neuron.activation_fn, relu as fn(&Matrix) -> Matrix);
                        let is_sigmoid = ptr::fn_addr_eq(neuron.activation_fn, sigmoid as fn(&Matrix) -> Matrix);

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
        self.queue.write_buffer(&self.deltas_buf, 0, bytemuck::cast_slice(&l0_deltas));

        let mut update_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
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
        let weights_byte_len = (self.num_neurons * self.input_size * std::mem::size_of::<f32>()) as u64;
        let weights_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weights_sync_staging"),
            size: weights_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flat_weights = self.read_buffer_f32(&self.weights_buf, &weights_staging, weights_byte_len);

        let biases_byte_len = (self.num_neurons * std::mem::size_of::<f32>()) as u64;
        let biases_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("biases_sync_staging"),
            size: biases_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flat_biases = self.read_buffer_f32(&self.biases_buf, &biases_staging, biases_byte_len);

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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ConvGpuParams {
    batch_size: u32,
    in_c: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    kernel_size: u32,
    stride: u32,
    padding: u32,
    act_kind: u32,
    scaled_lr: f32,
}

const CONV_SHADER_SRC: &str = r#"
struct ConvParams {
    batch_size: u32,
    in_c: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    kernel_size: u32,
    stride: u32,
    padding: u32,
    act_kind: u32,
    scaled_lr: f32,
};

@group(0) @binding(0) var<uniform> params: ConvParams;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> biases: array<f32>;
@group(0) @binding(3) var<storage, read> input_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> z_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> a_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta_buf: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad_out_buf: array<f32>;
@group(0) @binding(8) var<storage, read_write> grad_in_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn conv2d_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let bf = gid.z;

    if (ox >= params.out_w || oy >= params.out_h || bf >= params.batch_size * params.out_c) {
        return;
    }

    let b = bf / params.out_c;
    let f = bf % params.out_c;
    let patch_size = params.in_c * params.kernel_size * params.kernel_size;
    let w_base = f * patch_size;

    var sum: f32 = biases[f];
    for (var c: u32 = 0u; c < params.in_c; c = c + 1u) {
        let in_base = (b * params.in_c + c) * params.in_h * params.in_w;
        for (var ky: u32 = 0u; ky < params.kernel_size; ky = ky + 1u) {
            let iy = i32(oy * params.stride + ky) - i32(params.padding);
            if (iy < 0 || iy >= i32(params.in_h)) {
                continue;
            }
            for (var kx: u32 = 0u; kx < params.kernel_size; kx = kx + 1u) {
                let ix = i32(ox * params.stride + kx) - i32(params.padding);
                if (ix < 0 || ix >= i32(params.in_w)) {
                    continue;
                }
                let w_idx = w_base + (c * params.kernel_size + ky) * params.kernel_size + kx;
                let in_idx = in_base + u32(iy) * params.in_w + u32(ix);
                sum = sum + weights[w_idx] * input_buf[in_idx];
            }
        }
    }

    var a: f32 = sum;
    if (params.act_kind == 0u) {
        a = max(sum, 0.0);
    } else if (params.act_kind == 1u) {
        a = 1.0 / (1.0 + exp(-sum));
    }

    let out_idx = ((b * params.out_c + f) * params.out_h + oy) * params.out_w + ox;
    z_buf[out_idx] = sum;
    a_buf[out_idx] = a;
}

@compute @workgroup_size(64, 1, 1)
fn conv2d_compute_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.out_c * params.out_h * params.out_w;
    if (idx >= total) {
        return;
    }

    let err_val = grad_out_buf[idx];
    let z_val = z_buf[idx];
    let a_val = a_buf[idx];

    var deriv: f32 = 1.0;
    if (params.act_kind == 0u) {
        if (z_val > 0.0) {
            deriv = 1.0;
        } else {
            deriv = 0.0;
        }
    } else if (params.act_kind == 1u) {
        deriv = a_val * (1.0 - a_val);
    }

    delta_buf[idx] = err_val * deriv;
}

@compute @workgroup_size(8, 8, 1)
fn conv2d_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let bc = gid.z;

    if (ix >= params.in_w || iy >= params.in_h || bc >= params.batch_size * params.in_c) {
        return;
    }

    let b = bc / params.in_c;
    let c = bc % params.in_c;
    let patch_size = params.in_c * params.kernel_size * params.kernel_size;

    var sum: f32 = 0.0;
    for (var f: u32 = 0u; f < params.out_c; f = f + 1u) {
        let w_base = f * patch_size + c * params.kernel_size * params.kernel_size;
        let d_base = (b * params.out_c + f) * params.out_h * params.out_w;
        for (var ky: u32 = 0u; ky < params.kernel_size; ky = ky + 1u) {
            let py = i32(iy) + i32(params.padding) - i32(ky);
            if (py < 0 || (u32(py) % params.stride) != 0u) {
                continue;
            }
            let oy = u32(py) / params.stride;
            if (oy >= params.out_h) {
                continue;
            }
            for (var kx: u32 = 0u; kx < params.kernel_size; kx = kx + 1u) {
                let px = i32(ix) + i32(params.padding) - i32(kx);
                if (px < 0 || (u32(px) % params.stride) != 0u) {
                    continue;
                }
                let ox = u32(px) / params.stride;
                if (ox >= params.out_w) {
                    continue;
                }
                let w_idx = w_base + ky * params.kernel_size + kx;
                let d_idx = d_base + oy * params.out_w + ox;
                sum = sum + weights[w_idx] * delta_buf[d_idx];
            }
        }
    }

    let in_idx = ((b * params.in_c + c) * params.in_h + iy) * params.in_w + ix;
    grad_in_buf[in_idx] = sum;
}

@compute @workgroup_size(64, 1, 1)
fn conv2d_update_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w_local = gid.x;
    let f = gid.y;
    let patch_size = params.in_c * params.kernel_size * params.kernel_size;

    if (w_local >= patch_size || f >= params.out_c) {
        return;
    }

    let c = w_local / (params.kernel_size * params.kernel_size);
    let rem = w_local % (params.kernel_size * params.kernel_size);
    let ky = rem / params.kernel_size;
    let kx = rem % params.kernel_size;

    var grad: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batch_size; b = b + 1u) {
        let in_base = (b * params.in_c + c) * params.in_h * params.in_w;
        let d_base = (b * params.out_c + f) * params.out_h * params.out_w;
        for (var oy: u32 = 0u; oy < params.out_h; oy = oy + 1u) {
            let iy = i32(oy * params.stride + ky) - i32(params.padding);
            if (iy < 0 || iy >= i32(params.in_h)) {
                continue;
            }
            for (var ox: u32 = 0u; ox < params.out_w; ox = ox + 1u) {
                let ix = i32(ox * params.stride + kx) - i32(params.padding);
                if (ix < 0 || ix >= i32(params.in_w)) {
                    continue;
                }
                let d = delta_buf[d_base + oy * params.out_w + ox];
                if (d != 0.0) {
                    grad = grad + d * input_buf[in_base + u32(iy) * params.in_w + u32(ix)];
                }
            }
        }
    }

    if (grad != 0.0) {
        let w_idx = f * patch_size + w_local;
        weights[w_idx] = weights[w_idx] - params.scaled_lr * grad;
    }
}

@compute @workgroup_size(64, 1, 1)
fn conv2d_update_biases(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.out_c) {
        return;
    }

    var grad: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batch_size; b = b + 1u) {
        let d_base = (b * params.out_c + f) * params.out_h * params.out_w;
        for (var oy: u32 = 0u; oy < params.out_h; oy = oy + 1u) {
            for (var ox: u32 = 0u; ox < params.out_w; ox = ox + 1u) {
                grad = grad + delta_buf[d_base + oy * params.out_w + ox];
            }
        }
    }

    if (grad != 0.0) {
        biases[f] = biases[f] - params.scaled_lr * grad;
    }
}
"#;

struct GpuConvLayerState {
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    act_kind: u32,
    patch_size: usize,
    params_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    z_buf: wgpu::Buffer,
    a_buf: wgpu::Buffer,
    delta_buf: wgpu::Buffer,
    grad_out_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

pub struct GpuCnnTrainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    forward_pipeline: wgpu::ComputePipeline,
    compute_delta_pipeline: wgpu::ComputePipeline,
    backward_input_pipeline: wgpu::ComputePipeline,
    update_weights_pipeline: wgpu::ComputePipeline,
    update_biases_pipeline: wgpu::ComputePipeline,
    inputs_buf: wgpu::Buffer,
    readback_staging_buf: wgpu::Buffer,
    layers: Vec<GpuConvLayerState>,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    flat_size: usize,
    max_batch_size: usize,
}

impl GpuCnnTrainer {
    /// Attempts to initialize a `wgpu` GPU trainer for all `Conv2DLayer`s.
    /// Returns `None` if no suitable GPU is available or shapes are invalid.
    pub fn try_new(
        conv_layers: &[Conv2DLayer],
        in_c: usize,
        in_h: usize,
        in_w: usize,
        max_batch_size: usize,
    ) -> Option<Self> {
        if conv_layers.is_empty() || in_c == 0 || in_h == 0 || in_w == 0 || max_batch_size == 0 {
            return None;
        }

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rawdogging-cnn-gpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: Default::default(),
        }))
        .ok()?;

        let info = adapter.get_info();
        println!(
            "Using GPU for Conv2D: {} ({:?}) [Conv2D layers in f32]",
            info.name, info.backend
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("conv2d_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(CONV_SHADER_SRC.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("conv2d_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("conv2d_pipeline_layout"),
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

        let forward_pipeline = make_pipeline("conv2d_forward_pipeline", "conv2d_forward");
        let compute_delta_pipeline = make_pipeline("conv2d_compute_delta_pipeline", "conv2d_compute_delta");
        let backward_input_pipeline = make_pipeline("conv2d_backward_input_pipeline", "conv2d_backward_input");
        let update_weights_pipeline = make_pipeline("conv2d_update_weights_pipeline", "conv2d_update_weights");
        let update_biases_pipeline = make_pipeline("conv2d_update_biases_pipeline", "conv2d_update_biases");

        let inputs_bytes = (max_batch_size * in_c * in_h * in_w * std::mem::size_of::<f32>()) as u64;
        if inputs_bytes > limits.max_storage_buffer_binding_size as u64 || inputs_bytes > limits.max_buffer_size {
            return None;
        }

        let inputs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cnn_inputs_buf"),
            size: inputs_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Dummy 4-byte buffer used as grad_in_buf for layer 0 (which never runs backward_input)
        let dummy_grad_in_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cnn_dummy_grad_in"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mut cur_c = in_c;
        let mut cur_h = in_h;
        let mut cur_w = in_w;
        let mut layer_states: Vec<GpuConvLayerState> = Vec::with_capacity(conv_layers.len());

        for (idx, conv) in conv_layers.iter().enumerate() {
            if conv.in_channels != cur_c {
                return None;
            }
            let padded_h = cur_h + 2 * conv.padding;
            let padded_w = cur_w + 2 * conv.padding;
            if padded_h < conv.kernel_size || padded_w < conv.kernel_size {
                return None;
            }
            let out_h = (padded_h - conv.kernel_size) / conv.stride + 1;
            let out_w = (padded_w - conv.kernel_size) / conv.stride + 1;
            let out_c = conv.filters.len();
            let patch_size = cur_c * conv.kernel_size * conv.kernel_size;

            let out_bytes = (max_batch_size * out_c * out_h * out_w * std::mem::size_of::<f32>()) as u64;
            let weights_bytes = (out_c * patch_size * std::mem::size_of::<f32>()) as u64;
            if out_bytes > limits.max_storage_buffer_binding_size as u64
                || out_bytes > limits.max_buffer_size
                || weights_bytes > limits.max_storage_buffer_binding_size as u64
                || weights_bytes > limits.max_buffer_size
            {
                return None;
            }

            let act_kind = if ptr::fn_addr_eq(conv.activation_fn, relu as fn(&Matrix) -> Matrix) {
                0
            } else if ptr::fn_addr_eq(conv.activation_fn, sigmoid as fn(&Matrix) -> Matrix) {
                1
            } else {
                2
            };

            let mut flat_weights = Vec::with_capacity(out_c * patch_size);
            let mut flat_biases = Vec::with_capacity(out_c);
            for filter in &conv.filters {
                for &w in &filter.weights[0] {
                    flat_weights.push(w as f32);
                }
                flat_biases.push(filter.bias as f32);
            }

            let init_params = ConvGpuParams {
                batch_size: max_batch_size as u32,
                in_c: cur_c as u32,
                in_h: cur_h as u32,
                in_w: cur_w as u32,
                out_c: out_c as u32,
                out_h: out_h as u32,
                out_w: out_w as u32,
                kernel_size: conv.kernel_size as u32,
                stride: conv.stride as u32,
                padding: conv.padding as u32,
                act_kind,
                scaled_lr: 0.0,
            };

            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conv_params_buf"),
                contents: bytemuck::bytes_of(&init_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conv_weights_buf"),
                contents: bytemuck::cast_slice(&flat_weights),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            });
            let biases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conv_biases_buf"),
                contents: bytemuck::cast_slice(&flat_biases),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            });
            let z_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_z_buf"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let a_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_a_buf"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let delta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_delta_buf"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let grad_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_grad_out_buf"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let input_ref = if idx == 0 {
                &inputs_buf
            } else {
                &layer_states[idx - 1].a_buf
            };
            let grad_in_ref = if idx == 0 {
                &dummy_grad_in_buf
            } else {
                &layer_states[idx - 1].grad_out_buf
            };

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("conv2d_bg"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: biases_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: input_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: z_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: delta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: grad_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: grad_in_ref.as_entire_binding() },
                ],
            });

            layer_states.push(GpuConvLayerState {
                in_c: cur_c,
                in_h: cur_h,
                in_w: cur_w,
                out_c,
                out_h,
                out_w,
                kernel_size: conv.kernel_size,
                stride: conv.stride,
                padding: conv.padding,
                act_kind,
                patch_size,
                params_buf,
                weights_buf,
                biases_buf,
                z_buf,
                a_buf,
                delta_buf,
                grad_out_buf,
                bind_group,
            });

            cur_c = out_c;
            cur_h = out_h;
            cur_w = out_w;
        }

        let flat_size = cur_c * cur_h * cur_w;
        let readback_bytes = (max_batch_size * flat_size * std::mem::size_of::<f32>()) as u64;
        let readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cnn_readback_staging"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Some(Self {
            device,
            queue,
            forward_pipeline,
            compute_delta_pipeline,
            backward_input_pipeline,
            update_weights_pipeline,
            update_biases_pipeline,
            inputs_buf,
            readback_staging_buf,
            layers: layer_states,
            in_c,
            in_h,
            in_w,
            flat_size,
            max_batch_size,
        })
    }

    fn read_buffer_f32(&self, src: &wgpu::Buffer, staging: &wgpu::Buffer, byte_len: u64) -> Vec<f32> {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cnn_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(src, 0, staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok().and_then(|r| r.ok()).expect("GPU buffer map failed");

        let data = slice.get_mapped_range().expect("Failed to map GPU buffer range");
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    fn pack_and_upload_inputs(&self, images: &[&Tensor3D]) -> Result<(), String> {
        let batch_len = images.len();
        let mut flat_inputs = Vec::with_capacity(batch_len * self.in_c * self.in_h * self.in_w);
        for img in images {
            if img.len() != self.in_c || img[0].len() != self.in_h || img[0][0].len() != self.in_w {
                return Err(format!(
                    "Image shape does not match expected [{}][{}][{}].",
                    self.in_c, self.in_h, self.in_w
                ));
            }
            for ch in img.iter() {
                for row in ch.iter() {
                    for &val in row.iter() {
                        flat_inputs.push(val as f32);
                    }
                }
            }
        }
        self.queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(&flat_inputs));
        Ok(())
    }

    fn run_conv_forward(&self, batch_len: usize, scaled_lr: f32) -> Vec<f32> {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cnn_forward_encoder"),
        });

        for layer in &self.layers {
            let params = ConvGpuParams {
                batch_size: batch_len as u32,
                in_c: layer.in_c as u32,
                in_h: layer.in_h as u32,
                in_w: layer.in_w as u32,
                out_c: layer.out_c as u32,
                out_h: layer.out_h as u32,
                out_w: layer.out_w as u32,
                kernel_size: layer.kernel_size as u32,
                stride: layer.stride as u32,
                padding: layer.padding as u32,
                act_kind: layer.act_kind,
                scaled_lr,
            };
            self.queue
                .write_buffer(&layer.params_buf, 0, bytemuck::bytes_of(&params));

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("conv2d_forward_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.forward_pipeline);
            pass.set_bind_group(0, &layer.bind_group, &[]);
            pass.dispatch_workgroups(
                (layer.out_w as u32).div_ceil(8),
                (layer.out_h as u32).div_ceil(8),
                (batch_len * layer.out_c) as u32,
            );
        }

        self.queue.submit(Some(encoder.finish()));

        let last_a = &self.layers.last().unwrap().a_buf;
        let byte_len = (batch_len * self.flat_size * std::mem::size_of::<f32>()) as u64;
        self.read_buffer_f32(last_a, &self.readback_staging_buf, byte_len)
    }

    /// Runs a mini-batch with all Conv2D layers on GPU and dense classifier layers on CPU.
    pub fn train_minibatch(
        &self,
        dense_layers: &mut [Layer],
        batch: &[ImageSample],
        learning_rate: f64,
    ) -> Result<BatchTrainStats, String> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
            return Err(
                "Learning Rate cant be these value; recommend to keep between 0.01 to 1".to_string(),
            );
        }
        if dense_layers.is_empty() {
            return Err("Dense layers cant be empty".to_string());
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
        let num_dense = dense_layers.len();
        let use_softmax_ce = ptr::fn_addr_eq(
            dense_layers.last().unwrap().activation_fn,
            softmax as fn(&Matrix) -> Matrix,
        );

        let image_refs: Vec<&Tensor3D> = batch.iter().map(|s| &s.input).collect();
        self.pack_and_upload_inputs(&image_refs)?;
        let flat_outputs = self.run_conv_forward(batch_len, scaled_lr as f32);

        let mut total_loss = 0.0;
        let mut last_output: Matrix = vec![vec![0.0]];
        let mut conv_grad_flat = vec![0.0f32; batch_len * self.flat_size];

        for (s_idx, sample) in batch.iter().enumerate() {
            let base = s_idx * self.flat_size;
            let flat_vec: Matrix = flat_outputs[base..base + self.flat_size]
                .iter()
                .map(|&v| vec![v as f64])
                .collect();

            let mut dense_outputs: Vec<Matrix> = Vec::with_capacity(num_dense);
            for (layer_idx, layer) in dense_layers.iter_mut().enumerate() {
                let prev = if layer_idx == 0 {
                    &flat_vec
                } else {
                    &dense_outputs[layer_idx - 1]
                };
                dense_outputs.push(layer.activate(prev));
            }

            let output = dense_outputs.last().expect("There are no activations");
            last_output = output.clone();

            let out_cols = output.first().map_or(0, |row| row.len());
            let target_cols = sample.target.first().map_or(0, |row| row.len());
            if output.len() != sample.target.len() || out_cols != target_cols {
                return Err(format!(
                    "Output shape [{}, {}] does not match target shape [{}, {}].",
                    output.len(),
                    out_cols,
                    sample.target.len(),
                    target_cols
                ));
            }

            let sample_loss = if use_softmax_ce {
                -output
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(|(j, &val)| sample.target[i][j] * val.max(1e-12).ln())
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            } else {
                output
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(|(j, &val)| (val - sample.target[i][j]).powi(2))
                            .sum::<f64>()
                    })
                    .sum::<f64>()
                    / output.len() as f64
            };
            total_loss += sample_loss;

            let mut error: Matrix = output
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(j, &val)| val - sample.target[i][j])
                        .collect()
                })
                .collect();

            for layer_index in (0..num_dense).rev() {
                let layer = &mut dense_layers[layer_index];
                let prev_activation = if layer_index == 0 {
                    &flat_vec
                } else {
                    &dense_outputs[layer_index - 1]
                };

                let deltas: Vec<f64> = layer
                    .neurons
                    .iter()
                    .enumerate()
                    .map(|(neuron_idx, neuron)| {
                        let err_val = error.get(neuron_idx).and_then(|r| r.first()).copied().unwrap_or(0.0);
                        let z_val = neuron.last_z.first().and_then(|r| r.first()).copied().unwrap_or(0.0);
                        let a_val = neuron
                            .last_output
                            .as_ref()
                            .and_then(|m| m.first())
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);

                        let is_softmax = ptr::fn_addr_eq(neuron.activation_fn, softmax as fn(&Matrix) -> Matrix);
                        let is_relu = ptr::fn_addr_eq(neuron.activation_fn, relu as fn(&Matrix) -> Matrix);
                        let is_sigmoid = ptr::fn_addr_eq(neuron.activation_fn, sigmoid as fn(&Matrix) -> Matrix);

                        let deriv = if is_softmax && layer_index == num_dense - 1 {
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

            for (i, row) in error.iter().enumerate() {
                conv_grad_flat[base + i] = row.first().copied().unwrap_or(0.0) as f32;
            }
        }

        // Upload gradient from dense Layer 0 into the last Conv2D layer's grad_out_buf
        let last_layer = self.layers.last().unwrap();
        self.queue
            .write_buffer(&last_layer.grad_out_buf, 0, bytemuck::cast_slice(&conv_grad_flat));

        let mut back_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cnn_backward_encoder"),
        });

        for idx in (0..self.layers.len()).rev() {
            let layer = &self.layers[idx];
            let total_out = (batch_len * layer.out_c * layer.out_h * layer.out_w) as u32;

            {
                let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_compute_delta_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.compute_delta_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups(total_out.div_ceil(64), 1, 1);
            }

            if idx > 0 {
                let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_backward_input_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.backward_input_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups(
                    (layer.in_w as u32).div_ceil(8),
                    (layer.in_h as u32).div_ceil(8),
                    (batch_len * layer.in_c) as u32,
                );
            }

            {
                let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_update_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.update_weights_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups((layer.patch_size as u32).div_ceil(64), layer.out_c as u32, 1);

                pass.set_pipeline(&self.update_biases_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups((layer.out_c as u32).div_ceil(64), 1, 1);
            }
        }

        self.queue.submit(Some(back_encoder.finish()));

        Ok(BatchTrainStats {
            total_loss,
            sample_count: batch_len,
            last_output,
        })
    }

    /// Copies the trained `f32` Conv2D weights and biases from GPU back into `conv_layers` (`f64`).
    pub fn sync_weights_to_conv_layers(&self, conv_layers: &mut [Conv2DLayer]) {
        for (gpu_layer, cpu_layer) in self.layers.iter().zip(conv_layers.iter_mut()) {
            let weights_byte_len =
                (gpu_layer.out_c * gpu_layer.patch_size * std::mem::size_of::<f32>()) as u64;
            let weights_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_weights_sync_staging"),
                size: weights_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_weights =
                self.read_buffer_f32(&gpu_layer.weights_buf, &weights_staging, weights_byte_len);

            let biases_byte_len = (gpu_layer.out_c * std::mem::size_of::<f32>()) as u64;
            let biases_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_biases_sync_staging"),
                size: biases_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_biases =
                self.read_buffer_f32(&gpu_layer.biases_buf, &biases_staging, biases_byte_len);

            for (f, filter) in cpu_layer.filters.iter_mut().enumerate() {
                let base = f * gpu_layer.patch_size;
                if let Some(w_row) = filter.weights.first_mut() {
                    for (i, w) in w_row.iter_mut().enumerate() {
                        *w = flat_weights[base + i] as f64;
                    }
                }
                filter.bias = flat_biases[f] as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_cnn_trainer_smoke_test() {
        let mut conv_layers = vec![
            Conv2DLayer::new(4, 3, 3, 2, 1, Some(relu)).unwrap(),
            Conv2DLayer::new(8, 4, 3, 2, 1, Some(relu)).unwrap(),
        ];
        // 8x8 -> 4x4 -> 2x2 => 8 * 2 * 2 = 32
        let mut dense_layers = vec![Layer::new(2, 32, Some(softmax)).unwrap()];

        let Some(gpu) = GpuCnnTrainer::try_new(&conv_layers, 3, 8, 8, 2) else {
            // No GPU available in this environment; skip gracefully.
            return;
        };

        let sample0 = ImageSample {
            input: vec![vec![vec![0.5; 8]; 8]; 3],
            target: vec![vec![1.0], vec![0.0]],
        };
        let sample1 = ImageSample {
            input: vec![vec![vec![0.2; 8]; 8]; 3],
            target: vec![vec![0.0], vec![1.0]],
        };

        let stats = gpu
            .train_minibatch(&mut dense_layers, &[sample0, sample1], 0.01)
            .expect("GPU CNN train_minibatch failed");
        assert_eq!(stats.sample_count, 2);
        assert!(stats.total_loss.is_finite());

        gpu.sync_weights_to_conv_layers(&mut conv_layers);
    }
}
