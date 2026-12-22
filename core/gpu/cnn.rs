#![allow(dead_code)]

use std::ptr;

use wgpu::util::DeviceExt;

use crate::core::activation::{relu, sigmoid, softmax};
use crate::core::gpu::helpers::{
    activation_kind, buffer_bgl_entry, read_buffer_f32, request_gpu_device,
};
use crate::core::gpu::shaders::{ConvGpuParams, PoolGpuParams, CONV_SHADER_SRC, POOL_SHADER_SRC};
use crate::core::layers::dense_layer::Layer;
use crate::core::layers::convolutional_layer::{Conv2DLayer, Tensor3D};
use crate::core::layers::pooling_layer::MaxPool2DLayer;
use crate::core::matrix::Matrix;
use crate::core::run::{BatchTrainStats, ImageSample};

struct GpuPoolLayerState {
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    pool_size: usize,
    stride: usize,
    params_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    argmax_buf: wgpu::Buffer,
    grad_out_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuGapState {
    channels: usize,
    in_h: usize,
    in_w: usize,
    params_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    grad_out_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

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
    pool: Option<GpuPoolLayerState>,
}

pub struct GpuCnnTrainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    forward_pipeline: wgpu::ComputePipeline,
    compute_delta_pipeline: wgpu::ComputePipeline,
    backward_input_pipeline: wgpu::ComputePipeline,
    update_weights_pipeline: wgpu::ComputePipeline,
    update_biases_pipeline: wgpu::ComputePipeline,
    max_pool_forward_pipeline: wgpu::ComputePipeline,
    max_pool_backward_pipeline: wgpu::ComputePipeline,
    gap_forward_pipeline: wgpu::ComputePipeline,
    gap_backward_pipeline: wgpu::ComputePipeline,
    inputs_buf: wgpu::Buffer,
    readback_staging_buf: wgpu::Buffer,
    layers: Vec<GpuConvLayerState>,
    gap: Option<GpuGapState>,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    flat_size: usize,
    max_batch_size: usize,
}

impl GpuCnnTrainer {
    /// Attempts to initialize a `wgpu` GPU trainer for `Conv2DLayer`s without pooling.
    pub fn try_new(conv_layers: &[Conv2DLayer], in_c: usize, in_h: usize, in_w: usize, max_batch_size: usize) -> Option<Self> {
        return Self::try_new_pooled(conv_layers, &[], false, in_c, in_h, in_w, max_batch_size)
    }

    /// Attempts to initialize a `wgpu` GPU trainer for `Conv2DLayer`s, optional per-layer
    /// `MaxPool2DLayer`s, and optional `GlobalAvgPool2D`.
    /// Returns `None` if no suitable GPU is available or shapes are invalid.
    pub fn try_new_pooled(conv_layers: &[Conv2DLayer], pool_layers: &[Option<MaxPool2DLayer>], use_gap: bool, in_c: usize, in_h: usize, in_w: usize, max_batch_size: usize) -> Option<Self> {
        if conv_layers.is_empty() || in_c == 0 || in_h == 0 || in_w == 0 || max_batch_size == 0 {
            return None;
        }

        let (adapter, device, queue) = request_gpu_device("rawdogging-cnn-gpu-device")?;
        let limits = adapter.limits();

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
                buffer_bgl_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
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

        let pool_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pool_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(POOL_SHADER_SRC.into()),
        });

        let pool_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pool_bgl"),
            entries: &[
                buffer_bgl_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pool_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pool_pipeline_layout"),
            bind_group_layouts: &[Some(&pool_bind_group_layout)],
            immediate_size: 0,
        });

        let make_pool_pipeline = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pool_pipeline_layout),
                module: &pool_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let max_pool_forward_pipeline = make_pool_pipeline("max_pool_forward_pipeline", "max_pool_forward");
        let max_pool_backward_pipeline = make_pool_pipeline("max_pool_backward_pipeline", "max_pool_backward");
        let gap_forward_pipeline = make_pool_pipeline("gap_forward_pipeline", "gap_forward");
        let gap_backward_pipeline = make_pool_pipeline("gap_backward_pipeline", "gap_backward");

        let dummy_argmax_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gap_dummy_argmax"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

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

            let act_kind = activation_kind(conv.activation_fn);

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
            } else if let Some(prev_pool) = &layer_states[idx - 1].pool {
                &prev_pool.out_buf
            } else {
                &layer_states[idx - 1].a_buf
            };
            let grad_in_ref = if idx == 0 {
                &dummy_grad_in_buf
            } else if let Some(prev_pool) = &layer_states[idx - 1].pool {
                &prev_pool.grad_out_buf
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

            cur_c = out_c;
            cur_h = out_h;
            cur_w = out_w;

            let pool_state = if let Some(Some(pool)) = pool_layers.get(idx) {
                if cur_h < pool.pool_size || cur_w < pool.pool_size {
                    return None;
                }
                let pool_out_h = (cur_h - pool.pool_size) / pool.stride + 1;
                let pool_out_w = (cur_w - pool.pool_size) / pool.stride + 1;
                let pool_bytes =
                    (max_batch_size * cur_c * pool_out_h * pool_out_w * std::mem::size_of::<f32>()) as u64;
                if pool_bytes > limits.max_storage_buffer_binding_size as u64
                    || pool_bytes > limits.max_buffer_size
                {
                    return None;
                }

                let init_pool_params = PoolGpuParams {
                    batch_size: max_batch_size as u32,
                    channels: cur_c as u32,
                    in_h: cur_h as u32,
                    in_w: cur_w as u32,
                    out_h: pool_out_h as u32,
                    out_w: pool_out_w as u32,
                    pool_size: pool.pool_size as u32,
                    stride: pool.stride as u32,
                };

                let pool_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pool_params_buf"),
                    contents: bytemuck::bytes_of(&init_pool_params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
                let pool_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool_out_buf"),
                    size: pool_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let pool_argmax_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool_argmax_buf"),
                    size: pool_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let pool_grad_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool_grad_out_buf"),
                    size: pool_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                let pool_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pool_bg"),
                    layout: &pool_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pool_params_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: pool_out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: pool_argmax_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: pool_grad_out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: grad_out_buf.as_entire_binding() },
                    ],
                });

                let state = GpuPoolLayerState {
                    channels: cur_c,
                    in_h: cur_h,
                    in_w: cur_w,
                    out_h: pool_out_h,
                    out_w: pool_out_w,
                    pool_size: pool.pool_size,
                    stride: pool.stride,
                    params_buf: pool_params_buf,
                    out_buf: pool_out_buf,
                    argmax_buf: pool_argmax_buf,
                    grad_out_buf: pool_grad_out_buf,
                    bind_group: pool_bind_group,
                };

                cur_h = pool_out_h;
                cur_w = pool_out_w;
                Some(state)
            } else {
                None
            };

            layer_states.push(GpuConvLayerState {
                in_c: conv.in_channels,
                in_h: layer_states.last().map_or(in_h, |l| l.pool.as_ref().map_or(l.out_h, |p| p.out_h)),
                in_w: layer_states.last().map_or(in_w, |l| l.pool.as_ref().map_or(l.out_w, |p| p.out_w)),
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
                pool: pool_state,
            });
        }

        let gap_state = if use_gap {
            let last_layer = layer_states.last().unwrap();
            let last_in_buf = last_layer
                .pool
                .as_ref()
                .map(|p| &p.out_buf)
                .unwrap_or(&last_layer.a_buf);
            let last_grad_in_buf = last_layer
                .pool
                .as_ref()
                .map(|p| &p.grad_out_buf)
                .unwrap_or(&last_layer.grad_out_buf);

            let gap_bytes = (max_batch_size * cur_c * std::mem::size_of::<f32>()) as u64;
            let init_gap_params = PoolGpuParams {
                batch_size: max_batch_size as u32,
                channels: cur_c as u32,
                in_h: cur_h as u32,
                in_w: cur_w as u32,
                out_h: 1,
                out_w: 1,
                pool_size: 1,
                stride: 1,
            };

            let gap_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gap_params_buf"),
                contents: bytemuck::bytes_of(&init_gap_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let gap_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gap_out_buf"),
                size: gap_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let gap_grad_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gap_grad_out_buf"),
                size: gap_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let gap_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gap_bg"),
                layout: &pool_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: gap_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: last_in_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gap_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dummy_argmax_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: gap_grad_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: last_grad_in_buf.as_entire_binding() },
                ],
            });

            Some(GpuGapState {
                channels: cur_c,
                in_h: cur_h,
                in_w: cur_w,
                params_buf: gap_params_buf,
                out_buf: gap_out_buf,
                grad_out_buf: gap_grad_out_buf,
                bind_group: gap_bind_group,
            })
        } else {
            None
        };

        let flat_size = if use_gap { cur_c } else { cur_c * cur_h * cur_w };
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
            max_pool_forward_pipeline,
            max_pool_backward_pipeline,
            gap_forward_pipeline,
            gap_backward_pipeline,
            inputs_buf,
            readback_staging_buf,
            layers: layer_states,
            gap: gap_state,
            in_c,
            in_h,
            in_w,
            flat_size,
            max_batch_size,
        })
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
            drop(pass);

            if let Some(pool) = &layer.pool {
                let pool_params = PoolGpuParams {
                    batch_size: batch_len as u32,
                    channels: pool.channels as u32,
                    in_h: pool.in_h as u32,
                    in_w: pool.in_w as u32,
                    out_h: pool.out_h as u32,
                    out_w: pool.out_w as u32,
                    pool_size: pool.pool_size as u32,
                    stride: pool.stride as u32,
                };
                self.queue
                    .write_buffer(&pool.params_buf, 0, bytemuck::bytes_of(&pool_params));

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("max_pool_forward_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.max_pool_forward_pipeline);
                pass.set_bind_group(0, &pool.bind_group, &[]);
                pass.dispatch_workgroups(
                    (pool.out_w as u32).div_ceil(8),
                    (pool.out_h as u32).div_ceil(8),
                    (batch_len * pool.channels) as u32,
                );
            }
        }

        if let Some(gap) = &self.gap {
            let gap_params = PoolGpuParams {
                batch_size: batch_len as u32,
                channels: gap.channels as u32,
                in_h: gap.in_h as u32,
                in_w: gap.in_w as u32,
                out_h: 1,
                out_w: 1,
                pool_size: 1,
                stride: 1,
            };
            self.queue
                .write_buffer(&gap.params_buf, 0, bytemuck::bytes_of(&gap_params));

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gap_forward_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gap_forward_pipeline);
            pass.set_bind_group(0, &gap.bind_group, &[]);
            pass.dispatch_workgroups((batch_len * gap.channels).div_ceil(64) as u32, 1, 1);
        }

        self.queue.submit(Some(encoder.finish()));

        let last_layer = self.layers.last().unwrap();
        let readback_src = if let Some(gap) = &self.gap {
            &gap.out_buf
        } else if let Some(pool) = &last_layer.pool {
            &pool.out_buf
        } else {
            &last_layer.a_buf
        };
        let byte_len = (batch_len * self.flat_size * std::mem::size_of::<f32>()) as u64;
        read_buffer_f32(
            &self.device,
            &self.queue,
            readback_src,
            &self.readback_staging_buf,
            byte_len,
            "cnn_readback_encoder",
        )
    }

    /// Runs a mini-batch with all Conv2D & pooling layers on GPU and dense classifier layers on CPU.
    pub fn train_minibatch(&self, dense_layers: &mut [Layer], batch: &[ImageSample], learning_rate: f64) -> Result<BatchTrainStats, String> {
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

        // Upload gradient from dense Layer 0 into GAP, last MaxPool, or last Conv2D grad_out_buf
        let last_layer = self.layers.last().unwrap();
        let grad_upload_buf = if let Some(gap) = &self.gap {
            &gap.grad_out_buf
        } else if let Some(pool) = &last_layer.pool {
            &pool.grad_out_buf
        } else {
            &last_layer.grad_out_buf
        };
        self.queue
            .write_buffer(grad_upload_buf, 0, bytemuck::cast_slice(&conv_grad_flat));

        let mut back_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cnn_backward_encoder"),
        });

        if let Some(gap) = &self.gap {
            let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gap_backward_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gap_backward_pipeline);
            pass.set_bind_group(0, &gap.bind_group, &[]);
            pass.dispatch_workgroups(
                (gap.in_w as u32).div_ceil(8),
                (gap.in_h as u32).div_ceil(8),
                (batch_len * gap.channels) as u32,
            );
        }

        for idx in (0..self.layers.len()).rev() {
            let layer = &self.layers[idx];
            if let Some(pool) = &layer.pool {
                let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("max_pool_backward_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.max_pool_backward_pipeline);
                pass.set_bind_group(0, &pool.bind_group, &[]);
                pass.dispatch_workgroups(
                    (pool.in_w as u32).div_ceil(8),
                    (pool.in_h as u32).div_ceil(8),
                    (batch_len * pool.channels) as u32,
                );
            }

            let total_out = (batch_len * layer.out_c * layer.out_h * layer.out_w) as u32;

            {
                let mut pass = back_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_compute_delta_pass"),
                    timestamp_writes: None,
                });

                let groups = total_out.div_ceil(64);
                let gx = groups.min(65535);
                let gy = groups.div_ceil(65535);

                pass.set_pipeline(&self.compute_delta_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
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
            let flat_weights = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.weights_buf,
                &weights_staging,
                weights_byte_len,
                "conv_weights_sync_encoder",
            );

            let biases_byte_len = (gpu_layer.out_c * std::mem::size_of::<f32>()) as u64;
            let biases_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_biases_sync_staging"),
                size: biases_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_biases = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.biases_buf,
                &biases_staging,
                biases_byte_len,
                "conv_biases_sync_encoder",
            );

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

    #[test]
    fn gpu_cnn_pooled_trainer_smoke_test() {
        let mut conv_layers = vec![
            Conv2DLayer::new(4, 3, 3, 1, 1, Some(relu)).unwrap(),
            Conv2DLayer::new(8, 4, 3, 1, 1, Some(relu)).unwrap(),
        ];
        let pool_layers = vec![
            Some(MaxPool2DLayer::new(2, 2).unwrap()),
            Some(MaxPool2DLayer::new(2, 2).unwrap()),
        ];
        // 8x8 -> Pool(4x4) -> Pool(2x2) -> GAP -> 8
        let mut dense_layers = vec![Layer::new(2, 8, Some(softmax)).unwrap()];

        let Some(gpu) = GpuCnnTrainer::try_new_pooled(&conv_layers, &pool_layers, true, 3, 8, 8, 2)
        else {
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
            .expect("GPU pooled CNN train_minibatch failed");
        assert_eq!(stats.sample_count, 2);
        assert!(stats.total_loss.is_finite());

        gpu.sync_weights_to_conv_layers(&mut conv_layers);
    }
}
