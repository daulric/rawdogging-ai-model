#![allow(dead_code)]

use wgpu::util::DeviceExt;

use crate::core::gpu::helpers::{
    activation_kind, buffer_bgl_entry, read_buffer_f32, request_gpu_device,
};
use crate::core::gpu::shaders::{
    ConvGpuParams, DenseGpuParams, PoolGpuParams, CONV_SHADER_SRC, DENSE_SHADER_SRC,
    POOL_SHADER_SRC,
};
use crate::core::layers::convolutional_layer::Conv2DLayer;
use crate::core::layers::dense_layer::Layer;
use crate::core::layers::pooling_layer::MaxPool2DLayer;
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

struct GpuDenseLayerState {
    in_features: usize,
    out_features: usize,
    act_kind: u32,
    is_last_layer: bool,
    params_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    z_buf: wgpu::Buffer,
    a_buf: wgpu::Buffer,
    delta_buf: wgpu::Buffer,
    grad_out_buf: wgpu::Buffer,
    grad_in_buf: wgpu::Buffer,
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
    max_pool_forward_pipeline: wgpu::ComputePipeline,
    max_pool_backward_pipeline: wgpu::ComputePipeline,
    gap_forward_pipeline: wgpu::ComputePipeline,
    gap_backward_pipeline: wgpu::ComputePipeline,
    dense_forward_pipeline: wgpu::ComputePipeline,
    softmax_ce_pipeline: wgpu::ComputePipeline,
    dense_delta_pipeline: wgpu::ComputePipeline,
    dense_backward_input_pipeline: wgpu::ComputePipeline,
    dense_update_weights_pipeline: wgpu::ComputePipeline,
    dense_update_biases_pipeline: wgpu::ComputePipeline,
    inputs_buf: wgpu::Buffer,
    targets_buf: wgpu::Buffer,
    loss_buf: wgpu::Buffer,
    loss_staging_buf: wgpu::Buffer,
    layers: Vec<GpuConvLayerState>,
    gap: Option<GpuGapState>,
    dense_layers: Vec<GpuDenseLayerState>,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    flat_size: usize,
    num_classes: usize,
    max_batch_size: usize,
}

impl GpuCnnTrainer {
    pub fn try_new_pooled_full_gpu(
        conv_layers: &[Conv2DLayer],
        pool_layers: &[Option<MaxPool2DLayer>],
        use_gap: bool,
        dense_layers: &[Layer],
        in_c: usize,
        in_h: usize,
        in_w: usize,
        max_batch_size: usize,
    ) -> Option<Self> {
        if conv_layers.is_empty()
            || dense_layers.is_empty()
            || in_c == 0
            || in_h == 0
            || in_w == 0
            || max_batch_size == 0
        {
            return None;
        }

        let (adapter, device, queue) = request_gpu_device("rawdogging-cnn-full-gpu")?;
        let limits = adapter.limits();
        let info = adapter.get_info();

        let conv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("conv2d_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(CONV_SHADER_SRC.into()),
        });
        let conv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let conv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("conv2d_pipeline_layout"),
            bind_group_layouts: &[Some(&conv_bgl)],
            immediate_size: 0,
        });
        let make_conv_pl = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&conv_pl),
                module: &conv_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let forward_pipeline = make_conv_pl("conv2d_forward_pipeline", "conv2d_forward");
        let compute_delta_pipeline =
            make_conv_pl("conv2d_compute_delta_pipeline", "conv2d_compute_delta");
        let backward_input_pipeline =
            make_conv_pl("conv2d_backward_input_pipeline", "conv2d_backward_input");
        let update_weights_pipeline =
            make_conv_pl("conv2d_update_weights_pipeline", "conv2d_update_weights");
        let update_biases_pipeline =
            make_conv_pl("conv2d_update_biases_pipeline", "conv2d_update_biases");

        let pool_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pool_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(POOL_SHADER_SRC.into()),
        });
        let pool_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let pool_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pool_pipeline_layout"),
            bind_group_layouts: &[Some(&pool_bgl)],
            immediate_size: 0,
        });
        let make_pool_pl = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pool_pl),
                module: &pool_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let max_pool_forward_pipeline =
            make_pool_pl("max_pool_forward_pipeline", "max_pool_forward");
        let max_pool_backward_pipeline =
            make_pool_pl("max_pool_backward_pipeline", "max_pool_backward");
        let gap_forward_pipeline = make_pool_pl("gap_forward_pipeline", "gap_forward");
        let gap_backward_pipeline = make_pool_pl("gap_backward_pipeline", "gap_backward");

        let dense_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dense_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(DENSE_SHADER_SRC.into()),
        });

        let dense_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dense_bgl"),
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
                buffer_bgl_entry(9, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_bgl_entry(10, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let dense_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dense_pipeline_layout"),
            bind_group_layouts: &[Some(&dense_bgl)],
            immediate_size: 0,
        });
        let make_dense_pl = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&dense_pl),
                module: &dense_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let dense_forward_pipeline = make_dense_pl("dense_forward_pipeline", "dense_forward");
        let softmax_ce_pipeline =
            make_dense_pl("softmax_ce_pipeline", "softmax_ce_loss_and_grad");
        let dense_delta_pipeline = make_dense_pl("dense_delta_pipeline", "dense_compute_delta");
        let dense_backward_input_pipeline =
            make_dense_pl("dense_backward_input_pipeline", "dense_backward_input");
        let dense_update_weights_pipeline =
            make_dense_pl("dense_update_weights_pipeline", "dense_update_weights");
        let dense_update_biases_pipeline =
            make_dense_pl("dense_update_biases_pipeline", "dense_update_biases");

        let dummy_argmax_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gap_dummy_argmax"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_grad_in_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cnn_dummy_grad_in"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let inputs_bytes = (max_batch_size * in_c * in_h * in_w * std::mem::size_of::<f32>()) as u64;
        if inputs_bytes > limits.max_storage_buffer_binding_size as u64
            || inputs_bytes > limits.max_buffer_size
        {
            eprintln!(
                "GPU CNN setup rejected: input buffer requires {inputs_bytes} bytes, adapter limits are {} bytes per storage binding and {} bytes per buffer.",
                limits.max_storage_buffer_binding_size, limits.max_buffer_size
            );
            return None;
        }
        let inputs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cnn_inputs_buf"),
            size: inputs_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut cur_c = in_c;
        let mut cur_h = in_h;
        let mut cur_w = in_w;
        let mut layer_states: Vec<GpuConvLayerState> = Vec::with_capacity(conv_layers.len());

        for (idx, conv) in conv_layers.iter().enumerate() {
            if conv.in_channels != cur_c {
                eprintln!(
                    "GPU CNN setup rejected: convolution layer {idx} expects {} input channels, previous layer produces {cur_c}.",
                    conv.in_channels
                );
                return None;
            }
            let padded_h = cur_h + 2 * conv.padding;
            let padded_w = cur_w + 2 * conv.padding;
            if padded_h < conv.kernel_size || padded_w < conv.kernel_size {
                eprintln!(
                    "GPU CNN setup rejected: convolution layer {idx} kernel {} exceeds its padded input {}x{}.",
                    conv.kernel_size, padded_h, padded_w
                );
                return None;
            }
            let out_h = (padded_h - conv.kernel_size) / conv.stride + 1;
            let out_w = (padded_w - conv.kernel_size) / conv.stride + 1;
            let out_c = conv.filters.len();
            let patch_size = cur_c * conv.kernel_size * conv.kernel_size;

            let out_bytes =
                (max_batch_size * out_c * out_h * out_w * std::mem::size_of::<f32>()) as u64;
            let weights_bytes = (out_c * patch_size * std::mem::size_of::<f32>()) as u64;
            if out_bytes > limits.max_storage_buffer_binding_size as u64
                || out_bytes > limits.max_buffer_size
                || weights_bytes > limits.max_storage_buffer_binding_size as u64
                || weights_bytes > limits.max_buffer_size
            {
                eprintln!(
                    "GPU CNN setup rejected: convolution layer {idx} buffers require up to {out_bytes} bytes for activations and {weights_bytes} bytes for weights; adapter limits are {} bytes per storage binding and {} bytes per buffer.",
                    limits.max_storage_buffer_binding_size, limits.max_buffer_size
                );
                return None;
            }

            let act_kind = activation_kind(conv.activation_fn);
            let mut flat_weights = Vec::with_capacity(out_c * patch_size);
            let mut flat_biases = Vec::with_capacity(out_c);
            for filter in &conv.filters {
                flat_weights.extend(filter.weights[0].iter().map(|&w| w as f32));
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
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
            let biases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conv_biases_buf"),
                contents: bytemuck::cast_slice(&flat_biases),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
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
                layout: &conv_bgl,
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
                    eprintln!(
                        "GPU CNN setup rejected: pooling layer {idx} window {} exceeds its input {}x{}.",
                        pool.pool_size, cur_h, cur_w
                    );
                    return None;
                }
                let pool_out_h = (cur_h - pool.pool_size) / pool.stride + 1;
                let pool_out_w = (cur_w - pool.pool_size) / pool.stride + 1;
                let pool_bytes =
                    (max_batch_size * cur_c * pool_out_h * pool_out_w * std::mem::size_of::<f32>())
                        as u64;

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
                    layout: &pool_bgl,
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
                in_h: layer_states
                    .last()
                    .map_or(in_h, |l| l.pool.as_ref().map_or(l.out_h, |p| p.out_h)),
                in_w: layer_states
                    .last()
                    .map_or(in_w, |l| l.pool.as_ref().map_or(l.out_w, |p| p.out_w)),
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
                layout: &pool_bgl,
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
        let last_conv = layer_states.last().unwrap();
        let cnn_out_buf = if let Some(gap) = &gap_state {
            &gap.out_buf
        } else if let Some(pool) = &last_conv.pool {
            &pool.out_buf
        } else {
            &last_conv.a_buf
        };
        let cnn_grad_in_buf = if let Some(gap) = &gap_state {
            &gap.grad_out_buf
        } else if let Some(pool) = &last_conv.pool {
            &pool.grad_out_buf
        } else {
            &last_conv.grad_out_buf
        };

        let num_classes = dense_layers.last().unwrap().neurons.len();
        let targets_bytes = (max_batch_size * num_classes * std::mem::size_of::<f32>()) as u64;
        let targets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense_targets_buf"),
            size: targets_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let loss_bytes = (max_batch_size * std::mem::size_of::<f32>()) as u64;
        let loss_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense_loss_buf"),
            size: loss_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let loss_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense_loss_staging"),
            size: loss_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut dense_states: Vec<GpuDenseLayerState> = Vec::with_capacity(dense_layers.len());
        let mut expected_in = flat_size;

        for (d_idx, layer) in dense_layers.iter().enumerate() {
            let out_features = layer.neurons.len();
            let in_features = layer
                .neurons
                .first()
                .and_then(|n| n.weights.first())
                .map(|r| r.len())
                .unwrap_or(0);
            if in_features != expected_in || out_features == 0 {
                eprintln!(
                    "GPU CNN setup rejected: dense layer {d_idx} has {out_features} outputs and expects {in_features} inputs, but the previous stage produces {expected_in}."
                );
                return None;
            }

            let is_last_layer = d_idx == dense_layers.len() - 1;
            let act_kind = activation_kind(layer.activation_fn);

            let mut flat_w = Vec::with_capacity(out_features * in_features);
            let mut flat_b = Vec::with_capacity(out_features);
            for neuron in &layer.neurons {
                flat_w.extend(neuron.weights[0].iter().map(|&w| w as f32));
                flat_b.push(neuron.bias as f32);
            }

            let act_bytes =
                (max_batch_size * out_features * std::mem::size_of::<f32>()) as u64;
            let grad_in_bytes =
                (max_batch_size * in_features * std::mem::size_of::<f32>()) as u64;

            let init_params = DenseGpuParams {
                batch_size: max_batch_size as u32,
                in_features: in_features as u32,
                out_features: out_features as u32,
                act_kind,
                scaled_lr: 0.0,
                is_last_layer: u32::from(is_last_layer),
                _pad0: 0,
                _pad1: 0,
            };

            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dense_params_buf"),
                contents: bytemuck::bytes_of(&init_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dense_weights_buf"),
                contents: bytemuck::cast_slice(&flat_w),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
            let biases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dense_biases_buf"),
                contents: bytemuck::cast_slice(&flat_b),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
            let z_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_z_buf"),
                size: act_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let a_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_a_buf"),
                size: act_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let delta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_delta_buf"),
                size: act_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let grad_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_grad_out_buf"),
                size: act_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let grad_in_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_grad_in_buf"),
                size: grad_in_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let input_ref = if d_idx == 0 {
                cnn_out_buf
            } else {
                &dense_states[d_idx - 1].a_buf
            };
            let grad_out_ref = if d_idx == 0 {
                cnn_grad_in_buf
            } else {
                &dense_states[d_idx - 1].grad_out_buf
            };

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dense_bg"),
                layout: &dense_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: biases_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: input_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: z_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: delta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: grad_out_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: grad_in_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: targets_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: loss_buf.as_entire_binding() },
                ],
            });

            dense_states.push(GpuDenseLayerState {
                in_features,
                out_features,
                act_kind,
                is_last_layer,
                params_buf,
                weights_buf,
                biases_buf,
                z_buf,
                a_buf,
                delta_buf,
                grad_out_buf,
                grad_in_buf,
                bind_group,
            });
            expected_in = out_features;
        }

        println!(
            "Using GPU 100% (Conv2D + Pool + GAP + Dense + SoftmaxCE): {} ({:?}) [f32]",
            info.name, info.backend
        );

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
            dense_forward_pipeline,
            softmax_ce_pipeline,
            dense_delta_pipeline,
            dense_backward_input_pipeline,
            dense_update_weights_pipeline,
            dense_update_biases_pipeline,
            inputs_buf,
            targets_buf,
            loss_buf,
            loss_staging_buf,
            layers: layer_states,
            gap: gap_state,
            dense_layers: dense_states,
            in_c,
            in_h,
            in_w,
            flat_size,
            num_classes,
            max_batch_size,
        })
    }

    pub fn train_minibatch_full_gpu(
        &self,
        batch: &[ImageSample],
        learning_rate: f64,
    ) -> Result<BatchTrainStats, String> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
            return Err("Learning rate must be finite and in (0.0, 1.0].".to_string());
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
        let scaled_lr = (learning_rate / batch_len as f64) as f32;

        let mut flat_inputs = Vec::with_capacity(batch_len * self.in_c * self.in_h * self.in_w);
        let mut flat_targets = Vec::with_capacity(batch_len * self.num_classes);
        for sample in batch {
            for ch in &sample.input {
                for row in ch {
                    for &v in row {
                        flat_inputs.push(v as f32);
                    }
                }
            }
            for c in 0..self.num_classes {
                flat_targets.push(
                    sample
                        .target
                        .get(c)
                        .and_then(|r| r.first())
                        .copied()
                        .unwrap_or(0.0) as f32,
                );
            }
        }
        self.queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(&flat_inputs));
        self.queue
            .write_buffer(&self.targets_buf, 0, bytemuck::cast_slice(&flat_targets));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("full_gpu_step_encoder"),
            });

        // 1. Conv + Pool forward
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
                label: Some("conv2d_forward"),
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
                let p = PoolGpuParams {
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
                    .write_buffer(&pool.params_buf, 0, bytemuck::bytes_of(&p));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("max_pool_forward"),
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

        // 2. GAP forward
        if let Some(gap) = &self.gap {
            let p = PoolGpuParams {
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
                .write_buffer(&gap.params_buf, 0, bytemuck::bytes_of(&p));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gap_forward"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gap_forward_pipeline);
            pass.set_bind_group(0, &gap.bind_group, &[]);
            pass.dispatch_workgroups((batch_len * gap.channels).div_ceil(64) as u32, 1, 1);
        }

        // 3. Dense forward
        for d in &self.dense_layers {
            let p = DenseGpuParams {
                batch_size: batch_len as u32,
                in_features: d.in_features as u32,
                out_features: d.out_features as u32,
                act_kind: d.act_kind,
                scaled_lr,
                is_last_layer: u32::from(d.is_last_layer),
                _pad0: 0,
                _pad1: 0,
            };
            self.queue
                .write_buffer(&d.params_buf, 0, bytemuck::bytes_of(&p));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dense_forward"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dense_forward_pipeline);
            pass.set_bind_group(0, &d.bind_group, &[]);
            pass.dispatch_workgroups((d.out_features as u32).div_ceil(64), batch_len as u32, 1);
        }

        // 4. Fused Softmax + CE loss & delta on last dense layer
        let last_dense = self.dense_layers.last().unwrap();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("softmax_ce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.softmax_ce_pipeline);
            pass.set_bind_group(0, &last_dense.bind_group, &[]);
            pass.dispatch_workgroups(batch_len as u32, 1, 1);
        }

        // 5. Dense backward + explicit grad_in -> grad_out wiring + weight/bias updates
        for d_idx in (0..self.dense_layers.len()).rev() {
            if d_idx + 1 < self.dense_layers.len() {
                let next_grad_in = &self.dense_layers[d_idx + 1].grad_in_buf;
                let curr_grad_out = &self.dense_layers[d_idx].grad_out_buf;
                let copy_bytes = (batch_len
                    * self.dense_layers[d_idx].out_features
                    * std::mem::size_of::<f32>()) as u64;
                encoder.copy_buffer_to_buffer(next_grad_in, 0, curr_grad_out, 0, copy_bytes);
            }

            let d = &self.dense_layers[d_idx];
            if !d.is_last_layer {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dense_delta"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.dense_delta_pipeline);
                pass.set_bind_group(0, &d.bind_group, &[]);
                pass.dispatch_workgroups((d.out_features as u32).div_ceil(64), batch_len as u32, 1);
            }

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dense_backward_input"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.dense_backward_input_pipeline);
                pass.set_bind_group(0, &d.bind_group, &[]);
                pass.dispatch_workgroups((d.in_features as u32).div_ceil(64), batch_len as u32, 1);
            }

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dense_update"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.dense_update_weights_pipeline);
                pass.set_bind_group(0, &d.bind_group, &[]);
                pass.dispatch_workgroups(
                    (d.in_features as u32).div_ceil(64),
                    d.out_features as u32,
                    1,
                );

                pass.set_pipeline(&self.dense_update_biases_pipeline);
                pass.set_bind_group(0, &d.bind_group, &[]);
                pass.dispatch_workgroups((d.out_features as u32).div_ceil(64), 1, 1);
            }
        }

        // Bridge Dense[0] input gradient into GAP / last Conv grad_out_buf
        if let Some(first_dense) = self.dense_layers.first() {
            let copy_bytes =
                (batch_len * first_dense.in_features * std::mem::size_of::<f32>()) as u64;
            let last_conv = self.layers.last().unwrap();
            let cnn_grad_dst = if let Some(gap) = &self.gap {
                &gap.grad_out_buf
            } else if let Some(pool) = &last_conv.pool {
                &pool.grad_out_buf
            } else {
                &last_conv.grad_out_buf
            };
            encoder.copy_buffer_to_buffer(&first_dense.grad_in_buf, 0, cnn_grad_dst, 0, copy_bytes);
        }

        // 6. GAP + Pool + Conv backward & updates
        if let Some(gap) = &self.gap {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gap_backward"),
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
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("max_pool_backward"),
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
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_delta"),
                    timestamp_writes: None,
                });
                let groups = total_out.div_ceil(64);
                pass.set_pipeline(&self.compute_delta_pipeline);
                pass.set_bind_group(0, &layer.bind_group, &[]);
                pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
            }

            if idx > 0 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_backward_input"),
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
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("conv2d_update"),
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

        self.queue.submit(Some(encoder.finish()));

        let losses = read_buffer_f32(
            &self.device,
            &self.queue,
            &self.loss_buf,
            &self.loss_staging_buf,
            (batch_len * std::mem::size_of::<f32>()) as u64,
            "loss_readback",
        );
        let total_loss: f64 = losses.iter().map(|&v| v as f64).sum();

        Ok(BatchTrainStats {
            total_loss,
            sample_count: batch_len,
            last_output: vec![vec![0.0; 1]; self.num_classes],
        })
    }

    pub fn sync_weights_to_conv_layers(&self, conv_layers: &mut [Conv2DLayer]) {
        for (gpu_layer, cpu_layer) in self.layers.iter().zip(conv_layers.iter_mut()) {
            let w_bytes =
                (gpu_layer.out_c * gpu_layer.patch_size * std::mem::size_of::<f32>()) as u64;
            let w_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_w_staging"),
                size: w_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_w = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.weights_buf,
                &w_staging,
                w_bytes,
                "conv_w_sync",
            );

            let b_bytes = (gpu_layer.out_c * std::mem::size_of::<f32>()) as u64;
            let b_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conv_b_staging"),
                size: b_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_b = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.biases_buf,
                &b_staging,
                b_bytes,
                "conv_b_sync",
            );

            for (f, filter) in cpu_layer.filters.iter_mut().enumerate() {
                let base = f * gpu_layer.patch_size;
                if let Some(w_row) = filter.weights.first_mut() {
                    for (i, w) in w_row.iter_mut().enumerate() {
                        *w = flat_w[base + i] as f64;
                    }
                }
                filter.bias = flat_b[f] as f64;
            }
        }
    }

    pub fn sync_weights_to_dense_layers(&self, dense_layers: &mut [Layer]) {
        for (gpu_layer, cpu_layer) in self.dense_layers.iter().zip(dense_layers.iter_mut()) {
            let w_bytes = (gpu_layer.out_features
                * gpu_layer.in_features
                * std::mem::size_of::<f32>()) as u64;
            let w_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_w_staging"),
                size: w_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_w = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.weights_buf,
                &w_staging,
                w_bytes,
                "dense_w_sync",
            );

            let b_bytes = (gpu_layer.out_features * std::mem::size_of::<f32>()) as u64;
            let b_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense_b_staging"),
                size: b_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let flat_b = read_buffer_f32(
                &self.device,
                &self.queue,
                &gpu_layer.biases_buf,
                &b_staging,
                b_bytes,
                "dense_b_sync",
            );

            for (n, neuron) in cpu_layer.neurons.iter_mut().enumerate() {
                let base = n * gpu_layer.in_features;
                if let Some(w_row) = neuron.weights.first_mut() {
                    for (i, w) in w_row.iter_mut().enumerate() {
                        *w = flat_w[base + i] as f64;
                    }
                }
                neuron.bias = flat_b[n] as f64;
            }
        }
    }

    pub fn sync_all_weights(&self, conv_layers: &mut [Conv2DLayer], dense_layers: &mut [Layer]) {
        self.sync_weights_to_conv_layers(conv_layers);
        self.sync_weights_to_dense_layers(dense_layers);
    }
}