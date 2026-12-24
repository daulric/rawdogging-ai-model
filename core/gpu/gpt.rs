#![allow(dead_code)]

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::core::gpu::gpt_shaders::{
    AdamWParams, AttnParams, CeParams, ElemParams, EmbedParams, LinearParams, NormParams,
    ReduceParams, ADAMW_SHADER_SRC, ATTN_BWD_KV_SHADER_SRC, ATTN_BWD_Q_SHADER_SRC,
    ATTN_FWD_SHADER_SRC, CROSS_ENTROPY_SHADER_SRC, ELEMWISE_SHADER_SRC, EMBED_SHADER_SRC,
    LINEAR_BWD_WB_SHADER_SRC, LINEAR_BWD_X_SHADER_SRC, LINEAR_FWD_SHADER_SRC, REDUCE_SHADER_SRC,
    RMSNORM_BWD_SCALE_SHADER_SRC, RMSNORM_BWD_X_SHADER_SRC, RMSNORM_FWD_SHADER_SRC,
};
use crate::core::gpu::helpers::{buffer_bgl_entry, read_buffer_f32, request_gpu_device};
use crate::core::gpt::model::GptModel;
use crate::core::layers::linear::Linear;

const WORKGROUP_SIZE: u32 = 256;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;

#[derive(Clone, Copy)]
struct LinearOffsets {
    w_off: usize,
    w_len: usize,
    b_off: usize,
    b_len: usize,
}

#[derive(Clone, Copy)]
struct BlockOffsets {
    norm1_off: usize,
    q: LinearOffsets,
    k: LinearOffsets,
    v: LinearOffsets,
    out: LinearOffsets,
    norm2_off: usize,
    fc1: LinearOffsets,
    fc2: LinearOffsets,
}

struct BlockActivations {
    x_in: wgpu::Buffer,
    n1: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_w: wgpu::Buffer,
    concat: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    h1: wgpu::Buffer,
    n2: wgpu::Buffer,
    pre_act: wgpu::Buffer,
    hidden: wgpu::Buffer,
    ffn_out: wgpu::Buffer,
    out: wgpu::Buffer,
}

struct LinearBgs {
    fwd: wgpu::BindGroup,
    bwd_x: wgpu::BindGroup,
    bwd_w: wgpu::BindGroup,
    bwd_b: wgpu::BindGroup,
}

struct NormBgs {
    fwd: wgpu::BindGroup,
    bwd_x: wgpu::BindGroup,
    bwd_scale: wgpu::BindGroup,
}

struct BlockBgs {
    norm1: NormBgs,
    q: LinearBgs,
    k: LinearBgs,
    v: LinearBgs,
    attn_fwd: wgpu::BindGroup,
    attn_bwd_q: wgpu::BindGroup,
    attn_bwd_kv: wgpu::BindGroup,
    out_proj: LinearBgs,
    add_h1: wgpu::BindGroup,
    norm2: NormBgs,
    fc1: LinearBgs,
    gelu_fwd: wgpu::BindGroup,
    fc2: LinearBgs,
    add_out: wgpu::BindGroup,
    // Backward elementwise bind groups (write into shared scratch)
    add_ffn_res: wgpu::BindGroup,
    gelu_bwd: wgpu::BindGroup,
    sum_qkv_grad: wgpu::BindGroup,
    add_attn_res: wgpu::BindGroup,
}

struct Pipelines {
    embed_fwd: wgpu::ComputePipeline,
    embed_bwd_pos: wgpu::ComputePipeline,
    embed_bwd_tok: wgpu::ComputePipeline,
    linear_fwd: wgpu::ComputePipeline,
    linear_bwd_x: wgpu::ComputePipeline,
    linear_bwd_w: wgpu::ComputePipeline,
    linear_bwd_b: wgpu::ComputePipeline,
    norm_fwd: wgpu::ComputePipeline,
    norm_bwd_x: wgpu::ComputePipeline,
    norm_bwd_scale: wgpu::ComputePipeline,
    attn_fwd: wgpu::ComputePipeline,
    attn_bwd_q: wgpu::ComputePipeline,
    attn_bwd_kv: wgpu::ComputePipeline,
    gelu_fwd: wgpu::ComputePipeline,
    gelu_bwd: wgpu::ComputePipeline,
    add_two: wgpu::ComputePipeline,
    add_three: wgpu::ComputePipeline,
    ce_fwd_bwd: wgpu::ComputePipeline,
    reduce_sum: wgpu::ComputePipeline,
    reduce_norm: wgpu::ComputePipeline,
    adamw_step: wgpu::ComputePipeline,
}

struct Layouts {
    embed: wgpu::BindGroupLayout,
    linear_fwd: wgpu::BindGroupLayout,
    linear_bwd_x: wgpu::BindGroupLayout,
    linear_bwd_wb: wgpu::BindGroupLayout,
    norm_fwd: wgpu::BindGroupLayout,
    norm_bwd_x: wgpu::BindGroupLayout,
    norm_bwd_scale: wgpu::BindGroupLayout,
    attn_fwd: wgpu::BindGroupLayout,
    attn_bwd_q: wgpu::BindGroupLayout,
    attn_bwd_kv: wgpu::BindGroupLayout,
    elem: wgpu::BindGroupLayout,
    ce: wgpu::BindGroupLayout,
    reduce: wgpu::BindGroupLayout,
    adamw: wgpu::BindGroupLayout,
}

pub struct GpuGptTrainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    batch_size: usize,
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    vocab_size: usize,
    n_layers: usize,
    param_count: usize,
    max_grad_norm: f32,
    step_count: u64,

    // Parameter offsets for CPU sync
    tok_off: usize,
    pos_off: usize,
    block_offsets: Vec<BlockOffsets>,
    final_norm_off: usize,
    lm_head_offsets: LinearOffsets,

    // Persistent GPU buffers
    params_buf: wgpu::Buffer,
    grads_buf: wgpu::Buffer,
    tok_ids_buf: wgpu::Buffer,
    label_ids_buf: wgpu::Buffer,
    adamw_params_buf: wgpu::Buffer,
    scalar_loss_buf: wgpu::Buffer,
    loss_staging_buf: wgpu::Buffer,
    params_staging_buf: wgpu::Buffer,

    // Pre-built bind groups
    embed_fwd_bg: wgpu::BindGroup,
    embed_bwd_pos_bg: wgpu::BindGroup,
    embed_bwd_tok_bg: wgpu::BindGroup,
    block_bgs: Vec<BlockBgs>,
    final_norm_bgs: NormBgs,
    lm_head_bgs: LinearBgs,
    ce_bg: wgpu::BindGroup,
    reduce_loss_bg: wgpu::BindGroup,
    reduce_norm_bg: wgpu::BindGroup,
    adamw_bg: wgpu::BindGroup,
}

fn dispatch_count(elems: usize) -> u32 {
    (elems as u32).div_ceil(WORKGROUP_SIZE).max(1)
}

fn dispatch_2d_16(rows: usize, cols: usize) -> (u32, u32) {
    (
        (cols as u32).div_ceil(16).max(1),
        (rows as u32).div_ceil(16).max(1),
    )
}

fn create_rw_buf(device: &wgpu::Device, label: &str, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (count.max(1) * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_uniform_buf<T: Pod>(device: &wgpu::Device, label: &str, val: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(val),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

fn make_bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, wgpu::BufferBindingType)],
) -> wgpu::BindGroupLayout {
    let bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = entries
        .iter()
        .map(|&(binding, ty)| buffer_bgl_entry(binding, ty))
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &bgl_entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn push_linear_params(
    params: &mut Vec<f32>,
    wd_mask: &mut Vec<f32>,
    layer: &Linear,
    weight_decay: f32,
) -> LinearOffsets {
    let w_off = params.len();
    params.extend(layer.weights.iter().map(|&v| v as f32));
    wd_mask.extend(std::iter::repeat_n(weight_decay, layer.weights.len()));
    let b_off = params.len();
    params.extend(layer.biases.iter().map(|&v| v as f32));
    wd_mask.extend(std::iter::repeat_n(0.0, layer.biases.len()));
    LinearOffsets {
        w_off,
        w_len: layer.weights.len(),
        b_off,
        b_len: layer.biases.len(),
    }
}

fn sync_linear_from_f32(layer: &mut Linear, flat: &[f32], off: LinearOffsets) {
    for (dst, &src) in layer
        .weights
        .iter_mut()
        .zip(&flat[off.w_off..off.w_off + off.w_len])
    {
        *dst = src as f64;
    }
    for (dst, &src) in layer
        .biases
        .iter_mut()
        .zip(&flat[off.b_off..off.b_off + off.b_len])
    {
        *dst = src as f64;
    }
}

fn build_linear_bgs(
    device: &wgpu::Device,
    layouts: &Layouts,
    label: &str,
    tokens: usize,
    in_features: usize,
    out_features: usize,
    off: LinearOffsets,
    x_buf: &wgpu::Buffer,
    y_buf: &wgpu::Buffer,
    grad_y_buf: &wgpu::Buffer,
    grad_x_buf: &wgpu::Buffer,
    params_buf: &wgpu::Buffer,
    grads_buf: &wgpu::Buffer,
) -> LinearBgs {
    let u = create_uniform_buf(
        device,
        label,
        &LinearParams {
            tokens: tokens as u32,
            in_features: in_features as u32,
            out_features: out_features as u32,
            w_off: off.w_off as u32,
            b_off: off.b_off as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    LinearBgs {
        fwd: make_bg(device, label, &layouts.linear_fwd, &[&u, x_buf, params_buf, y_buf]),
        bwd_x: make_bg(
            device,
            label,
            &layouts.linear_bwd_x,
            &[&u, grad_y_buf, params_buf, grad_x_buf],
        ),
        bwd_w: make_bg(
            device,
            label,
            &layouts.linear_bwd_wb,
            &[&u, x_buf, grad_y_buf, grads_buf],
        ),
        bwd_b: make_bg(
            device,
            label,
            &layouts.linear_bwd_wb,
            &[&u, x_buf, grad_y_buf, grads_buf],
        ),
    }
}

fn build_norm_bgs(
    device: &wgpu::Device,
    layouts: &Layouts,
    label: &str,
    tokens: usize,
    dim: usize,
    scale_off: usize,
    eps: f32,
    x_buf: &wgpu::Buffer,
    y_buf: &wgpu::Buffer,
    grad_y_buf: &wgpu::Buffer,
    grad_x_buf: &wgpu::Buffer,
    params_buf: &wgpu::Buffer,
    grads_buf: &wgpu::Buffer,
) -> NormBgs {
    let u = create_uniform_buf(
        device,
        label,
        &NormParams {
            tokens: tokens as u32,
            dim: dim as u32,
            scale_off: scale_off as u32,
            eps,
        },
    );
    NormBgs {
        fwd: make_bg(device, label, &layouts.norm_fwd, &[&u, x_buf, params_buf, y_buf]),
        bwd_x: make_bg(
            device,
            label,
            &layouts.norm_bwd_x,
            &[&u, x_buf, grad_y_buf, params_buf, grad_x_buf],
        ),
        bwd_scale: make_bg(
            device,
            label,
            &layouts.norm_bwd_scale,
            &[&u, x_buf, grad_y_buf, grads_buf],
        ),
    }
}

impl GpuGptTrainer {
    pub fn try_new(
        model: &GptModel,
        batch_size: usize,
        lr: f64,
        weight_decay: f64,
        max_grad_norm: f64,
    ) -> Option<Self> {
        if batch_size == 0 || model.context == 0 || model.d_model == 0 || model.vocab_size == 0 {
            return None;
        }
        let (_adapter, device, queue) = request_gpu_device("gpt_gpu_device")?;
        let limits = device.limits();

        let seq_len = model.context;
        let d_model = model.d_model;
        let n_heads = model.transformer.cfg.n_heads;
        let head_dim = d_model / n_heads;
        let d_ff = model.transformer.cfg.d_ff;
        let vocab_size = model.vocab_size;
        let n_layers = model.transformer.blocks.len();
        let causal = model.transformer.cfg.causal;
        let eps = model.transformer.cfg.eps as f32;
        let wd = weight_decay as f32;
        let total_tokens = batch_size * seq_len;

        // Pack all trainable parameters into one flat f32 buffer + weight decay mask.
        let mut flat_params: Vec<f32> = Vec::with_capacity(model.parameter_count());
        let mut wd_mask: Vec<f32> = Vec::with_capacity(model.parameter_count());

        let tok_off = flat_params.len();
        flat_params.extend(model.token_embedding.iter().map(|&v| v as f32));
        wd_mask.extend(std::iter::repeat_n(0.0, model.token_embedding.len()));

        let pos_off = flat_params.len();
        flat_params.extend(model.pos_embedding.iter().map(|&v| v as f32));
        wd_mask.extend(std::iter::repeat_n(0.0, model.pos_embedding.len()));

        let mut block_offsets = Vec::with_capacity(n_layers);
        for block in &model.transformer.blocks {
            let norm1_off = flat_params.len();
            flat_params.extend(block.norm1.scale.iter().map(|&v| v as f32));
            wd_mask.extend(std::iter::repeat_n(0.0, block.norm1.scale.len()));
            let q = push_linear_params(&mut flat_params, &mut wd_mask, &block.attn.q_proj, wd);
            let k = push_linear_params(&mut flat_params, &mut wd_mask, &block.attn.k_proj, wd);
            let v = push_linear_params(&mut flat_params, &mut wd_mask, &block.attn.v_proj, wd);
            let out = push_linear_params(&mut flat_params, &mut wd_mask, &block.attn.out_proj, wd);
            let norm2_off = flat_params.len();
            flat_params.extend(block.norm2.scale.iter().map(|&v| v as f32));
            wd_mask.extend(std::iter::repeat_n(0.0, block.norm2.scale.len()));
            let fc1 = push_linear_params(&mut flat_params, &mut wd_mask, &block.ffn.fc1, wd);
            let fc2 = push_linear_params(&mut flat_params, &mut wd_mask, &block.ffn.fc2, wd);
            block_offsets.push(BlockOffsets {
                norm1_off,
                q,
                k,
                v,
                out,
                norm2_off,
                fc1,
                fc2,
            });
        }

        let final_norm_off = flat_params.len();
        flat_params.extend(model.transformer.final_norm.scale.iter().map(|&v| v as f32));
        wd_mask.extend(std::iter::repeat_n(0.0, model.transformer.final_norm.scale.len()));
        let lm_head_offsets = push_linear_params(&mut flat_params, &mut wd_mask, &model.lm_head, wd);

        let param_count = flat_params.len();
        let params_bytes = (param_count * std::mem::size_of::<f32>()) as u64;
        if params_bytes > limits.max_storage_buffer_binding_size as u64
            || params_bytes > limits.max_buffer_size
        {
            return None;
        }

        // Create bind group layouts and pipelines
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let uni = wgpu::BufferBindingType::Uniform;

        let layouts = Layouts {
            embed: make_bgl(&device, "gpt_embed_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            linear_fwd: make_bgl(&device, "gpt_lin_fwd_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            linear_bwd_x: make_bgl(&device, "gpt_lin_bx_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            linear_bwd_wb: make_bgl(&device, "gpt_lin_bwb_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            norm_fwd: make_bgl(&device, "gpt_norm_fwd_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            norm_bwd_x: make_bgl(&device, "gpt_norm_bx_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, rw)]),
            norm_bwd_scale: make_bgl(&device, "gpt_norm_bs_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw)]),
            attn_fwd: make_bgl(&device, "gpt_attn_fwd_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, rw), (5, rw)]),
            attn_bwd_q: make_bgl(&device, "gpt_attn_bq_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, ro), (5, rw), (6, rw)]),
            attn_bwd_kv: make_bgl(&device, "gpt_attn_bkv_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, ro), (5, rw), (6, rw)]),
            elem: make_bgl(&device, "gpt_elem_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, rw)]),
            ce: make_bgl(&device, "gpt_ce_bgl", &[(0, uni), (1, ro), (2, ro), (3, rw), (4, rw)]),
            reduce: make_bgl(&device, "gpt_reduce_bgl", &[(0, uni), (1, ro), (2, rw)]),
            adamw: make_bgl(&device, "gpt_adamw_bgl", &[(0, uni), (1, ro), (2, ro), (3, ro), (4, rw), (5, rw), (6, rw)]),
        };

        let compile_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let m_embed = compile_mod("gpt_embed", EMBED_SHADER_SRC);
        let m_lin_fwd = compile_mod("gpt_lin_fwd", LINEAR_FWD_SHADER_SRC);
        let m_lin_bx = compile_mod("gpt_lin_bx", LINEAR_BWD_X_SHADER_SRC);
        let m_lin_bwb = compile_mod("gpt_lin_bwb", LINEAR_BWD_WB_SHADER_SRC);
        let m_norm_fwd = compile_mod("gpt_norm_fwd", RMSNORM_FWD_SHADER_SRC);
        let m_norm_bx = compile_mod("gpt_norm_bx", RMSNORM_BWD_X_SHADER_SRC);
        let m_norm_bs = compile_mod("gpt_norm_bs", RMSNORM_BWD_SCALE_SHADER_SRC);
        let m_attn_fwd = compile_mod("gpt_attn_fwd", ATTN_FWD_SHADER_SRC);
        let m_attn_bq = compile_mod("gpt_attn_bq", ATTN_BWD_Q_SHADER_SRC);
        let m_attn_bkv = compile_mod("gpt_attn_bkv", ATTN_BWD_KV_SHADER_SRC);
        let m_elem = compile_mod("gpt_elem", ELEMWISE_SHADER_SRC);
        let m_ce = compile_mod("gpt_ce", CROSS_ENTROPY_SHADER_SRC);
        let m_reduce = compile_mod("gpt_reduce", REDUCE_SHADER_SRC);
        let m_adamw = compile_mod("gpt_adamw", ADAMW_SHADER_SRC);

        let pipelines = Pipelines {
            embed_fwd: make_pipeline(&device, "embed_forward", &layouts.embed, &m_embed, "embed_forward"),
            embed_bwd_pos: make_pipeline(&device, "embed_backward_pos", &layouts.embed, &m_embed, "embed_backward_pos"),
            embed_bwd_tok: make_pipeline(&device, "embed_backward_tok", &layouts.embed, &m_embed, "embed_backward_tok"),
            linear_fwd: make_pipeline(&device, "linear_forward", &layouts.linear_fwd, &m_lin_fwd, "linear_forward"),
            linear_bwd_x: make_pipeline(&device, "linear_backward_x", &layouts.linear_bwd_x, &m_lin_bx, "linear_backward_x"),
            linear_bwd_w: make_pipeline(&device, "linear_backward_w", &layouts.linear_bwd_wb, &m_lin_bwb, "linear_backward_w"),
            linear_bwd_b: make_pipeline(&device, "linear_backward_b", &layouts.linear_bwd_wb, &m_lin_bwb, "linear_backward_b"),
            norm_fwd: make_pipeline(&device, "rmsnorm_forward", &layouts.norm_fwd, &m_norm_fwd, "rmsnorm_forward"),
            norm_bwd_x: make_pipeline(&device, "rmsnorm_backward_x", &layouts.norm_bwd_x, &m_norm_bx, "rmsnorm_backward_x"),
            norm_bwd_scale: make_pipeline(&device, "rmsnorm_backward_scale", &layouts.norm_bwd_scale, &m_norm_bs, "rmsnorm_backward_scale"),
            attn_fwd: make_pipeline(&device, "attn_forward", &layouts.attn_fwd, &m_attn_fwd, "attn_forward"),
            attn_bwd_q: make_pipeline(&device, "attn_backward_q", &layouts.attn_bwd_q, &m_attn_bq, "attn_backward_q"),
            attn_bwd_kv: make_pipeline(&device, "attn_backward_kv", &layouts.attn_bwd_kv, &m_attn_bkv, "attn_backward_kv"),
            gelu_fwd: make_pipeline(&device, "gelu_forward", &layouts.elem, &m_elem, "gelu_forward"),
            gelu_bwd: make_pipeline(&device, "gelu_backward", &layouts.elem, &m_elem, "gelu_backward"),
            add_two: make_pipeline(&device, "add_two", &layouts.elem, &m_elem, "add_two"),
            add_three: make_pipeline(&device, "add_three", &layouts.elem, &m_elem, "add_three"),
            ce_fwd_bwd: make_pipeline(&device, "cross_entropy_fwd_bwd", &layouts.ce, &m_ce, "cross_entropy_fwd_bwd"),
            reduce_sum: make_pipeline(&device, "reduce_sum", &layouts.reduce, &m_reduce, "reduce_sum"),
            reduce_norm: make_pipeline(&device, "reduce_norm", &layouts.reduce, &m_reduce, "reduce_norm"),
            adamw_step: make_pipeline(&device, "adamw_step", &layouts.adamw, &m_adamw, "adamw_step"),
        };

        // Allocate persistent parameter, optimizer, and IO buffers
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpt_params"),
            contents: bytemuck::cast_slice(&flat_params),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        let wd_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpt_wd_mask"),
            contents: bytemuck::cast_slice(&wd_mask),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let grads_buf = create_rw_buf(&device, "gpt_grads", param_count);
        let m_buf = create_rw_buf(&device, "gpt_adam_m", param_count);
        let v_buf = create_rw_buf(&device, "gpt_adam_v", param_count);
        let norm_buf = create_rw_buf(&device, "gpt_grad_norm", 1);

        let tok_ids_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpt_tok_ids"),
            size: (total_tokens * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let label_ids_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpt_label_ids"),
            size: (total_tokens * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scalar_loss_buf = create_rw_buf(&device, "gpt_scalar_loss", 1);
        let loss_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpt_loss_staging"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpt_params_staging"),
            size: params_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Activation & shared gradient scratch buffers
        let d_elems = total_tokens * d_model;
        let ff_elems = total_tokens * d_ff;
        let attn_elems = batch_size * n_heads * seq_len * seq_len;

        let emb_out = create_rw_buf(&device, "gpt_emb_out", d_elems);
        let logits_buf = create_rw_buf(&device, "gpt_logits", total_tokens * vocab_size);
        let final_norm_out = create_rw_buf(&device, "gpt_final_norm_out", d_elems);
        let grad_logits_buf = create_rw_buf(&device, "gpt_grad_logits", total_tokens * vocab_size);
        let losses_buf = create_rw_buf(&device, "gpt_losses", total_tokens);

        // Ping-pong & shared backward scratch buffers
        let grad_stream_a = create_rw_buf(&device, "gpt_grad_stream_a", d_elems);
        let grad_stream_b = create_rw_buf(&device, "gpt_grad_stream_b", d_elems);
        let grad_h1 = create_rw_buf(&device, "gpt_grad_h1", d_elems);
        let grad_ffn_out = create_rw_buf(&device, "gpt_grad_ffn_out", d_elems);
        let grad_hidden = create_rw_buf(&device, "gpt_grad_hidden", ff_elems);
        let grad_pre = create_rw_buf(&device, "gpt_grad_pre", ff_elems);
        let grad_n2 = create_rw_buf(&device, "gpt_grad_n2", d_elems);
        let grad_concat = create_rw_buf(&device, "gpt_grad_concat", d_elems);
        let grad_scores = create_rw_buf(&device, "gpt_grad_scores", attn_elems);
        let grad_q = create_rw_buf(&device, "gpt_grad_q", d_elems);
        let grad_k = create_rw_buf(&device, "gpt_grad_k", d_elems);
        let grad_v = create_rw_buf(&device, "gpt_grad_v", d_elems);
        let grad_q_in = create_rw_buf(&device, "gpt_grad_q_in", d_elems);
        let grad_k_in = create_rw_buf(&device, "gpt_grad_k_in", d_elems);
        let grad_v_in = create_rw_buf(&device, "gpt_grad_v_in", d_elems);
        let grad_n1 = create_rw_buf(&device, "gpt_grad_n1", d_elems);
        let grad_attn_x = create_rw_buf(&device, "gpt_grad_attn_x", d_elems);
        let dummy_d = create_rw_buf(&device, "gpt_dummy_d", 1);

        let embed_u = create_uniform_buf(
            &device,
            "gpt_embed_u",
            &EmbedParams {
                batch_size: batch_size as u32,
                seq_len: seq_len as u32,
                d_model: d_model as u32,
                vocab_size: vocab_size as u32,
                tok_off: tok_off as u32,
                pos_off: pos_off as u32,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let attn_u = create_uniform_buf(
            &device,
            "gpt_attn_u",
            &AttnParams {
                batch_size: batch_size as u32,
                seq_len: seq_len as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                d_model: d_model as u32,
                causal: u32::from(causal),
                scale: 1.0 / (head_dim as f32).sqrt(),
                _pad0: 0,
            },
        );
        let elem_d_u = create_uniform_buf(
            &device,
            "gpt_elem_d_u",
            &ElemParams {
                count: d_elems as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let elem_ff_u = create_uniform_buf(
            &device,
            "gpt_elem_ff_u",
            &ElemParams {
                count: ff_elems as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );

        let embed_fwd_bg = make_bg(
            &device,
            "embed_fwd",
            &layouts.embed,
            &[&embed_u, &tok_ids_buf, &params_buf, &emb_out],
        );
        let first_grad_in = if n_layers % 2 == 0 {
            &grad_stream_a
        } else {
            &grad_stream_b
        };
        let embed_bwd_pos_bg = make_bg(
            &device,
            "embed_bwd_pos",
            &layouts.embed,
            &[&embed_u, &tok_ids_buf, first_grad_in, &grads_buf],
        );
        let embed_bwd_tok_bg = make_bg(
            &device,
            "embed_bwd_tok",
            &layouts.embed,
            &[&embed_u, &tok_ids_buf, first_grad_in, &grads_buf],
        );

        let mut acts = Vec::with_capacity(n_layers);
        let mut prev_out_buf = &emb_out;
        let mut block_bgs = Vec::with_capacity(n_layers);

        for i in 0..n_layers {
            let b_act = BlockActivations {
                x_in: if i == 0 {
                    create_rw_buf(&device, "b_xin_unused", 1)
                } else {
                    create_rw_buf(&device, "b_xin", 1)
                },
                n1: create_rw_buf(&device, "b_n1", d_elems),
                q: create_rw_buf(&device, "b_q", d_elems),
                k: create_rw_buf(&device, "b_k", d_elems),
                v: create_rw_buf(&device, "b_v", d_elems),
                attn_w: create_rw_buf(&device, "b_attn_w", attn_elems),
                concat: create_rw_buf(&device, "b_concat", d_elems),
                attn_out: create_rw_buf(&device, "b_attn_out", d_elems),
                h1: create_rw_buf(&device, "b_h1", d_elems),
                n2: create_rw_buf(&device, "b_n2", d_elems),
                pre_act: create_rw_buf(&device, "b_pre_act", ff_elems),
                hidden: create_rw_buf(&device, "b_hidden", ff_elems),
                ffn_out: create_rw_buf(&device, "b_ffn_out", d_elems),
                out: create_rw_buf(&device, "b_out", d_elems),
            };
            acts.push(b_act);
        }

        // Build per-block bind groups now that all activation buffers exist.
        for i in 0..n_layers {
            let x_buf = if i == 0 { &emb_out } else { &acts[i - 1].out };
            let a = &acts[i];
            let off = block_offsets[i];

            // Backward parity ping-pong: block n_layers-1 receives `grad_stream_a` and writes `grad_stream_b`.
            let rev_idx = n_layers - 1 - i;
            let (grad_out_buf, grad_in_buf) = if rev_idx % 2 == 0 {
                (&grad_stream_a, &grad_stream_b)
            } else {
                (&grad_stream_b, &grad_stream_a)
            };

            let norm1 = build_norm_bgs(
                &device, &layouts, "norm1", total_tokens, d_model, off.norm1_off, eps,
                x_buf, &a.n1, &grad_n1, &grad_attn_x, &params_buf, &grads_buf,
            );
            let q = build_linear_bgs(
                &device, &layouts, "q", total_tokens, d_model, d_model, off.q,
                &a.n1, &a.q, &grad_q, &grad_q_in, &params_buf, &grads_buf,
            );
            let k = build_linear_bgs(
                &device, &layouts, "k", total_tokens, d_model, d_model, off.k,
                &a.n1, &a.k, &grad_k, &grad_k_in, &params_buf, &grads_buf,
            );
            let v = build_linear_bgs(
                &device, &layouts, "v", total_tokens, d_model, d_model, off.v,
                &a.n1, &a.v, &grad_v, &grad_v_in, &params_buf, &grads_buf,
            );
            let attn_fwd = make_bg(
                &device, "attn_fwd", &layouts.attn_fwd,
                &[&attn_u, &a.q, &a.k, &a.v, &a.attn_w, &a.concat],
            );
            let attn_bwd_q = make_bg(
                &device, "attn_bwd_q", &layouts.attn_bwd_q,
                &[&attn_u, &a.k, &a.v, &a.attn_w, &grad_concat, &grad_scores, &grad_q],
            );
            let attn_bwd_kv = make_bg(
                &device, "attn_bwd_kv", &layouts.attn_bwd_kv,
                &[&attn_u, &a.q, &a.attn_w, &grad_scores, &grad_concat, &grad_k, &grad_v],
            );
            let out_proj = build_linear_bgs(
                &device, &layouts, "out_proj", total_tokens, d_model, d_model, off.out,
                &a.concat, &a.attn_out, &grad_h1, &grad_concat, &params_buf, &grads_buf,
            );
            let add_h1 = make_bg(
                &device, "add_h1", &layouts.elem,
                &[&elem_d_u, x_buf, &a.attn_out, &dummy_d, &a.h1],
            );
            let norm2 = build_norm_bgs(
                &device, &layouts, "norm2", total_tokens, d_model, off.norm2_off, eps,
                &a.h1, &a.n2, &grad_n2, &grad_ffn_out, &params_buf, &grads_buf,
            );
            let fc1 = build_linear_bgs(
                &device, &layouts, "fc1", total_tokens, d_model, d_ff, off.fc1,
                &a.n2, &a.pre_act, &grad_pre, &grad_n2, &params_buf, &grads_buf,
            );
            let gelu_fwd = make_bg(
                &device, "gelu_fwd", &layouts.elem,
                &[&elem_ff_u, &a.pre_act, &dummy_d, &dummy_d, &a.hidden],
            );
            let fc2 = build_linear_bgs(
                &device, &layouts, "fc2", total_tokens, d_ff, d_model, off.fc2,
                &a.hidden, &a.ffn_out, grad_out_buf, &grad_hidden, &params_buf, &grads_buf,
            );
            let add_out = make_bg(
                &device, "add_out", &layouts.elem,
                &[&elem_d_u, &a.h1, &a.ffn_out, &dummy_d, &a.out],
            );
            let add_ffn_res = make_bg(
                &device, "add_ffn_res", &layouts.elem,
                &[&elem_d_u, grad_out_buf, &grad_ffn_out, &dummy_d, &grad_h1],
            );
            let gelu_bwd = make_bg(
                &device, "gelu_bwd", &layouts.elem,
                &[&elem_ff_u, &a.pre_act, &grad_hidden, &dummy_d, &grad_pre],
            );
            let sum_qkv_grad = make_bg(
                &device, "sum_qkv_grad", &layouts.elem,
                &[&elem_d_u, &grad_q_in, &grad_k_in, &grad_v_in, &grad_n1],
            );
            let add_attn_res = make_bg(
                &device, "add_attn_res", &layouts.elem,
                &[&elem_d_u, &grad_h1, &grad_attn_x, &dummy_d, grad_in_buf],
            );

            prev_out_buf = &a.out;
            block_bgs.push(BlockBgs {
                norm1, q, k, v, attn_fwd, attn_bwd_q, attn_bwd_kv, out_proj, add_h1,
                norm2, fc1, gelu_fwd, fc2, add_out, add_ffn_res, gelu_bwd, sum_qkv_grad, add_attn_res,
            });
        }

        let final_norm_bgs = build_norm_bgs(
            &device, &layouts, "final_norm", total_tokens, d_model, final_norm_off, eps,
            prev_out_buf, &final_norm_out, &grad_stream_b, &grad_stream_a, &params_buf, &grads_buf,
        );
        let lm_head_bgs = build_linear_bgs(
            &device, &layouts, "lm_head", total_tokens, d_model, vocab_size, lm_head_offsets,
            &final_norm_out, &logits_buf, &grad_logits_buf, &grad_stream_b, &params_buf, &grads_buf,
        );

        let ce_u = create_uniform_buf(
            &device,
            "gpt_ce_u",
            &CeParams {
                tokens: total_tokens as u32,
                vocab_size: vocab_size as u32,
                inv_tokens: 1.0 / total_tokens as f32,
                _pad0: 0,
            },
        );
        let ce_bg = make_bg(
            &device,
            "ce_bg",
            &layouts.ce,
            &[&ce_u, &logits_buf, &label_ids_buf, &grad_logits_buf, &losses_buf],
        );

        let reduce_loss_u = create_uniform_buf(
            &device,
            "reduce_loss_u",
            &ReduceParams { count: total_tokens as u32, _pad0: 0, _pad1: 0, _pad2: 0 },
        );
        let reduce_loss_bg = make_bg(
            &device, "reduce_loss_bg", &layouts.reduce, &[&reduce_loss_u, &losses_buf, &scalar_loss_buf],
        );

        let reduce_norm_u = create_uniform_buf(
            &device,
            "reduce_norm_u",
            &ReduceParams { count: param_count as u32, _pad0: 0, _pad1: 0, _pad2: 0 },
        );
        let reduce_norm_bg = make_bg(
            &device, "reduce_norm_bg", &layouts.reduce, &[&reduce_norm_u, &grads_buf, &norm_buf],
        );

        let adamw_params_buf = create_uniform_buf(
            &device,
            "adamw_u",
            &AdamWParams {
                count: param_count as u32,
                lr: lr as f32,
                beta1: BETA1,
                beta2: BETA2,
                eps: ADAM_EPS,
                inv_bc1: 1.0,
                inv_bc2: 1.0,
                max_grad_norm: max_grad_norm as f32,
            },
        );
        let adamw_bg = make_bg(
            &device,
            "adamw_bg",
            &layouts.adamw,
            &[&adamw_params_buf, &grads_buf, &wd_buf, &norm_buf, &params_buf, &m_buf, &v_buf],
        );

        // Keep activation buffers alive inside the bind groups (already Arc-refcounted by wgpu).
        let _ = acts;

        Some(Self {
            device,
            queue,
            pipelines,
            batch_size,
            seq_len,
            d_model,
            n_heads,
            d_ff,
            vocab_size,
            n_layers,
            param_count,
            max_grad_norm: max_grad_norm as f32,
            step_count: 0,
            tok_off,
            pos_off,
            block_offsets,
            final_norm_off,
            lm_head_offsets,
            params_buf,
            grads_buf,
            tok_ids_buf,
            label_ids_buf,
            adamw_params_buf,
            scalar_loss_buf,
            loss_staging_buf,
            params_staging_buf,
            embed_fwd_bg,
            embed_bwd_pos_bg,
            embed_bwd_tok_bg,
            block_bgs,
            final_norm_bgs,
            lm_head_bgs,
            ce_bg,
            reduce_loss_bg,
            reduce_norm_bg,
            adamw_bg,
        })
    }

    pub fn train_step(
        &mut self,
        input_ids: &[u32],
        label_ids: &[u32],
        lr: f64,
    ) -> Result<f64, &'static str> {
        let total_tokens = self.batch_size * self.seq_len;
        if input_ids.len() != total_tokens || label_ids.len() != total_tokens {
            return Err("GpuGptTrainer::train_step token slice length mismatch");
        }

        self.step_count += 1;
        let exp = i32::try_from(self.step_count).unwrap_or(i32::MAX);
        let bc1 = 1.0 - (BETA1 as f64).powi(exp);
        let bc2 = 1.0 - (BETA2 as f64).powi(exp);

        let adam_params = AdamWParams {
            count: self.param_count as u32,
            lr: lr as f32,
            beta1: BETA1,
            beta2: BETA2,
            eps: ADAM_EPS,
            inv_bc1: (1.0 / bc1) as f32,
            inv_bc2: (1.0 / bc2) as f32,
            max_grad_norm: self.max_grad_norm,
        };

        self.queue.write_buffer(&self.tok_ids_buf, 0, bytemuck::cast_slice(input_ids));
        self.queue.write_buffer(&self.label_ids_buf, 0, bytemuck::cast_slice(label_ids));
        self.queue.write_buffer(&self.adamw_params_buf, 0, bytemuck::bytes_of(&adam_params));

        let d_elems = total_tokens * self.d_model;
        let ff_elems = total_tokens * self.d_ff;
        let bhs = self.batch_size * self.n_heads * self.seq_len;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpt_train_step_encoder"),
        });

        encoder.clear_buffer(&self.grads_buf, 0, None);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpt_train_step_pass"),
                timestamp_writes: None,
            });

            // 1. Embeddings forward
            pass.set_pipeline(&self.pipelines.embed_fwd);
            pass.set_bind_group(0, &self.embed_fwd_bg, &[]);
            pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);

            // 2. Transformer blocks forward
            for bg in &self.block_bgs {
                pass.set_pipeline(&self.pipelines.norm_fwd);
                pass.set_bind_group(0, &bg.norm1.fwd, &[]);
                pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

                let (gx, gy) = dispatch_2d_16(total_tokens, self.d_model);
                
                pass.set_pipeline(&self.pipelines.linear_fwd);
                pass.set_bind_group(0, &bg.q.fwd, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_bind_group(0, &bg.k.fwd, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_bind_group(0, &bg.v.fwd, &[]);
                pass.dispatch_workgroups(gx, gy, 1);

                pass.set_pipeline(&self.pipelines.attn_fwd);
                pass.set_bind_group(0, &bg.attn_fwd, &[]);
                pass.dispatch_workgroups(dispatch_count(bhs), 1, 1);

                pass.set_pipeline(&self.pipelines.linear_fwd);
                pass.set_bind_group(0, &bg.out_proj.fwd, &[]);
                pass.dispatch_workgroups(gx, gy, 1);

                pass.set_pipeline(&self.pipelines.add_two);
                pass.set_bind_group(0, &bg.add_h1, &[]);
                pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);

                pass.set_pipeline(&self.pipelines.norm_fwd);
                pass.set_bind_group(0, &bg.norm2.fwd, &[]);
                pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

                let (ff_gx, ff_gy) = dispatch_2d_16(total_tokens, self.d_ff);
                pass.set_pipeline(&self.pipelines.linear_fwd);
                pass.set_bind_group(0, &bg.fc1.fwd, &[]);
                pass.dispatch_workgroups(ff_gx, ff_gy, 1);

                pass.set_pipeline(&self.pipelines.gelu_fwd);
                pass.set_bind_group(0, &bg.gelu_fwd, &[]);
                pass.dispatch_workgroups(dispatch_count(ff_elems), 1, 1);

                pass.set_pipeline(&self.pipelines.linear_fwd);
                pass.set_bind_group(0, &bg.fc2.fwd, &[]);
                pass.dispatch_workgroups(gx, gy, 1);

                pass.set_pipeline(&self.pipelines.add_two);
                pass.set_bind_group(0, &bg.add_out, &[]);
                pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);
            }

            // 3. Final norm + LM head + Cross-entropy loss & grad_logits
            pass.set_pipeline(&self.pipelines.norm_fwd);
            pass.set_bind_group(0, &self.final_norm_bgs.fwd, &[]);
            pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

            let (lm_gx, lm_gy) = dispatch_2d_16(total_tokens, self.vocab_size);

            pass.set_pipeline(&self.pipelines.linear_fwd);
            pass.set_bind_group(0, &self.lm_head_bgs.fwd, &[]);
            pass.dispatch_workgroups(lm_gx, lm_gy, 1);

            pass.set_pipeline(&self.pipelines.ce_fwd_bwd);
            pass.set_bind_group(0, &self.ce_bg, &[]);
            pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

            pass.set_pipeline(&self.pipelines.reduce_sum);
            pass.set_bind_group(0, &self.reduce_loss_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            // 4. LM head + final norm backward
            let (lmw_gx, lmw_gy) = dispatch_2d_16(self.d_model, self.vocab_size);
            let (td_gx, td_gy) = dispatch_2d_16(total_tokens, self.d_model);

            pass.set_pipeline(&self.pipelines.linear_bwd_w);
            pass.set_bind_group(0, &self.lm_head_bgs.bwd_w, &[]);
            pass.dispatch_workgroups(lmw_gx, lmw_gy, 1);
            pass.set_pipeline(&self.pipelines.linear_bwd_b);
            pass.set_bind_group(0, &self.lm_head_bgs.bwd_b, &[]);
            pass.dispatch_workgroups(dispatch_count(self.vocab_size), 1, 1);
            pass.set_pipeline(&self.pipelines.linear_bwd_x);
            pass.set_bind_group(0, &self.lm_head_bgs.bwd_x, &[]);
            pass.dispatch_workgroups(td_gx, td_gy, 1);

            pass.set_pipeline(&self.pipelines.norm_bwd_scale);
            pass.set_bind_group(0, &self.final_norm_bgs.bwd_scale, &[]);
            pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
            pass.set_pipeline(&self.pipelines.norm_bwd_x);
            pass.set_bind_group(0, &self.final_norm_bgs.bwd_x, &[]);
            pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

            // 5. Transformer blocks backward
            let (fd_gx, fd_gy) = dispatch_2d_16(self.d_ff, self.d_model);
            let (df_gx, df_gy) = dispatch_2d_16(self.d_model, self.d_ff);
            let (tf_gx, tf_gy) = dispatch_2d_16(total_tokens, self.d_ff);
            let (dd_gx, dd_gy) = dispatch_2d_16(self.d_model, self.d_model);
            for bg in self.block_bgs.iter().rev() {
                // FFN backward
                pass.set_pipeline(&self.pipelines.linear_bwd_w);
                pass.set_bind_group(0, &bg.fc2.bwd_w, &[]);
                pass.dispatch_workgroups(fd_gx, fd_gy, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_b);
                pass.set_bind_group(0, &bg.fc2.bwd_b, &[]);
                pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_x);
                pass.set_bind_group(0, &bg.fc2.bwd_x, &[]);
                pass.dispatch_workgroups(tf_gx, tf_gy, 1);

                pass.set_pipeline(&self.pipelines.gelu_bwd);
                pass.set_bind_group(0, &bg.gelu_bwd, &[]);
                pass.dispatch_workgroups(dispatch_count(ff_elems), 1, 1);

                pass.set_pipeline(&self.pipelines.linear_bwd_w);
                pass.set_bind_group(0, &bg.fc1.bwd_w, &[]);
                pass.dispatch_workgroups(df_gx, df_gy, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_b);
                pass.set_bind_group(0, &bg.fc1.bwd_b, &[]);
                pass.dispatch_workgroups(dispatch_count(self.d_ff), 1, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_x);
                pass.set_bind_group(0, &bg.fc1.bwd_x, &[]);
                pass.dispatch_workgroups(td_gx, td_gy, 1);

                pass.set_pipeline(&self.pipelines.norm_bwd_scale);
                pass.set_bind_group(0, &bg.norm2.bwd_scale, &[]);
                pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
                pass.set_pipeline(&self.pipelines.norm_bwd_x);
                pass.set_bind_group(0, &bg.norm2.bwd_x, &[]);
                pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

                pass.set_pipeline(&self.pipelines.add_two);
                pass.set_bind_group(0, &bg.add_ffn_res, &[]);
                pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);

                // Attention backward
                pass.set_pipeline(&self.pipelines.linear_bwd_w);
                pass.set_bind_group(0, &bg.out_proj.bwd_w, &[]);
                pass.dispatch_workgroups(dd_gx, dd_gy, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_b);
                pass.set_bind_group(0, &bg.out_proj.bwd_b, &[]);
                pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
                pass.set_pipeline(&self.pipelines.linear_bwd_x);
                pass.set_bind_group(0, &bg.out_proj.bwd_x, &[]);
                pass.dispatch_workgroups(td_gx, td_gy, 1);

                pass.set_pipeline(&self.pipelines.attn_bwd_q);
                pass.set_bind_group(0, &bg.attn_bwd_q, &[]);
                pass.dispatch_workgroups(dispatch_count(bhs), 1, 1);

                pass.set_pipeline(&self.pipelines.attn_bwd_kv);
                pass.set_bind_group(0, &bg.attn_bwd_kv, &[]);
                pass.dispatch_workgroups(dispatch_count(bhs), 1, 1);

                for lin in [&bg.q, &bg.k, &bg.v] {
                    pass.set_pipeline(&self.pipelines.linear_bwd_w);
                    pass.set_bind_group(0, &lin.bwd_w, &[]);
                    pass.dispatch_workgroups(dd_gx, dd_gy, 1);
                    pass.set_pipeline(&self.pipelines.linear_bwd_b);
                    pass.set_bind_group(0, &lin.bwd_b, &[]);
                    pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
                    pass.set_pipeline(&self.pipelines.linear_bwd_x);
                    pass.set_bind_group(0, &lin.bwd_x, &[]);
                    pass.dispatch_workgroups(td_gx, td_gy, 1);
                }

                pass.set_pipeline(&self.pipelines.add_three);
                pass.set_bind_group(0, &bg.sum_qkv_grad, &[]);
                pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);

                pass.set_pipeline(&self.pipelines.norm_bwd_scale);
                pass.set_bind_group(0, &bg.norm1.bwd_scale, &[]);
                pass.dispatch_workgroups(dispatch_count(self.d_model), 1, 1);
                pass.set_pipeline(&self.pipelines.norm_bwd_x);
                pass.set_bind_group(0, &bg.norm1.bwd_x, &[]);
                pass.dispatch_workgroups(dispatch_count(total_tokens), 1, 1);

                pass.set_pipeline(&self.pipelines.add_two);
                pass.set_bind_group(0, &bg.add_attn_res, &[]);
                pass.dispatch_workgroups(dispatch_count(d_elems), 1, 1);
            }

            // 6. Embeddings backward
            pass.set_pipeline(&self.pipelines.embed_bwd_pos);
            pass.set_bind_group(0, &self.embed_bwd_pos_bg, &[]);
            pass.dispatch_workgroups(dispatch_count(self.seq_len * self.d_model), 1, 1);

            pass.set_pipeline(&self.pipelines.embed_bwd_tok);
            pass.set_bind_group(0, &self.embed_bwd_tok_bg, &[]);
            pass.dispatch_workgroups(dispatch_count(self.vocab_size * self.d_model), 1, 1);

            // 7. Global grad norm + AdamW update on GPU
            pass.set_pipeline(&self.pipelines.reduce_norm);
            pass.set_bind_group(0, &self.reduce_norm_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipelines.adamw_step);
            pass.set_bind_group(0, &self.adamw_bg, &[]);
            pass.dispatch_workgroups(dispatch_count(self.param_count), 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.scalar_loss_buf,
            0,
            &self.loss_staging_buf,
            0,
            std::mem::size_of::<f32>() as u64,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = self.loss_staging_buf.slice(0..std::mem::size_of::<f32>() as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .ok()
            .and_then(|r| r.ok())
            .ok_or("GPU loss buffer map failed")?;
        let data = slice
            .get_mapped_range()
            .map_err(|_| "Failed to map GPU loss buffer")?;
        let loss = bytemuck::cast_slice::<u8, f32>(&data)[0] as f64;
        drop(data);
        self.loss_staging_buf.unmap();

        Ok(loss)
    }

    pub fn sync_weights_to_model(&self, model: &mut GptModel) {
        let bytes = (self.param_count * std::mem::size_of::<f32>()) as u64;
        let flat = read_buffer_f32(
            &self.device,
            &self.queue,
            &self.params_buf,
            &self.params_staging_buf,
            bytes,
            "gpt_sync_params",
        );

        let tok_len = model.token_embedding.len();
        for (dst, &src) in model
            .token_embedding
            .iter_mut()
            .zip(&flat[self.tok_off..self.tok_off + tok_len])
        {
            *dst = src as f64;
        }
        let pos_len = model.pos_embedding.len();
        for (dst, &src) in model
            .pos_embedding
            .iter_mut()
            .zip(&flat[self.pos_off..self.pos_off + pos_len])
        {
            *dst = src as f64;
        }

        for (block, off) in model.transformer.blocks.iter_mut().zip(&self.block_offsets) {
            let n1_len = block.norm1.scale.len();
            for (dst, &src) in block
                .norm1
                .scale
                .iter_mut()
                .zip(&flat[off.norm1_off..off.norm1_off + n1_len])
            {
                *dst = src as f64;
            }
            sync_linear_from_f32(&mut block.attn.q_proj, &flat, off.q);
            sync_linear_from_f32(&mut block.attn.k_proj, &flat, off.k);
            sync_linear_from_f32(&mut block.attn.v_proj, &flat, off.v);
            sync_linear_from_f32(&mut block.attn.out_proj, &flat, off.out);
            let n2_len = block.norm2.scale.len();
            for (dst, &src) in block
                .norm2
                .scale
                .iter_mut()
                .zip(&flat[off.norm2_off..off.norm2_off + n2_len])
            {
                *dst = src as f64;
            }
            sync_linear_from_f32(&mut block.ffn.fc1, &flat, off.fc1);
            sync_linear_from_f32(&mut block.ffn.fc2, &flat, off.fc2);
        }

        let fn_len = model.transformer.final_norm.scale.len();
        for (dst, &src) in model
            .transformer
            .final_norm
            .scale
            .iter_mut()
            .zip(&flat[self.final_norm_off..self.final_norm_off + fn_len])
        {
            *dst = src as f64;
        }
        sync_linear_from_f32(&mut model.lm_head, &flat, self.lm_head_offsets);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gpt::model::GptConfig;
    use crate::core::gpt::optimizer::GptOptimizer;

    #[test]
    fn gpu_gpt_trainer_matches_cpu_loss_and_updates() {
        let cfg = GptConfig {
            vocab_size: 10,
            context: 6,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            eps: 1e-5,
        };
        let mut cpu_model = GptModel::new(&cfg).unwrap();
        let mut gpu_model = GptModel {
            token_embedding: cpu_model.token_embedding.clone(),
            grad_token_embedding: vec![0.0; cpu_model.token_embedding.len()],
            pos_embedding: cpu_model.pos_embedding.clone(),
            grad_pos_embedding: vec![0.0; cpu_model.pos_embedding.len()],
            transformer: cpu_model.transformer.clone(),
            lm_head: cpu_model.lm_head.clone(),
            vocab_size: cpu_model.vocab_size,
            d_model: cpu_model.d_model,
            context: cpu_model.context,
        };

        let Some(mut gpu) = GpuGptTrainer::try_new(&gpu_model, 2, 1e-3, 0.01, 1.0) else {
            eprintln!("Skipping GPU GPT parity test: no GPU adapter available");
            return;
        };

        let batch_inputs = vec![vec![0usize, 1, 2, 3, 4, 5], vec![5, 4, 3, 2, 1, 0]];
        let batch_labels = vec![vec![1usize, 2, 3, 4, 5, 6], vec![4, 3, 2, 1, 0, 7]];

        let flat_inputs: Vec<u32> = batch_inputs.iter().flatten().map(|&x| x as u32).collect();
        let flat_labels: Vec<u32> = batch_labels.iter().flatten().map(|&x| x as u32).collect();

        let mut cpu_opt = GptOptimizer::new(&cpu_model, 1e-3, 0.01);
        cpu_model.zero_grad();
        let mut cpu_loss = 0.0;
        for (inp, lbl) in batch_inputs.iter().zip(&batch_labels) {
            cpu_loss += cpu_model.accumulate_sequence_grad(inp, lbl).unwrap();
        }
        cpu_loss /= 2.0;
        cpu_model.scale_and_clip_grads(0.5, 1.0);
        cpu_opt.step(&mut cpu_model).unwrap();

        let gpu_loss = gpu.train_step(&flat_inputs, &flat_labels, 1e-3).unwrap();
        assert!(
            (gpu_loss - cpu_loss).abs() < 1e-4,
            "loss mismatch: gpu={gpu_loss}, cpu={cpu_loss}"
        );

        gpu.sync_weights_to_model(&mut gpu_model);

        let max_diff = cpu_model
            .lm_head
            .weights
            .iter()
            .zip(&gpu_model.lm_head.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-4, "lm_head weight max_diff={max_diff}");

        let max_b0_diff = cpu_model.transformer.blocks[0]
            .attn
            .q_proj
            .weights
            .iter()
            .zip(&gpu_model.transformer.blocks[0].attn.q_proj.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_b0_diff < 1e-4, "block0 q_proj weight max_diff={max_b0_diff}");

        let max_emb_diff = cpu_model
            .token_embedding
            .iter()
            .zip(&gpu_model.token_embedding)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_emb_diff < 1e-4, "token_embedding max_diff={max_emb_diff}");
    }
}
