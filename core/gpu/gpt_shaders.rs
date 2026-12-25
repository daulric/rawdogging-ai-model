#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct EmbedParams {
    pub batch_size: u32,
    pub seq_len: u32,
    pub d_model: u32,
    pub vocab_size: u32,
    pub tok_off: u32,
    pub pos_off: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct LinearParams {
    pub tokens: u32,
    pub in_features: u32,
    pub out_features: u32,
    pub w_off: u32,
    pub b_off: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct NormParams {
    pub tokens: u32,
    pub dim: u32,
    pub scale_off: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct AttnParams {
    pub batch_size: u32,
    pub seq_len: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub d_model: u32,
    pub causal: u32,
    pub scale: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ElemParams {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct CeParams {
    pub tokens: u32,
    pub vocab_size: u32,
    pub inv_tokens: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ReduceParams {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct AdamWParams {
    pub count: u32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub inv_bc1: f32,
    pub inv_bc2: f32,
    pub max_grad_norm: f32,
}

pub(crate) const EMBED_SHADER_SRC: &str = r#"
struct EmbedParams {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    vocab_size: u32,
    tok_off: u32,
    pos_off: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: EmbedParams;
@group(0) @binding(1) var<storage, read> tok_ids: array<u32>;
@group(0) @binding(2) var<storage, read> src_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_buf: array<f32>;

@compute @workgroup_size(256)
fn embed_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.seq_len * params.d_model;
    if (idx >= total) {
        return;
    }
    let d = idx % params.d_model;
    let tok_pos = idx / params.d_model;
    let pos = tok_pos % params.seq_len;
    let tok_id = tok_ids[tok_pos];
    let tok_val = src_buf[params.tok_off + tok_id * params.d_model + d];
    let pos_val = src_buf[params.pos_off + pos * params.d_model + d];
    dst_buf[idx] = tok_val + pos_val;
}

@compute @workgroup_size(256)
fn embed_backward_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.seq_len * params.d_model;
    if (idx >= total) {
        return;
    }
    let pos = idx / params.d_model;
    let d = idx % params.d_model;
    var acc = 0.0;
    for (var b = 0u; b < params.batch_size; b = b + 1u) {
        acc = acc + src_buf[(b * params.seq_len + pos) * params.d_model + d];
    }
    dst_buf[params.pos_off + idx] = acc;
}

@compute @workgroup_size(256)
fn embed_backward_tok(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.vocab_size * params.d_model;
    if (idx >= total) {
        return;
    }
    let tok_id = idx / params.d_model;
    let d = idx % params.d_model;
    let n_tokens = params.batch_size * params.seq_len;
    var acc = 0.0;
    for (var t = 0u; t < n_tokens; t = t + 1u) {
        if (tok_ids[t] == tok_id) {
            acc = acc + src_buf[t * params.d_model + d];
        }
    }
    dst_buf[params.tok_off + idx] = acc;
}
"#;

pub(crate) const LINEAR_FWD_SHADER_SRC: &str = r#"
struct LinearParams {
    tokens: u32,
    in_features: u32,
    out_features: u32,
    w_off: u32,
    b_off: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: LinearParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> p_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;

var<workgroup> tile_x: array<array<f32, 16>, 16>;
var<workgroup> tile_w: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn linear_forward(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let ly = lid.y;
    let lx = lid.x;
    let num_tiles = (params.in_features + 15u) / 16u;
    var acc = 0.0;

    for (var ti = 0u; ti < num_tiles; ti = ti + 1u) {
        let kx = ti * 16u + lx;
        let ky = ti * 16u + ly;
        if (row < params.tokens && kx < params.in_features) {
            tile_x[ly][lx] = x_buf[row * params.in_features + kx];
        } else {
            tile_x[ly][lx] = 0.0;
        }
        if (ky < params.in_features && col < params.out_features) {
            tile_w[ly][lx] = p_buf[params.w_off + ky * params.out_features + col];
        } else {
            tile_w[ly][lx] = 0.0;
        }
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_x[ly][k] * tile_w[k][lx];
        }
        workgroupBarrier();
    }

    if (row < params.tokens && col < params.out_features) {
        y_buf[row * params.out_features + col] = acc + p_buf[params.b_off + col];
    }
}
"#;

pub(crate) const LINEAR_BWD_X_SHADER_SRC: &str = r#"
struct LinearParams {
    tokens: u32,
    in_features: u32,
    out_features: u32,
    w_off: u32,
    b_off: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: LinearParams;
@group(0) @binding(1) var<storage, read> grad_y_buf: array<f32>;
@group(0) @binding(2) var<storage, read> p_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_x_buf: array<f32>;

var<workgroup> tile_gy: array<array<f32, 16>, 16>;
var<workgroup> tile_wt: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn linear_backward_x(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let ly = lid.y;
    let lx = lid.x;
    let num_tiles = (params.out_features + 15u) / 16u;
    var acc = 0.0;

    for (var ti = 0u; ti < num_tiles; ti = ti + 1u) {
        let kx = ti * 16u + lx;
        let ky = ti * 16u + ly;
        if (row < params.tokens && kx < params.out_features) {
            tile_gy[ly][lx] = grad_y_buf[row * params.out_features + kx];
        } else {
            tile_gy[ly][lx] = 0.0;
        }
        if (col < params.in_features && ky < params.out_features) {
            tile_wt[ly][lx] = p_buf[params.w_off + col * params.out_features + ky];
        } else {
            tile_wt[ly][lx] = 0.0;
        }
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_gy[ly][k] * tile_wt[k][lx];
        }
        workgroupBarrier();
    }

    if (row < params.tokens && col < params.in_features) {
        grad_x_buf[row * params.in_features + col] = acc;
    }
}
"#;

pub(crate) const LINEAR_BWD_WB_SHADER_SRC: &str = r#"
struct LinearParams {
    tokens: u32,
    in_features: u32,
    out_features: u32,
    w_off: u32,
    b_off: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: LinearParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> grad_y_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> g_buf: array<f32>;

var<workgroup> tile_xt: array<array<f32, 16>, 16>;
var<workgroup> tile_gy2: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn linear_backward_w(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let ly = lid.y;
    let lx = lid.x;
    let num_tiles = (params.tokens + 15u) / 16u;
    var acc = 0.0;

    for (var ti = 0u; ti < num_tiles; ti = ti + 1u) {
        let kx = ti * 16u + lx;
        let ky = ti * 16u + ly;
        if (kx < params.tokens && row < params.in_features) {
            tile_xt[ly][lx] = x_buf[kx * params.in_features + row];
        } else {
            tile_xt[ly][lx] = 0.0;
        }
        if (ky < params.tokens && col < params.out_features) {
            tile_gy2[ly][lx] = grad_y_buf[ky * params.out_features + col];
        } else {
            tile_gy2[ly][lx] = 0.0;
        }
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_xt[ly][k] * tile_gy2[k][lx];
        }
        workgroupBarrier();
    }

    if (row < params.in_features && col < params.out_features) {
        g_buf[params.w_off + row * params.out_features + col] = acc;
    }
}

@compute @workgroup_size(256)
fn linear_backward_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= params.out_features) {
        return;
    }
    var acc = 0.0;
    for (var t = 0u; t < params.tokens; t = t + 1u) {
        acc = acc + grad_y_buf[t * params.out_features + o];
    }
    g_buf[params.b_off + o] = acc;
}
"#;

pub(crate) const RMSNORM_FWD_SHADER_SRC: &str = r#"
struct NormParams {
    tokens: u32,
    dim: u32,
    scale_off: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> p_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;

@compute @workgroup_size(256)
fn rmsnorm_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= params.tokens) {
        return;
    }
    let base = t * params.dim;
    var mean_sq = 0.0;
    for (var d = 0u; d < params.dim; d = d + 1u) {
        let v = x_buf[base + d];
        mean_sq = mean_sq + v * v;
    }
    let inv_rms = inverseSqrt(mean_sq / f32(params.dim) + params.eps);
    for (var d = 0u; d < params.dim; d = d + 1u) {
        y_buf[base + d] = x_buf[base + d] * inv_rms * p_buf[params.scale_off + d];
    }
}
"#;

pub(crate) const RMSNORM_BWD_X_SHADER_SRC: &str = r#"
struct NormParams {
    tokens: u32,
    dim: u32,
    scale_off: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> grad_y_buf: array<f32>;
@group(0) @binding(3) var<storage, read> p_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_x_buf: array<f32>;

@compute @workgroup_size(256)
fn rmsnorm_backward_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= params.tokens) {
        return;
    }
    let base = t * params.dim;
    let inv_dim = 1.0 / f32(params.dim);
    var mean_sq = 0.0;
    for (var d = 0u; d < params.dim; d = d + 1u) {
        let v = x_buf[base + d];
        mean_sq = mean_sq + v * v;
    }
    let inv_rms = inverseSqrt(mean_sq * inv_dim + params.eps);
    let inv_rms3 = inv_rms * inv_rms * inv_rms;
    var correction = 0.0;
    for (var d = 0u; d < params.dim; d = d + 1u) {
        let sg = grad_y_buf[base + d] * p_buf[params.scale_off + d];
        correction = correction + sg * x_buf[base + d];
    }
    for (var d = 0u; d < params.dim; d = d + 1u) {
        let sg = grad_y_buf[base + d] * p_buf[params.scale_off + d];
        grad_x_buf[base + d] = sg * inv_rms - x_buf[base + d] * correction * inv_rms3 * inv_dim;
    }
}
"#;

pub(crate) const RMSNORM_BWD_SCALE_SHADER_SRC: &str = r#"
struct NormParams {
    tokens: u32,
    dim: u32,
    scale_off: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> grad_y_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> g_buf: array<f32>;

@compute @workgroup_size(256)
fn rmsnorm_backward_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= params.dim) {
        return;
    }
    let inv_dim = 1.0 / f32(params.dim);
    var acc = 0.0;
    for (var t = 0u; t < params.tokens; t = t + 1u) {
        let base = t * params.dim;
        var mean_sq = 0.0;
        for (var k = 0u; k < params.dim; k = k + 1u) {
            let v = x_buf[base + k];
            mean_sq = mean_sq + v * v;
        }
        let inv_rms = inverseSqrt(mean_sq * inv_dim + params.eps);
        acc = acc + grad_y_buf[base + d] * x_buf[base + d] * inv_rms;
    }
    g_buf[params.scale_off + d] = acc;
}
"#;

pub(crate) const ATTN_FWD_SHADER_SRC: &str = r#"
struct AttnParams {
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    causal: u32,
    scale: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_buf: array<f32>;
@group(0) @binding(3) var<storage, read> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_w_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> concat_buf: array<f32>;

@compute @workgroup_size(256)
fn attn_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.n_heads * params.seq_len;
    if (idx >= total) {
        return;
    }
    let s = params.seq_len;
    let i = idx % s;
    let bh = idx / s;
    let h = bh % params.n_heads;
    let b = bh / params.n_heads;
    let h_off = h * params.head_dim;
    let row_base = idx * s;
    let seq_base = b * s * params.d_model;
    let q_base = seq_base + i * params.d_model + h_off;
    let limit = select(s, i + 1u, params.causal != 0u);

    var max_s = -3.402823466e+38;
    for (var j = 0u; j < limit; j = j + 1u) {
        let k_base = seq_base + j * params.d_model + h_off;
        var dot = 0.0;
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            dot = dot + q_buf[q_base + d] * k_buf[k_base + d];
        }
        let sc = dot * params.scale;
        attn_w_buf[row_base + j] = sc;
        if (sc > max_s) {
            max_s = sc;
        }
    }

    var sum_exp = 0.0;
    for (var j = 0u; j < limit; j = j + 1u) {
        let e = exp(attn_w_buf[row_base + j] - max_s);
        attn_w_buf[row_base + j] = e;
        sum_exp = sum_exp + e;
    }
    let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
    for (var j = 0u; j < limit; j = j + 1u) {
        attn_w_buf[row_base + j] = attn_w_buf[row_base + j] * inv_sum;
    }
    for (var j = limit; j < s; j = j + 1u) {
        attn_w_buf[row_base + j] = 0.0;
    }

    let out_base = seq_base + i * params.d_model + h_off;
    if (params.head_dim <= 64u) {
        var acc: array<f32, 64>;
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            acc[d] = 0.0;
        }
        for (var j = 0u; j < limit; j = j + 1u) {
            let w = attn_w_buf[row_base + j];
            let v_base = seq_base + j * params.d_model + h_off;
            for (var d = 0u; d < params.head_dim; d = d + 1u) {
                acc[d] = acc[d] + w * v_buf[v_base + d];
            }
        }
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            concat_buf[out_base + d] = acc[d];
        }
    } else {
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            var acc = 0.0;
            for (var j = 0u; j < limit; j = j + 1u) {
                let v_base = seq_base + j * params.d_model + h_off;
                acc = acc + attn_w_buf[row_base + j] * v_buf[v_base + d];
            }
            concat_buf[out_base + d] = acc;
        }
    }
}
"#;

pub(crate) const ATTN_BWD_Q_SHADER_SRC: &str = r#"
struct AttnParams {
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    causal: u32,
    scale: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> attn_w_buf: array<f32>;
@group(0) @binding(4) var<storage, read> grad_concat_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_scores_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> grad_q_buf: array<f32>;

@compute @workgroup_size(256)
fn attn_backward_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.n_heads * params.seq_len;
    if (idx >= total) {
        return;
    }
    let s = params.seq_len;
    let i = idx % s;
    let bh = idx / s;
    let h = bh % params.n_heads;
    let b = bh / params.n_heads;
    let h_off = h * params.head_dim;
    let row_base = idx * s;
    let seq_base = b * s * params.d_model;
    let gc_base = seq_base + i * params.d_model + h_off;
    let limit = select(s, i + 1u, params.causal != 0u);

    var weighted_sum = 0.0;
    for (var j = 0u; j < limit; j = j + 1u) {
        let v_base = seq_base + j * params.d_model + h_off;
        var gw = 0.0;
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            gw = gw + grad_concat_buf[gc_base + d] * v_buf[v_base + d];
        }
        grad_scores_buf[row_base + j] = gw;
        weighted_sum = weighted_sum + attn_w_buf[row_base + j] * gw;
    }

    for (var j = 0u; j < limit; j = j + 1u) {
        let w = attn_w_buf[row_base + j];
        grad_scores_buf[row_base + j] = w * (grad_scores_buf[row_base + j] - weighted_sum) * params.scale;
    }
    for (var j = limit; j < s; j = j + 1u) {
        grad_scores_buf[row_base + j] = 0.0;
    }

    let gq_base = gc_base;
    if (params.head_dim <= 64u) {
        var acc: array<f32, 64>;
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            acc[d] = 0.0;
        }
        for (var j = 0u; j < limit; j = j + 1u) {
            let gs = grad_scores_buf[row_base + j];
            let k_base = seq_base + j * params.d_model + h_off;
            for (var d = 0u; d < params.head_dim; d = d + 1u) {
                acc[d] = acc[d] + gs * k_buf[k_base + d];
            }
        }
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            grad_q_buf[gq_base + d] = acc[d];
        }
    } else {
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            var acc = 0.0;
            for (var j = 0u; j < limit; j = j + 1u) {
                let k_base = seq_base + j * params.d_model + h_off;
                acc = acc + grad_scores_buf[row_base + j] * k_buf[k_base + d];
            }
            grad_q_buf[gq_base + d] = acc;
        }
    }
}
"#;

pub(crate) const ATTN_BWD_KV_SHADER_SRC: &str = r#"
struct AttnParams {
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    causal: u32,
    scale: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> attn_w_buf: array<f32>;
@group(0) @binding(3) var<storage, read> grad_scores_buf: array<f32>;
@group(0) @binding(4) var<storage, read> grad_concat_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_k_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> grad_v_buf: array<f32>;

@compute @workgroup_size(256)
fn attn_backward_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.n_heads * params.seq_len;
    if (idx >= total) {
        return;
    }
    let s = params.seq_len;
    let j = idx % s;
    let bh = idx / s;
    let h = bh % params.n_heads;
    let b = bh / params.n_heads;
    let h_off = h * params.head_dim;
    let head_base = bh * s * s;
    let seq_base = b * s * params.d_model;
    let kv_base = seq_base + j * params.d_model + h_off;
    let start_i = select(0u, j, params.causal != 0u);

    if (params.head_dim <= 64u) {
        var acc_k: array<f32, 64>;
        var acc_v: array<f32, 64>;
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            acc_k[d] = 0.0;
            acc_v[d] = 0.0;
        }
        for (var i = start_i; i < s; i = i + 1u) {
            let mat_idx = head_base + i * s + j;
            let gs = grad_scores_buf[mat_idx];
            let aw = attn_w_buf[mat_idx];
            let q_base = seq_base + i * params.d_model + h_off;
            for (var d = 0u; d < params.head_dim; d = d + 1u) {
                acc_k[d] = acc_k[d] + gs * q_buf[q_base + d];
                acc_v[d] = acc_v[d] + aw * grad_concat_buf[q_base + d];
            }
        }
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            grad_k_buf[kv_base + d] = acc_k[d];
            grad_v_buf[kv_base + d] = acc_v[d];
        }
    } else {
        for (var d = 0u; d < params.head_dim; d = d + 1u) {
            var acc_k = 0.0;
            var acc_v = 0.0;
            for (var i = start_i; i < s; i = i + 1u) {
                let mat_idx = head_base + i * s + j;
                let q_base = seq_base + i * params.d_model + h_off;
                acc_k = acc_k + grad_scores_buf[mat_idx] * q_buf[q_base + d];
                acc_v = acc_v + attn_w_buf[mat_idx] * grad_concat_buf[q_base + d];
            }
            grad_k_buf[kv_base + d] = acc_k;
            grad_v_buf[kv_base + d] = acc_v;
        }
    }
}
"#;

pub(crate) const ELEMWISE_SHADER_SRC: &str = r#"
struct ElemParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: ElemParams;
@group(0) @binding(1) var<storage, read> a_buf: array<f32>;
@group(0) @binding(2) var<storage, read> b_buf: array<f32>;
@group(0) @binding(3) var<storage, read> c_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_buf: array<f32>;

fn safe_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

@compute @workgroup_size(256)
fn gelu_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    let v = a_buf[idx];
    let c = 0.7978845608 * (v + 0.044715 * v * v * v);
    dst_buf[idx] = 0.5 * v * (1.0 + safe_tanh(c));
}

@compute @workgroup_size(256)
fn gelu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    let v = a_buf[idx];
    let g = b_buf[idx];
    let u = 0.7978845608 * (v + 0.044715 * v * v * v);
    let th = safe_tanh(u);
    let du = 0.7978845608 * (1.0 + 0.134145 * v * v);
    let deriv = 0.5 * (1.0 + th) + 0.5 * v * (1.0 - th * th) * du;
    dst_buf[idx] = g * deriv;
}

@compute @workgroup_size(256)
fn add_two(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    dst_buf[idx] = a_buf[idx] + b_buf[idx];
}

@compute @workgroup_size(256)
fn add_three(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    dst_buf[idx] = a_buf[idx] + b_buf[idx] + c_buf[idx];
}
"#;

pub(crate) const CROSS_ENTROPY_SHADER_SRC: &str = r#"
struct CeParams {
    tokens: u32,
    vocab_size: u32,
    inv_tokens: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: CeParams;
@group(0) @binding(1) var<storage, read> logits_buf: array<f32>;
@group(0) @binding(2) var<storage, read> label_ids_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> grad_logits_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> losses_buf: array<f32>;

@compute @workgroup_size(256)
fn cross_entropy_fwd_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= params.tokens) {
        return;
    }
    let base = t * params.vocab_size;
    var max_l = -3.402823466e+38;
    for (var v = 0u; v < params.vocab_size; v = v + 1u) {
        let l = logits_buf[base + v];
        if (l > max_l) {
            max_l = l;
        }
    }
    var sum_exp = 0.0;
    for (var v = 0u; v < params.vocab_size; v = v + 1u) {
        let e = exp(logits_buf[base + v] - max_l);
        grad_logits_buf[base + v] = e;
        sum_exp = sum_exp + e;
    }
    let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
    let lbl = label_ids_buf[t];
    for (var v = 0u; v < params.vocab_size; v = v + 1u) {
        let p = grad_logits_buf[base + v] * inv_sum;
        let one_hot = select(0.0, 1.0, v == lbl);
        grad_logits_buf[base + v] = (p - one_hot) * params.inv_tokens;
    }
    let p_lbl = max((grad_logits_buf[base + lbl] / params.inv_tokens) + 1.0, 1e-12);
    losses_buf[t] = -log(p_lbl) * params.inv_tokens;
}
"#;

pub(crate) const REDUCE_SHADER_SRC: &str = r#"
struct ReduceParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;

var<workgroup> shared_data: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var acc = 0.0;
    var i = tid;
    loop {
        if (i >= params.count) {
            break;
        }
        acc = acc + src_buf[i];
        i = i + 256u;
    }
    shared_data[tid] = acc;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            shared_data[tid] = shared_data[tid] + shared_data[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        dst_buf[0] = shared_data[0];
    }
}

@compute @workgroup_size(256)
fn reduce_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var acc = 0.0;
    var i = tid;
    loop {
        if (i >= params.count) {
            break;
        }
        let g = src_buf[i];
        acc = acc + g * g;
        i = i + 256u;
    }
    shared_data[tid] = acc;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            shared_data[tid] = shared_data[tid] + shared_data[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        dst_buf[0] = sqrt(shared_data[0]);
    }
}
"#;

pub(crate) const ADAMW_SHADER_SRC: &str = r#"
struct AdamWParams {
    count: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    max_grad_norm: f32,
};

@group(0) @binding(0) var<uniform> params: AdamWParams;
@group(0) @binding(1) var<storage, read> grads_buf: array<f32>;
@group(0) @binding(2) var<storage, read> wd_buf: array<f32>;
@group(0) @binding(3) var<storage, read> norm_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> m_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_buf: array<f32>;

@compute @workgroup_size(256)
fn adamw_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    let norm = norm_buf[0];
    let clip = select(1.0, params.max_grad_norm / norm, norm > params.max_grad_norm && norm > 0.0);
    let g = grads_buf[idx] * clip;
    let m = params.beta1 * m_buf[idx] + (1.0 - params.beta1) * g;
    let v = params.beta2 * v_buf[idx] + (1.0 - params.beta2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;

    let m_hat = m * params.inv_bc1;
    let v_hat = v * params.inv_bc2;
    var p = p_buf[idx];
    p = p - params.lr * wd_buf[idx] * p;
    p = p - params.lr * m_hat / (sqrt(v_hat) + params.eps);
    p_buf[idx] = p;
}
"#;
