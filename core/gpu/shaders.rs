#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct GpuParams {
    pub batch_size: u32,
    pub input_size: u32,
    pub num_neurons: u32,
    pub act_kind: u32, // 0 = relu, 1 = sigmoid, 2 = linear/softmax
    pub scaled_lr: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ConvGpuParams {
    pub batch_size: u32,
    pub in_c: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_c: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub kernel_size: u32,
    pub stride: u32,
    pub padding: u32,
    pub act_kind: u32,
    pub scaled_lr: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PoolGpuParams {
    pub batch_size: u32,
    pub channels: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub pool_size: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct DenseGpuParams {
    pub batch_size: u32,
    pub in_features: u32,
    pub out_features: u32,
    pub act_kind: u32, // 0 = relu, 1 = sigmoid, 2 = linear/logits
    pub scaled_lr: f32,
    pub is_last_layer: u32, // 1 for fused softmax+CE head, else 0
    pub _pad0: u32,
    pub _pad1: u32,
}

pub(crate) const SHADER_SRC: &str = r#"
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

pub(crate) const CONV_SHADER_SRC: &str = r#"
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

pub(crate) const POOL_SHADER_SRC: &str = r#"
struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    pool_size: u32,
    stride: u32,
};

@group(0) @binding(0) var<uniform> params: PoolParams;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> argmax_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> grad_out_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_in_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn max_pool_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let bc = gid.z;

    if (ox >= params.out_w || oy >= params.out_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let in_base = bc * params.in_h * params.in_w;
    let start_y = oy * params.stride;
    let start_x = ox * params.stride;

    var best_val: f32 = -3.40282347e+38;
    var best_idx: u32 = in_base + start_y * params.in_w + start_x;

    for (var ky: u32 = 0u; ky < params.pool_size; ky = ky + 1u) {
        let iy = start_y + ky;
        for (var kx: u32 = 0u; kx < params.pool_size; kx = kx + 1u) {
            let ix = start_x + kx;
            let in_idx = in_base + iy * params.in_w + ix;
            let val = input_buf[in_idx];
            if (val > best_val) {
                best_val = val;
                best_idx = in_idx;
            }
        }
    }

    let out_idx = (bc * params.out_h + oy) * params.out_w + ox;
    out_buf[out_idx] = best_val;
    argmax_buf[out_idx] = best_idx;
}

@compute @workgroup_size(8, 8, 1)
fn max_pool_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let bc = gid.z;

    if (ix >= params.in_w || iy >= params.in_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let in_idx = (bc * params.in_h + iy) * params.in_w + ix;
    let out_base = bc * params.out_h * params.out_w;

    var oy_start: u32 = 0u;
    if (iy >= params.pool_size) {
        oy_start = (iy - params.pool_size) / params.stride + 1u;
    }
    let oy_end = min(params.out_h, iy / params.stride + 1u);

    var ox_start: u32 = 0u;
    if (ix >= params.pool_size) {
        ox_start = (ix - params.pool_size) / params.stride + 1u;
    }
    let ox_end = min(params.out_w, ix / params.stride + 1u);

    var sum: f32 = 0.0;
    for (var oy: u32 = oy_start; oy < oy_end; oy = oy + 1u) {
        for (var ox: u32 = ox_start; ox < ox_end; ox = ox + 1u) {
            let out_idx = out_base + oy * params.out_w + ox;
            if (argmax_buf[out_idx] == in_idx) {
                sum = sum + grad_out_buf[out_idx];
            }
        }
    }

    grad_in_buf[in_idx] = sum;
}

@compute @workgroup_size(64, 1, 1)
fn gap_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bc = gid.x;
    let total = params.batch_size * params.channels;
    if (bc >= total) {
        return;
    }

    let area = params.in_h * params.in_w;
    let in_base = bc * area;

    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < area; i = i + 1u) {
        sum = sum + input_buf[in_base + i];
    }

    out_buf[bc] = sum / f32(area);
}

@compute @workgroup_size(8, 8, 1)
fn gap_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let bc = gid.z;

    if (ix >= params.in_w || iy >= params.in_h || bc >= params.batch_size * params.channels) {
        return;
    }

    let area = f32(params.in_h * params.in_w);
    let in_idx = (bc * params.in_h + iy) * params.in_w + ix;
    grad_in_buf[in_idx] = grad_out_buf[bc] / area;
}
"#;

pub(crate) const DENSE_SHADER_SRC: &str = r#"
struct DenseParams {
    batch_size: u32,
    in_features: u32,
    out_features: u32,
    act_kind: u32,
    scaled_lr: f32,
    is_last_layer: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: DenseParams;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>; // [out_features * in_features]
@group(0) @binding(2) var<storage, read_write> biases: array<f32>;  // [out_features]
@group(0) @binding(3) var<storage, read> input_buf: array<f32>;     // [batch_size * in_features]
@group(0) @binding(4) var<storage, read_write> z_buf: array<f32>;     // [batch_size * out_features]
@group(0) @binding(5) var<storage, read_write> a_buf: array<f32>;     // [batch_size * out_features]
@group(0) @binding(6) var<storage, read_write> delta_buf: array<f32>; // [batch_size * out_features]
@group(0) @binding(7) var<storage, read_write> grad_out_buf: array<f32>; // [batch_size * out_features]
@group(0) @binding(8) var<storage, read_write> grad_in_buf: array<f32>;  // [batch_size * in_features]
@group(0) @binding(9) var<storage, read> targets_buf: array<f32>;       // [batch_size * out_features]
@group(0) @binding(10) var<storage, read_write> loss_buf: array<f32>;     // [batch_size]

@compute @workgroup_size(64, 1, 1)
fn dense_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let b = gid.y;
    if (out_idx >= params.out_features || b >= params.batch_size) {
        return;
    }

    let w_base = out_idx * params.in_features;
    let x_base = b * params.in_features;
    var sum: f32 = biases[out_idx];

    for (var i: u32 = 0u; i < params.in_features; i = i + 1u) {
        sum = sum + weights[w_base + i] * input_buf[x_base + i];
    }

    let idx = b * params.out_features + out_idx;
    z_buf[idx] = sum;

    if (params.is_last_layer == 1u) {
        // Keep logits in a_buf for fused softmax + cross-entropy
        a_buf[idx] = sum;
        return;
    }

    var a: f32 = sum;
    if (params.act_kind == 0u) {
        a = max(sum, 0.0);
    } else if (params.act_kind == 1u) {
        a = 1.0 / (1.0 + exp(-sum));
    }
    a_buf[idx] = a;
}

@compute @workgroup_size(1, 1, 1)
fn softmax_ce_loss_and_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) {
        return;
    }

    let base = b * params.out_features;
    var max_logit: f32 = -3.40282347e+38;
    for (var c: u32 = 0u; c < params.out_features; c = c + 1u) {
        max_logit = max(max_logit, a_buf[base + c]);
    }

    var sum_exp: f32 = 0.0;
    for (var c: u32 = 0u; c < params.out_features; c = c + 1u) {
        sum_exp = sum_exp + exp(a_buf[base + c] - max_logit);
    }
    let safe_sum = max(sum_exp, 1e-12);

    var ce_loss: f32 = 0.0;
    for (var c: u32 = 0u; c < params.out_features; c = c + 1u) {
        let prob = exp(a_buf[base + c] - max_logit) / safe_sum;
        let target = targets_buf[base + c];
        a_buf[base + c] = prob;
        if (target > 0.0) {
            ce_loss = ce_loss - target * log(max(prob, 1e-12));
        }
        delta_buf[base + c] = prob - target;
    }

    loss_buf[b] = ce_loss;
}

@compute @workgroup_size(64, 1, 1)
fn dense_compute_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let b = gid.y;
    if (out_idx >= params.out_features || b >= params.batch_size) {
        return;
    }

    let idx = b * params.out_features + out_idx;
    let err_val = grad_out_buf[idx];
    let z_val = z_buf[idx];
    let a_val = a_buf[idx];

    var deriv: f32 = 1.0;
    if (params.act_kind == 0u) {
        deriv = select(0.0, 1.0, z_val > 0.0);
    } else if (params.act_kind == 1u) {
        deriv = a_val * (1.0 - a_val);
    }

    delta_buf[idx] = err_val * deriv;
}

@compute @workgroup_size(64, 1, 1)
fn dense_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_idx = gid.x;
    let b = gid.y;
    if (in_idx >= params.in_features || b >= params.batch_size) {
        return;
    }

    let d_base = b * params.out_features;
    var sum: f32 = 0.0;
    for (var o: u32 = 0u; o < params.out_features; o = o + 1u) {
        sum = sum + weights[o * params.in_features + in_idx] * delta_buf[d_base + o];
    }

    grad_in_buf[b * params.in_features + in_idx] = sum;
}

@compute @workgroup_size(64, 1, 1)
fn dense_update_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_idx = gid.x;
    let out_idx = gid.y;
    if (in_idx >= params.in_features || out_idx >= params.out_features) {
        return;
    }

    var grad: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batch_size; b = b + 1u) {
        let d = delta_buf[b * params.out_features + out_idx];
        if (d != 0.0) {
            grad = grad + d * input_buf[b * params.in_features + in_idx];
        }
    }

    if (grad != 0.0) {
        let idx = out_idx * params.in_features + in_idx;
        weights[idx] = weights[idx] - params.scaled_lr * grad;
    }
}

@compute @workgroup_size(64, 1, 1)
fn dense_update_biases(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    if (out_idx >= params.out_features) {
        return;
    }

    var grad: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batch_size; b = b + 1u) {
        grad = grad + delta_buf[b * params.out_features + out_idx];
    }

    if (grad != 0.0) {
        biases[out_idx] = biases[out_idx] - params.scaled_lr * grad;
    }
}
"#;