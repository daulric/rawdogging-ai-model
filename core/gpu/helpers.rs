#![allow(dead_code)]

use std::ptr;

use crate::core::activation::{relu, sigmoid};
use crate::core::matrix::Matrix;

/// Requests a high-performance `wgpu` adapter, device, and queue.
pub(crate) fn request_gpu_device(label: &str) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
        label: Some(label),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        default_queue: Default::default(),
    }))
    .ok()?;

    Some((adapter, device, queue))
}

/// Maps an activation function pointer to the GPU shader `act_kind` enum (`0=relu, 1=sigmoid, 2=other`).
pub(crate) fn activation_kind(activation_fn: fn(&Matrix) -> Matrix) -> u32 {
    if ptr::fn_addr_eq(activation_fn, relu as fn(&Matrix) -> Matrix) {
        0
    } else if ptr::fn_addr_eq(activation_fn, sigmoid as fn(&Matrix) -> Matrix) {
        1
    } else {
        2
    }
}

/// Creates a compute-stage `BindGroupLayoutEntry` for a buffer binding.
pub(crate) fn buffer_bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Copies `byte_len` bytes from `src` to `staging` and maps them back to CPU as `Vec<f32>`.
pub(crate) fn read_buffer_f32(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, staging: &wgpu::Buffer, byte_len: u64, label: &str) -> Vec<f32> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(label),
    });
    encoder.copy_buffer_to_buffer(src, 0, staging, 0, byte_len);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(0..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .ok()
        .and_then(|r| r.ok())
        .expect("GPU buffer map failed");

    let data = slice
        .get_mapped_range()
        .expect("Failed to map GPU buffer range");
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}
