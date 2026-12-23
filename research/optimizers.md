# Rust Optimizers Module (`src/core/optimizers/`)

A modular, non-asserting (`Result`-based) optimizer suite in Rust for `rawdogging_ai_model`, structured with one file per algorithm behind a shared `Optimizer` trait.

## Directory Layout

```text
src/core/optimizers/
├── mod.rs
├── sgd.rs
├── momentum.rs
├── nesterov.rs
├── adagrad.rs
├── rmsprop.rs
├── adam.rs
├── adamw.rs
├── adadelta.rs
├── nadam.rs
└── lion.rs
```

## Module Export (`src/core/mod.rs`)

```rust
pub mod optimizers;
```

## Shared Trait & Validation (`src/core/optimizers/mod.rs`)

```rust
pub mod adadelta;
pub mod adagrad;
pub mod adam;
pub mod adamw;
pub mod lion;
pub mod momentum;
pub mod nadam;
pub mod nesterov;
pub mod rmsprop;
pub mod sgd;

pub use adadelta::AdaDelta;
pub use adagrad::AdaGrad;
pub use adam::Adam;
pub use adamw::AdamW;
pub use lion::Lion;
pub use momentum::Momentum;
pub use nadam::Nadam;
pub use nesterov::Nesterov;
pub use rmsprop::RMSProp;
pub use sgd::Sgd;

pub trait Optimizer {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str>;
    fn reset(&mut self);
}

pub(crate) fn validate_lengths(
    params: &[f64],
    grads: &[f64],
    states: &[&[f64]],
) -> Result<(), &'static str> {
    if params.len() != grads.len() {
        return Err("Optimizer step length mismatch between params and grads");
    }
    for s in states {
        if s.len() != params.len() {
            return Err("Optimizer state length mismatch with params");
        }
    }
    Ok(())
}
```

## Optimizer Overview

| Optimizer | Extra State | Typical Use Case | Notes |
| :--- | :--- | :--- | :--- |
| **SGD** | None | Baselines, tuned schedules | $\theta \leftarrow \theta - \alpha g_t$ |
| **Momentum** | 1 (`velocity`) | Vision / CNNs | Accelerates consistent directions |
| **Nesterov** | 1 (`velocity`) | Vision / CNNs | Look-ahead momentum update |
| **AdaGrad** | 1 (`accum`) | Sparse features | Accumulates $g_t^2$; decays LR aggressively |
| **RMSProp** | 1 (`sq_avg`) | Non-stationary / RNNs | EMA of squared gradients |
| **Adam** | 2 (`m`, `v`) + `t` | Fast default convergence | Bias-corrected first & second moments |
| **AdamW** | 2 (`m`, `v`) + `t` | Transformers & larger CNNs | Decoupled weight decay |
| **AdaDelta** | 2 (`sq_grad`, `sq_delta`) | LR-sensitive setups | Scales by ratio of RMS update/grad |
| **Nadam** | 2 (`m`, `v`) + `t` | Adam variant | Nesterov look-ahead in first moment |
| **Lion** | 1 (`m`) | Memory-constrained runs | Sign-based update with decoupled decay |

## Implementations

### `sgd.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Sgd {
    pub lr: f64,
}

impl Sgd {
    pub fn new(lr: f64) -> Self {
        Self { lr }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[])?;
        for (p, &g) in params.iter_mut().zip(grads.iter()) {
            *p -= self.lr * g;
        }
        Ok(())
    }

    fn reset(&mut self) {}
}
```

### `momentum.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Momentum {
    pub lr: f64,
    pub beta: f64,
    velocity: Vec<f64>,
}

impl Momentum {
    pub fn new(len: usize, lr: f64, beta: f64) -> Self {
        Self {
            lr,
            beta,
            velocity: vec![0.0; len],
        }
    }
}

impl Optimizer for Momentum {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.velocity])?;
        for ((p, &g), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.velocity.iter_mut())
        {
            *v = self.beta * *v + g;
            *p -= self.lr * *v;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.velocity.fill(0.0);
    }
}
```

### `nesterov.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Nesterov {
    pub lr: f64,
    pub beta: f64,
    velocity: Vec<f64>,
}

impl Nesterov {
    pub fn new(len: usize, lr: f64, beta: f64) -> Self {
        Self {
            lr,
            beta,
            velocity: vec![0.0; len],
        }
    }
}

impl Optimizer for Nesterov {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.velocity])?;
        for ((p, &g), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.velocity.iter_mut())
        {
            *v = self.beta * *v + g;
            *p -= self.lr * (self.beta * *v + g);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.velocity.fill(0.0);
    }
}
```

### `adagrad.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct AdaGrad {
    pub lr: f64,
    pub epsilon: f64,
    accum: Vec<f64>,
}

impl AdaGrad {
    pub fn new(len: usize, lr: f64, epsilon: f64) -> Self {
        Self {
            lr,
            epsilon,
            accum: vec![0.0; len],
        }
    }
}

impl Optimizer for AdaGrad {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.accum])?;
        for ((p, &g), acc) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.accum.iter_mut())
        {
            *acc += g * g;
            *p -= self.lr * g / (acc.sqrt() + self.epsilon);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.accum.fill(0.0);
    }
}
```

### `rmsprop.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct RMSProp {
    pub lr: f64,
    pub beta: f64,
    pub epsilon: f64,
    sq_avg: Vec<f64>,
}

impl RMSProp {
    pub fn new(len: usize, lr: f64, beta: f64, epsilon: f64) -> Self {
        Self {
            lr,
            beta,
            epsilon,
            sq_avg: vec![0.0; len],
        }
    }
}

impl Optimizer for RMSProp {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.sq_avg])?;
        for ((p, &g), s) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.sq_avg.iter_mut())
        {
            *s = self.beta * *s + (1.0 - self.beta) * g * g;
            *p -= self.lr * g / (s.sqrt() + self.epsilon);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.sq_avg.fill(0.0);
    }
}
```

### `adam.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl Adam {
    pub fn new(len: usize, lr: f64, beta1: f64, beta2: f64, epsilon: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            epsilon,
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m, &self.v])?;
        self.t += 1;
        let exp = i32::try_from(self.t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(exp);
        let bc2 = 1.0 - self.beta2.powi(exp);

        for (((p, &g), m), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            *p -= self.lr * m_hat / (v_hat.sqrt() + self.epsilon);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
    }
}
```

### `adamw.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl AdamW {
    pub fn new(
        len: usize,
        lr: f64,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
        weight_decay: f64,
    ) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m, &self.v])?;
        self.t += 1;
        let exp = i32::try_from(self.t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(exp);
        let bc2 = 1.0 - self.beta2.powi(exp);

        for (((p, &g), m), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            *p -= self.lr * self.weight_decay * *p;
            *p -= self.lr * m_hat / (v_hat.sqrt() + self.epsilon);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
    }
}
```

### `adadelta.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct AdaDelta {
    pub rho: f64,
    pub epsilon: f64,
    sq_grad: Vec<f64>,
    sq_delta: Vec<f64>,
}

impl AdaDelta {
    pub fn new(len: usize, rho: f64, epsilon: f64) -> Self {
        Self {
            rho,
            epsilon,
            sq_grad: vec![0.0; len],
            sq_delta: vec![0.0; len],
        }
    }
}

impl Optimizer for AdaDelta {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.sq_grad, &self.sq_delta])?;
        for (((p, &g), eg), ed) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.sq_grad.iter_mut())
            .zip(self.sq_delta.iter_mut())
        {
            *eg = self.rho * *eg + (1.0 - self.rho) * g * g;
            let rms_g = (*eg + self.epsilon).sqrt();
            let rms_d = (*ed + self.epsilon).sqrt();
            let delta = -(rms_d / rms_g) * g;
            *ed = self.rho * *ed + (1.0 - self.rho) * delta * delta;
            *p += delta;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.sq_grad.fill(0.0);
        self.sq_delta.fill(0.0);
    }
}
```

### `nadam.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Nadam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl Nadam {
    pub fn new(len: usize, lr: f64, beta1: f64, beta2: f64, epsilon: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            epsilon,
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }
}

impl Optimizer for Nadam {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m, &self.v])?;
        self.t += 1;
        let exp = i32::try_from(self.t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(exp);
        let bc2 = 1.0 - self.beta2.powi(exp);

        for (((p, &g), m), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
            let m_nesterov = (self.beta1 * *m / bc1) + ((1.0 - self.beta1) * g / bc1);
            let v_hat = *v / bc2;
            *p -= self.lr * m_nesterov / (v_hat.sqrt() + self.epsilon);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
    }
}
```

### `lion.rs`

```rust
use super::Optimizer;

#[derive(Clone, Debug)]
pub struct Lion {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
    m: Vec<f64>,
}

impl Lion {
    pub fn new(len: usize, lr: f64, beta1: f64, beta2: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            weight_decay,
            m: vec![0.0; len],
        }
    }
}

impl Optimizer for Lion {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) -> Result<(), &'static str> {
        super::validate_lengths(params, grads, &[&self.m])?;
        for ((p, &g), m) in params.iter_mut().zip(grads.iter()).zip(self.m.iter_mut()) {
            let update_dir = self.beta1 * *m + (1.0 - self.beta1) * g;
            let sign = if update_dir > 0.0 {
                1.0
            } else if update_dir < 0.0 {
                -1.0
            } else {
                0.0
            };

            if self.weight_decay != 0.0 {
                *p -= self.lr * self.weight_decay * *p;
            }
            *p -= self.lr * sign;
            *m = self.beta2 * *m + (1.0 - self.beta2) * g;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.m.fill(0.0);
    }
}
```

## Integration Notes

- **Per-parameter state:** Instantiate one optimizer instance per weight/bias buffer so moment vectors match tensor shapes.
- **No panics:** Length mismatches return `Err(&'static str)` instead of asserting.
- **WGPU / CNN path:** For `GpuCnnTrainer`, mirror the persistent moment buffers in `wgpu` storage buffers and compute bias-correction factors on the host each step.