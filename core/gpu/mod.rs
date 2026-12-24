pub mod cnn;
pub mod gpt;
pub mod gpt_shaders;
pub mod helpers;
pub mod layer0;
pub mod shaders;

pub use cnn::GpuCnnTrainer;
pub use gpt::GpuGptTrainer;
pub use layer0::GpuLayer0Trainer;
