// Common module (error types, element types, etc.)
pub mod common;

// Metadata module
pub mod metadata;

// Image data module
pub mod image;

// ndarray conversion module
pub mod conversion;

// Display and debugging utilities (requires display feature)
#[cfg(feature = "display")]
pub mod display;

// Re-export main types for convenience
pub use common::{ElementType, ReadError};
pub use image::Image;
pub use metadata::MetaData;
pub use conversion::{
    to_ndarray, to_ndarray_auto,
    into_ndarray_u8, into_ndarray_u16, into_ndarray_i16, 
    into_ndarray_f32, into_ndarray_f64
};


