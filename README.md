# MetaImage Reader written in Rust

A Rust library for reading and processing MetaImage (.mha/.mhd) files, commonly used in medical imaging. This library provides efficient parsing, data handling, and conversion to ndarray format for further analysis.

## Usage

```rust
use metaimage_rs::Image;
use metaimage_rs::into_ndarray_u8;
use ndarray::ArrayD;

// Efficient conversion: move data ownership
let img = Image::from_file("path/to/image.mha")?;
let array: ArrayD<u8> = into_ndarray_u8(&img)?;  

// Copy conversion: duplicate data
let img_ = Image::from_file("path/to/image.mha")?;
let array_copy: ArrayD<u8> = img_.to_ndarray()?;
```
