use ndarray::ArrayD;
use std::fmt::Display;

/// Print basic information of ndarray
pub fn print_array_info<T>(arr: &ArrayD<T>, label: &str)
where
    T: Display + Ord + Copy,
{
    println!("\n{}", label);
    println!("  Shape: {:?}", arr.shape());
    println!("  Dimensions: {}", arr.ndim());
    println!("  Total elements: {}", arr.len());
    
    if let (Some(min), Some(max)) = (arr.iter().min(), arr.iter().max()) {
        println!("  Value range: {} to {}", min, max);
    }
}

/// Print statistics of a specific frame
pub fn print_frame_stats<T>(arr: &ArrayD<T>, frame_idx: usize, label: &str)
where
    T: Display + Ord + Copy + Into<f64>,
{
    if arr.ndim() < 3 {
        println!("Error: Array must be at least 3D to extract frames");
        return;
    }
    
    if frame_idx >= arr.shape()[0] {
        println!("Error: Frame index {} out of bounds (max: {})", 
                 frame_idx, arr.shape()[0] - 1);
        return;
    }
    
    // Get slice of the specified frame
    let frame = arr.index_axis(ndarray::Axis(0), frame_idx);
    
    // Calculate statistics
    let mut min_val = None;
    let mut max_val = None;
    let mut sum: f64 = 0.0;
    let mut count: usize = 0;
    
    for &val in frame.iter() {
        min_val = Some(match min_val {
            None => val,
            Some(m) => if val < m { val } else { m },
        });
        max_val = Some(match max_val {
            None => val,
            Some(m) => if val > m { val } else { m },
        });
        sum += val.into();
        count += 1;
    }
    
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    
    // Calculate standard deviation
    let mut var_sum = 0.0;
    for &val in frame.iter() {
        let diff = val.into() - mean;
        var_sum += diff * diff;
    }
    let std_dev = if count > 0 { 
        (var_sum / count as f64).sqrt() 
    } else { 
        0.0 
    };
    
    println!("{}", label);
    if let (Some(min), Some(max)) = (min_val, max_val) {
        println!("    min={}, max={}, mean={:.2}, std={:.2}", 
                 min, max, mean, std_dev);
    }
}

/// Generate ASCII art preview of a frame
pub fn frame_to_ascii<T>(
    arr: &ArrayD<T>, 
    frame_idx: usize, 
    downsample_y: usize,
    downsample_x: usize,
    max_width: usize,
) -> String
where
    T: Copy + Into<f64>,
{
    if arr.ndim() < 3 {
        return "Error: Array must be at least 3D".to_string();
    }
    
    if frame_idx >= arr.shape()[0] {
        return format!("Error: Frame {} out of bounds", frame_idx);
    }
    
    // ASCII characters from dark to bright
    let chars = " .:-=+*#%@";
    
    let frame = arr.index_axis(ndarray::Axis(0), frame_idx);
    let height = frame.shape()[0];
    let width = frame.shape()[1];
    
    let mut result = String::new();
    
    // Find data range for normalization
    let mut min_val = f64::MAX;
    let mut max_val = f64::MIN;
    for &val in frame.iter() {
        let v: f64 = val.into();
        min_val = min_val.min(v);
        max_val = max_val.max(v);
    }
    
    let range = max_val - min_val;
    if range == 0.0 {
        return "Error: All values are the same".to_string();
    }
    
    // Generate ASCII art
    for y in (0..height).step_by(downsample_y) {
        let mut line = String::new();
        let mut char_count = 0;
        
        for x in (0..width).step_by(downsample_x) {
            if char_count >= max_width {
                break;
            }
            
            let val: f64 = frame[[y, x]].into();
            let normalized = (val - min_val) / range;
            let idx = (normalized * (chars.len() - 1) as f64) as usize;
            let idx = idx.min(chars.len() - 1);
            
            line.push(chars.chars().nth(idx).unwrap());
            char_count += 1;
        }
        
        result.push_str(&line);
        result.push('\n');
    }
    
    result
}

/// Print statistics of the first N frames
pub fn print_first_n_frames<T>(arr: &ArrayD<T>, n: usize)
where
    T: Display + Ord + Copy + Into<f64>,
{
    if arr.ndim() < 3 {
        println!("Error: Array must be at least 3D");
        return;
    }
    
    let num_frames = arr.shape()[0];
    let frames_to_print = n.min(num_frames);
    
    println!("\nFrame Statistics (first {} of {} frames):", frames_to_print, num_frames);
    for i in 0..frames_to_print {
        print_frame_stats(arr, i, &format!("  Frame {:3}", i));
    }
}

/// Print ASCII preview (first few frames)
pub fn print_ascii_preview<T>(
    arr: &ArrayD<T>, 
    num_frames: usize,
    downsample_y: usize,
    downsample_x: usize,
    max_width: usize,
)
where
    T: Copy + Into<f64>,
{
    if arr.ndim() < 3 {
        println!("Error: Array must be at least 3D");
        return;
    }
    
    let total_frames = arr.shape()[0];
    let frames_to_show = num_frames.min(total_frames);
    
    println!("\nASCII Preview (downsampled {}x{}, max width {}):", 
             downsample_y, downsample_x, max_width);
    
    for i in 0..frames_to_show {
        println!("\nFrame {}:", i);
        let ascii = frame_to_ascii(arr, i, downsample_y, downsample_x, max_width);
        print!("{}", ascii);
    }
}

/// Save a single frame as an image file (PNG format)
/// 
/// This feature requires the `display` feature to be enabled
/// 
/// # Arguments
/// - `arr`: 3D ndarray (shape: [Z, Y, X])
/// - `frame_idx`: Frame index to save
/// - `output_path`: Output file path (e.g., "frame_0.png")
/// 
/// # Returns
/// - `Ok(())` on success
/// - `Err` on failure (frame index out of bounds or save failed)
#[cfg(feature = "display")]
pub fn save_frame_as_image<T>(
    arr: &ArrayD<T>,
    frame_idx: usize,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>>
where
    T: Copy + Into<f64>,
{
    use image::ImageBuffer;
    
    if arr.ndim() < 3 {
        return Err("Array must be at least 3D".into());
    }
    
    if frame_idx >= arr.shape()[0] {
        return Err(format!("Frame index {} out of bounds (max: {})", 
                          frame_idx, arr.shape()[0] - 1).into());
    }
    
    let frame = arr.index_axis(ndarray::Axis(0), frame_idx);
    let height = frame.shape()[0] as u32;
    let width = frame.shape()[1] as u32;
    
    // Find data range for normalization
    let mut min_val = f64::MAX;
    let mut max_val = f64::MIN;
    for &val in frame.iter() {
        let v: f64 = val.into();
        min_val = min_val.min(v);
        max_val = max_val.max(v);
    }
    
    let range = max_val - min_val;
    
    // Create grayscale image
    let img = ImageBuffer::from_fn(width, height, |x, y| {
        let val: f64 = frame[[y as usize, x as usize]].into();
        
        // Normalize to 0-255
        let normalized = if range > 0.0 {
            ((val - min_val) / range * 255.0) as u8
        } else {
            0u8
        };
        
        image::Luma([normalized])
    });
    
    // Save image
    img.save(output_path)?;
    
    Ok(())
}

/// Save first N frames as image files
/// 
/// This feature requires the `display` feature to be enabled
/// 
/// # Arguments
/// - `arr`: 3D ndarray
/// - `num_frames`: Number of frames to save
/// - `output_dir`: Output directory path
/// - `prefix`: Filename prefix (e.g., "frame")
/// 
/// # Returns
/// List of successfully saved file paths
#[cfg(feature = "display")]
pub fn save_frames_as_images<T>(
    arr: &ArrayD<T>,
    num_frames: usize,
    output_dir: &str,
    prefix: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>>
where
    T: Copy + Into<f64>,
{
    use std::fs;
    
    // Create output directory if it doesn't exist
    fs::create_dir_all(output_dir)?;
    
    let total_frames = arr.shape()[0];
    let frames_to_save = num_frames.min(total_frames);
    
    let mut saved_paths = Vec::new();
    
    for i in 0..frames_to_save {
        let filename = format!("{}_{:04}.png", prefix, i);
        let filepath = format!("{}/{}", output_dir, filename);
        
        save_frame_as_image(arr, i, &filepath)?;
        saved_paths.push(filepath);
        
        println!("  Saved: {}", filename);
    }
    
    Ok(saved_paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array;
    
    #[test]
    fn test_print_array_info() {
        let arr = Array::from_shape_vec(
            vec![2, 3, 4],
            (0..24u8).collect(),
        ).unwrap().into_dyn();
        
        // This test just ensures it doesn't panic
        print_array_info(&arr, "Test Array");
    }
    
    #[test]
    fn test_frame_stats() {
        let arr = Array::from_shape_vec(
            vec![3, 4, 5],
            (0..60u8).collect(),
        ).unwrap().into_dyn();
        
        print_frame_stats(&arr, 0, "Frame 0");
    }
    
    #[test]
    fn test_ascii_generation() {
        let arr = Array::from_shape_vec(
            vec![2, 10, 10],
            (0..200u8).collect(),
        ).unwrap().into_dyn();
        
        let ascii = frame_to_ascii(&arr, 0, 1, 1, 80);
        assert!(!ascii.is_empty());
        assert!(ascii.contains('\n'));
    }
}
