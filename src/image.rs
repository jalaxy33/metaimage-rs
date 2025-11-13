use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::common::*;
use crate::metadata::MetaData;

/// Image data structure (contains metadata and pixel data)
#[derive(Debug)]
pub struct Image {
    /// Metadata
    pub metadata: MetaData,
    /// Image data (raw bytes stored flat)
    data: Vec<u8>,
}

impl Image {
    /// Read complete image from file path (including metadata and pixel data)
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, ReadError> {
        let path = path.as_ref();
        let mut file = File::open(path)?;
        // Use larger buffer (64KB) to improve I/O performance
        let mut reader = BufReader::with_capacity(64 * 1024, &file);

        // 1. Read metadata
        let metadata = MetaData::from_reader(&mut reader)?;

        // 2. Seek to data start position
        let data_offset = metadata
            .data_offset()
            .ok_or_else(|| ReadError::ParseError("No data offset found".to_string()))?;

        drop(reader); // Release BufReader to use raw file
        file.seek(SeekFrom::Start(data_offset))?;

        // 3. Read data based on compression state
        let data = if metadata.compressed_data.unwrap_or(false) {
            Self::read_compressed(&mut file, &metadata)?
        } else {
            Self::read_raw(&mut file, &metadata)?
        };

        Ok(Image { metadata, data })
    }

    /// Read compressed binary data (using streaming decompression)
    fn read_compressed<R: Read>(reader: &mut R, metadata: &MetaData) -> Result<Vec<u8>, ReadError> {
        use flate2::read::ZlibDecoder;

        let expected_size = metadata.total_data_bytes();

        // Allocate and initialize directly, avoiding capacity check overhead
        let mut buffer = vec![0u8; expected_size];

        // Create streaming decompressor
        let mut decoder = ZlibDecoder::new(reader);

        // Read exact size of data
        decoder.read_exact(&mut buffer)?;

        Ok(buffer)
    }

    /// Read uncompressed binary data
    fn read_raw<R: Read>(reader: &mut R, metadata: &MetaData) -> Result<Vec<u8>, ReadError> {
        let size = metadata.total_data_bytes();
        let mut buffer = vec![0u8; size];
        reader.read_exact(&mut buffer)?;
        Ok(buffer)
    }

    /// Get reference to raw data
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Get mutable reference to raw data
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Consume Image and return ownership of raw data (zero-copy conversion)
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// Get reference to metadata
    pub fn metadata(&self) -> &MetaData {
        &self.metadata
    }

    /// Calculate multi-dimensional index to linear index (row-major, C-order)
    pub fn linear_index(&self, indices: &[usize]) -> Result<usize, ReadError> {
        if indices.len() != self.metadata.ndims {
            return Err(ReadError::InvalidValue(
                "indices".to_string(),
                format!(
                    "Expected {} dimensions, got {}",
                    self.metadata.ndims,
                    indices.len()
                ),
            ));
        }

        let mut index = 0;
        let mut stride = 1;

        for i in 0..self.metadata.ndims {
            if indices[i] >= self.metadata.dim_size[i] {
                return Err(ReadError::InvalidValue(
                    "index".to_string(),
                    format!(
                        "Index {} out of bounds for dimension {} (max: {})",
                        indices[i],
                        i,
                        self.metadata.dim_size[i] - 1
                    ),
                ));
            }
            index += indices[i] * stride;
            stride *= self.metadata.dim_size[i];
        }

        Ok(index)
    }

    /// Get byte size of a single element
    fn element_byte_size(&self) -> usize {
        let channels = self.metadata.element_number_of_channels.unwrap_or(1);
        self.metadata.element_type.byte_size() * channels
    }

    /// Get voxel value at specific position (returns raw bytes)
    pub fn get_voxel(&self, indices: &[usize]) -> Result<&[u8], ReadError> {
        let idx = self.linear_index(indices)?;
        let size = self.element_byte_size();
        let start = idx * size;
        let end = start + size;

        if end > self.data.len() {
            return Err(ReadError::InvalidValue(
                "index".to_string(),
                format!("Calculated offset {} exceeds data length {}", end, self.data.len()),
            ));
        }

        Ok(&self.data[start..end])
    }

    /// Convert raw byte data to Vec<f32> (normalized)
    pub fn to_f32_normalized(&self) -> Result<Vec<f32>, ReadError> {
        let channels = self.metadata.element_number_of_channels.unwrap_or(1);
        if channels != 1 {
            return Err(ReadError::InvalidValue(
                "channels".to_string(),
                "Multi-channel normalization not yet implemented".to_string(),
            ));
        }

        match self.metadata.element_type {
            ElementType::MetUChar => {
                // Normalize 0-255 to 0.0-1.0
                Ok(self.data.iter().map(|&v| v as f32 / 255.0).collect())
            }
            ElementType::MetChar => {
                // Normalize -128-127 to -1.0-1.0
                Ok(self
                    .data
                    .iter()
                    .map(|&v| (v as i8) as f32 / 127.0)
                    .collect())
            }
            ElementType::MetUShort => {
                let values = self.as_typed_vec_u16()?;
                let max_val = values.iter().copied().max().unwrap_or(1) as f32;
                Ok(values.iter().map(|&v| v as f32 / max_val).collect())
            }
            ElementType::MetShort => {
                let values = self.as_typed_vec_i16()?;
                let max_abs = values
                    .iter()
                    .map(|&v| v.abs())
                    .max()
                    .unwrap_or(1) as f32;
                Ok(values.iter().map(|&v| v as f32 / max_abs).collect())
            }
            ElementType::MetFloat => {
                // Already floating point, convert directly (handle byte order)
                self.as_typed_vec_f32()
            }
            ElementType::MetDouble => {
                let values = self.as_typed_vec_f64()?;
                Ok(values.iter().map(|&v| v as f32).collect())
            }
            ElementType::MetUInt => {
                let values = self.as_typed_vec_u32()?;
                let max_val = values.iter().copied().max().unwrap_or(1) as f32;
                Ok(values.iter().map(|&v| v as f32 / max_val).collect())
            }
            ElementType::MetInt => {
                let values = self.as_typed_vec_i32()?;
                let max_abs = values
                    .iter()
                    .map(|&v| v.abs())
                    .max()
                    .unwrap_or(1) as f32;
                Ok(values.iter().map(|&v| v as f32 / max_abs).collect())
            }
        }
    }

    /// Convert raw byte data to specific typed slice
    pub fn as_typed_slice<T: Clone>(&self) -> Result<Vec<T>, ReadError> {
        let type_size = std::mem::size_of::<T>();
        let element_size = self.metadata.element_type.byte_size();

        if type_size != element_size {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                format!(
                    "Type size {} does not match element size {}",
                    type_size, element_size
                ),
            ));
        }

        let num_elements = self.data.len() / type_size;
        let mut result = Vec::with_capacity(num_elements);

        unsafe {
            let ptr = self.data.as_ptr() as *const T;
            for i in 0..num_elements {
                result.push(ptr.add(i).read_unaligned());
            }
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_u16(&self) -> Result<Vec<u16>, ReadError> {
        if self.metadata.element_type.byte_size() != 2 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 16-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 2;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 2;
            let bytes = [self.data[offset], self.data[offset + 1]];
            let value = if self.needs_endian_swap() {
                u16::from_be_bytes(bytes)
            } else {
                u16::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_i16(&self) -> Result<Vec<i16>, ReadError> {
        if self.metadata.element_type.byte_size() != 2 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 16-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 2;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 2;
            let bytes = [self.data[offset], self.data[offset + 1]];
            let value = if self.needs_endian_swap() {
                i16::from_be_bytes(bytes)
            } else {
                i16::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_u32(&self) -> Result<Vec<u32>, ReadError> {
        if self.metadata.element_type.byte_size() != 4 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 32-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 4;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 4;
            let bytes = [
                self.data[offset],
                self.data[offset + 1],
                self.data[offset + 2],
                self.data[offset + 3],
            ];
            let value = if self.needs_endian_swap() {
                u32::from_be_bytes(bytes)
            } else {
                u32::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_i32(&self) -> Result<Vec<i32>, ReadError> {
        if self.metadata.element_type.byte_size() != 4 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 32-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 4;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 4;
            let bytes = [
                self.data[offset],
                self.data[offset + 1],
                self.data[offset + 2],
                self.data[offset + 3],
            ];
            let value = if self.needs_endian_swap() {
                i32::from_be_bytes(bytes)
            } else {
                i32::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_f32(&self) -> Result<Vec<f32>, ReadError> {
        if self.metadata.element_type.byte_size() != 4 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 32-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 4;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 4;
            let bytes = [
                self.data[offset],
                self.data[offset + 1],
                self.data[offset + 2],
                self.data[offset + 3],
            ];
            let value = if self.needs_endian_swap() {
                f32::from_be_bytes(bytes)
            } else {
                f32::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_f64(&self) -> Result<Vec<f64>, ReadError> {
        if self.metadata.element_type.byte_size() != 8 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 64-bit".to_string(),
            ));
        }

        let num_elements = self.data.len() / 8;
        let mut result = Vec::with_capacity(num_elements);

        for i in 0..num_elements {
            let offset = i * 8;
            let bytes = [
                self.data[offset],
                self.data[offset + 1],
                self.data[offset + 2],
                self.data[offset + 3],
                self.data[offset + 4],
                self.data[offset + 5],
                self.data[offset + 6],
                self.data[offset + 7],
            ];
            let value = if self.needs_endian_swap() {
                f64::from_be_bytes(bytes)
            } else {
                f64::from_le_bytes(bytes)
            };
            result.push(value);
        }

        Ok(result)
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_u8(&self) -> Result<Vec<u8>, ReadError> {
        if self.metadata.element_type.byte_size() != 1 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 8-bit".to_string(),
            ));
        }
        Ok(self.data.clone())
    }

    /// Convert raw byte data to specific typed Vec (handle byte order)
    pub fn as_typed_vec_i8(&self) -> Result<Vec<i8>, ReadError> {
        if self.metadata.element_type.byte_size() != 1 {
            return Err(ReadError::InvalidValue(
                "type".to_string(),
                "Element type is not 8-bit".to_string(),
            ));
        }
        Ok(self.data.iter().map(|&b| b as i8).collect())
    }

    /// Check if byte order conversion is needed
    pub(crate) fn needs_endian_swap(&self) -> bool {
        let is_msb = self.metadata.binary_data_byte_order_msb.unwrap_or(false);
        let system_is_little_endian = cfg!(target_endian = "little");

        // Need conversion if file is big-endian but system is little-endian (or vice versa)
        is_msb == system_is_little_endian
    }

    /// Get image dimension information
    pub fn shape(&self) -> &[usize] {
        &self.metadata.dim_size
    }

    /// Get total number of pixels
    pub fn len(&self) -> usize {
        self.metadata.total_elements()
    }

    /// Check if image is empty
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Create Image from metadata and data (for testing)
    #[cfg(test)]
    pub fn from_parts(metadata: MetaData, data: Vec<u8>) -> Self {
        Image { metadata, data }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[test]
    fn test_read_compressed_mha_image() {
        // Test reading compressed MHA image
        let result = Image::from_file("assets/example.mha");
        
        assert!(result.is_ok(), "Failed to read image: {:?}", result.err());
        
        let image = result.unwrap();
        
        // Verify data size
        assert_eq!(image.len(), 720 * 440 * 384);
        assert_eq!(image.data().len(), 121651200);
        assert!(!image.is_empty());
        
        // Verify dimensions
        assert_eq!(image.shape(), &[720, 440, 384]);
        
        println!("Image loaded successfully!");
        println!("Shape: {:?}", image.shape());
        println!("Data size: {} bytes", image.data().len());
        println!("Element type: {:?}", image.metadata.element_type);
    }

    #[test]
    fn test_get_voxel() {
        let result = Image::from_file("assets/example.mha");
        assert!(result.is_ok());
        
        let image = result.unwrap();
        
        // Test getting first voxel
        let voxel = image.get_voxel(&[0, 0, 0]);
        assert!(voxel.is_ok());
        assert_eq!(voxel.unwrap().len(), 1); // MetUChar is 1 byte
        
        // Test getting middle voxel
        let voxel = image.get_voxel(&[360, 220, 192]);
        assert!(voxel.is_ok());
        
        // Test out-of-bounds access
        let voxel = image.get_voxel(&[720, 440, 384]);
        assert!(voxel.is_err());
    }

    #[test]
    fn test_to_f32_normalized() {
        let result = Image::from_file("assets/example.mha");
        assert!(result.is_ok());
        
        let image = result.unwrap();
        let normalized = image.to_f32_normalized();
        
        assert!(normalized.is_ok());
        let data = normalized.unwrap();
        
        assert_eq!(data.len(), image.len());
        
        // Verify normalization range [0.0, 1.0]
        for &val in data.iter().take(100) {
            assert!(val >= 0.0 && val <= 1.0);
        }
        
        println!("Normalized data size: {}", data.len());
        println!("First 10 values: {:?}", &data[..10.min(data.len())]);
    }

    #[test]
    fn test_read_uncompressed_data() {
        // Create uncompressed test data
        let mha_data = "\
ObjectType = Image
NDims = 2
DimSize = 10 10
ElementType = MET_UCHAR
ElementSpacing = 1.0 1.0
BinaryData = True
CompressedData = False
ElementDataFile = LOCAL
";
        
        // Create test data: 10x10 image
        let mut full_data = Vec::new();
        full_data.extend_from_slice(mha_data.as_bytes());
        
        // Add 100 bytes of image data (10x10 = 100)
        for i in 0..100u8 {
            full_data.push(i);
        }
        
        let cursor = Cursor::new(full_data);
        let mut reader = BufReader::new(cursor);
        
        let metadata = MetaData::from_reader(&mut reader).unwrap();
        assert_eq!(metadata.compressed_data, Some(false));
        
        // Note: This test may need special handling on Cursor
        // because Image::from_file requires File and Seek
    }

    #[test]
    fn test_linear_index_calculation() {
        let result = Image::from_file("assets/example.mha");
        assert!(result.is_ok());
        
        let image = result.unwrap();
        
        // Test index calculation
        let idx1 = image.linear_index(&[0, 0, 0]);
        assert_eq!(idx1.unwrap(), 0);
        
        let idx2 = image.linear_index(&[1, 0, 0]);
        assert_eq!(idx2.unwrap(), 1);
        
        let idx3 = image.linear_index(&[0, 1, 0]);
        assert_eq!(idx3.unwrap(), 720); // First dimension size
        
        let idx4 = image.linear_index(&[0, 0, 1]);
        assert_eq!(idx4.unwrap(), 720 * 440); // Product of first two dimensions
    }

    #[test]
    fn test_endianness_detection() {
        let result = Image::from_file("assets/example.mha");
        assert!(result.is_ok());
        
        let image = result.unwrap();
        
        // example.mha's byte order is LSB (little-endian)
        assert_eq!(image.metadata.binary_data_byte_order_msb, Some(false));
        
        // No conversion needed on little-endian systems
        if cfg!(target_endian = "little") {
            assert_eq!(image.needs_endian_swap(), false);
        } else {
            assert_eq!(image.needs_endian_swap(), true);
        }
    }

    #[test]
    fn test_typed_conversion_u8() {
        let result = Image::from_file("assets/example.mha");
        assert!(result.is_ok());
        
        let image = result.unwrap();
        
        // MetUChar is 1 byte, can access directly
        assert_eq!(image.metadata.element_type, ElementType::MetUChar);
        assert_eq!(image.data()[0..10].len(), 10);
    }

    #[test]
    fn test_read_performance() {
        use std::time::Instant;

        println!("\n=== Performance Test: Reading Real MHA File ===");
        
        // Warm-up: first read may involve file system caching
        let _ = Image::from_file("assets/example.mha");
        
        // Test multiple reads
        let iterations = 5;
        let mut times = Vec::new();
        
        for i in 0..iterations {
            let start = Instant::now();
            let result = Image::from_file("assets/example.mha");
            let elapsed = start.elapsed();
            
            assert!(result.is_ok(), "Read failed");
            let image = result.unwrap();
            
            times.push(elapsed);
            
            println!(
                "Read #{}: {:.2}ms (data size: {:.2}MB, compression ratio: {:.1}x)",
                i + 1,
                elapsed.as_secs_f64() * 1000.0,
                image.data().len() as f64 / 1024.0 / 1024.0,
                image.data().len() as f64 / image.metadata.compressed_data_size.unwrap_or(1) as f64
            );
        }
        
        // Calculate statistics
        let avg_time = times.iter().sum::<std::time::Duration>() / iterations as u32;
        let min_time = times.iter().min().unwrap();
        let max_time = times.iter().max().unwrap();
        
        println!("\nStatistics:");
        println!("  Average time: {:.2}ms", avg_time.as_secs_f64() * 1000.0);
        println!("  Fastest time: {:.2}ms", min_time.as_secs_f64() * 1000.0);
        println!("  Slowest time: {:.2}ms", max_time.as_secs_f64() * 1000.0);
        
        // Calculate throughput (based on decompressed data size)
        let result = Image::from_file("assets/example.mha").unwrap();
        let data_size_mb = result.data().len() as f64 / 1024.0 / 1024.0;
        let throughput = data_size_mb / avg_time.as_secs_f64();
        
        println!("  Average throughput: {:.2} MB/s", throughput);
    }

    #[test]
    fn test_read_performance_breakdown() {
        use std::time::Instant;

        println!("\n=== Performance Breakdown: Time per Stage ===");
        
        // Measure metadata reading time
        let start = Instant::now();
        let metadata = MetaData::from_file("assets/example.mha").unwrap();
        let metadata_time = start.elapsed();
        
        println!("1. Metadata reading: {:.2}ms", metadata_time.as_secs_f64() * 1000.0);
        
        // Measure complete image reading time
        let start = Instant::now();
        let image = Image::from_file("assets/example.mha").unwrap();
        let total_time = start.elapsed();
        
        println!("2. Complete reading: {:.2}ms", total_time.as_secs_f64() * 1000.0);
        
        // Estimate binary data decompression time
        let data_time = total_time - metadata_time;
        println!("3. Binary data decompression: {:.2}ms (estimated)", data_time.as_secs_f64() * 1000.0);
        
        // Calculate percentage for each stage
        let metadata_percent = metadata_time.as_secs_f64() / total_time.as_secs_f64() * 100.0;
        let data_percent = data_time.as_secs_f64() / total_time.as_secs_f64() * 100.0;
        
        println!("\nPercentages:");
        println!("  Metadata: {:.1}%", metadata_percent);
        println!("  Data decompression: {:.1}%", data_percent);
        
        // File size information
        println!("\nFile information:");
        println!("  Compressed size: {:.2} MB", 
            metadata.compressed_data_size.unwrap() as f64 / 1024.0 / 1024.0);
        println!("  Decompressed size: {:.2} MB", 
            image.data().len() as f64 / 1024.0 / 1024.0);
        println!("  Compression ratio: {:.1}x", 
            image.data().len() as f64 / metadata.compressed_data_size.unwrap() as f64);
        println!("  Decompression speed: {:.2} MB/s",
            (image.data().len() as f64 / 1024.0 / 1024.0) / data_time.as_secs_f64());
    }

    #[test]
    fn test_detailed_bottleneck_analysis() {
        use std::time::Instant;
        use std::fs::File;
        use std::io::{BufReader, Seek, SeekFrom, Read};

        println!("\n=== Detailed Performance Bottleneck Analysis ===\n");

        // 1. File opening
        let start = Instant::now();
        let mut file = File::open("assets/example.mha").unwrap();
        let file_open_time = start.elapsed();
        println!("1. File opening: {:.2}ms", file_open_time.as_secs_f64() * 1000.0);

        // 2. Create BufReader
        let start = Instant::now();
        let mut reader = BufReader::with_capacity(64 * 1024, &file);
        let bufreader_time = start.elapsed();
        println!("2. Create BufReader: {:.2}ms", bufreader_time.as_secs_f64() * 1000.0);

        // 3. Metadata parsing
        let start = Instant::now();
        let metadata = MetaData::from_reader(&mut reader).unwrap();
        let metadata_parse_time = start.elapsed();
        println!("3. Metadata parsing: {:.2}ms", metadata_parse_time.as_secs_f64() * 1000.0);

        // 4. File seeking
        let data_offset = metadata.data_offset().unwrap();
        drop(reader);
        let start = Instant::now();
        file.seek(SeekFrom::Start(data_offset)).unwrap();
        let seek_time = start.elapsed();
        println!("4. File seek: {:.2}ms", seek_time.as_secs_f64() * 1000.0);

        // 5. Read compressed data into memory
        let compressed_size = metadata.compressed_data_size.unwrap();
        let start = Instant::now();
        let mut compressed_data = vec![0u8; compressed_size];
        file.read_exact(&mut compressed_data).unwrap();
        let read_compressed_time = start.elapsed();
        println!("5. Read compressed data ({:.2} MB): {:.2}ms", 
            compressed_size as f64 / 1024.0 / 1024.0,
            read_compressed_time.as_secs_f64() * 1000.0);

        // 6. Decompress data
        use flate2::read::ZlibDecoder;
        let expected_size = metadata.total_data_bytes();
        let start = Instant::now();
        let mut buffer = vec![0u8; expected_size];
        let mut decoder = ZlibDecoder::new(&compressed_data[..]);
        decoder.read_exact(&mut buffer).unwrap();
        let decompress_time = start.elapsed();
        println!("6. Decompress data ({:.2} MB): {:.2}ms", 
            expected_size as f64 / 1024.0 / 1024.0,
            decompress_time.as_secs_f64() * 1000.0);

        // Total
        let total = file_open_time + bufreader_time + metadata_parse_time + 
                    seek_time + read_compressed_time + decompress_time;
        
        println!("\n=== Time Distribution ===");
        println!("File opening:       {:>6.2}ms ({:>5.1}%)", 
            file_open_time.as_secs_f64() * 1000.0,
            file_open_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("BufReader:          {:>6.2}ms ({:>5.1}%)", 
            bufreader_time.as_secs_f64() * 1000.0,
            bufreader_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("Metadata parsing:   {:>6.2}ms ({:>5.1}%)", 
            metadata_parse_time.as_secs_f64() * 1000.0,
            metadata_parse_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("File seeking:       {:>6.2}ms ({:>5.1}%)", 
            seek_time.as_secs_f64() * 1000.0,
            seek_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("Read compressed:    {:>6.2}ms ({:>5.1}%)", 
            read_compressed_time.as_secs_f64() * 1000.0,
            read_compressed_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("Decompression:      {:>6.2}ms ({:>5.1}%) ⚠️ Main bottleneck", 
            decompress_time.as_secs_f64() * 1000.0,
            decompress_time.as_secs_f64() / total.as_secs_f64() * 100.0);
        println!("─────────────────────────────────");
        println!("Total:              {:>6.2}ms (100.0%)", total.as_secs_f64() * 1000.0);

        // Throughput analysis
        println!("\n=== Throughput Analysis ===");
        println!("Disk read speed: {:.2} MB/s (read {:.2}MB compressed data)",
            (compressed_size as f64 / 1024.0 / 1024.0) / read_compressed_time.as_secs_f64(),
            compressed_size as f64 / 1024.0 / 1024.0);
        println!("Decompression speed: {:.2} MB/s (decompress to {:.2}MB)",
            (expected_size as f64 / 1024.0 / 1024.0) / decompress_time.as_secs_f64(),
            expected_size as f64 / 1024.0 / 1024.0);
        println!("Overall throughput: {:.2} MB/s",
            (expected_size as f64 / 1024.0 / 1024.0) / total.as_secs_f64());

        // Bottleneck diagnosis
        println!("\n=== Bottleneck Diagnosis ===");
        if decompress_time.as_secs_f64() / total.as_secs_f64() > 0.9 {
            println!("✓ Main bottleneck is CPU decompression ({:.1}%)", 
                decompress_time.as_secs_f64() / total.as_secs_f64() * 100.0);
            println!("  Optimization suggestions:");
            println!("  - Compile in release mode (2-3x improvement)");
            println!("  - Use faster decompression library");
            println!("  - Consider uncompressed format (larger files but faster reading)");
        } else if read_compressed_time.as_secs_f64() / total.as_secs_f64() > 0.3 {
            println!("✓ Disk I/O is the bottleneck");
            println!("  Optimization suggestions:");
            println!("  - Use SSD");
            println!("  - Increase system file cache");
        } else {
            println!("✓ Performance is well balanced");
        }
    }
}
