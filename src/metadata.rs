use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek};
use std::path::Path;

use crate::common::*;

/// File metadata structure
#[derive(Debug)]
pub struct MetaData {
    // === Required fields ===
    /// Object type (typically "Image")
    pub object_type: String,
    /// Number of dimensions
    pub ndims: usize,
    /// Size of each dimension
    pub dim_size: Vec<usize>,
    /// Element data type
    pub element_type: ElementType,
    /// Element spacing (per dimension)
    pub element_spacing: Vec<f64>,
    /// Whether data is in binary format
    pub binary_data: bool,
    /// Data file location (LOCAL means in current file)
    pub element_data_file: String,

    // === Common optional fields ===
    /// Binary data byte order (true = MSB/big-endian, false = LSB/little-endian)
    pub binary_data_byte_order_msb: Option<bool>,
    /// Whether data is compressed
    pub compressed_data: Option<bool>,
    /// Compressed data size
    pub compressed_data_size: Option<usize>,
    /// Transform matrix (typically 3x3 or 4x4)
    pub transform_matrix: Option<Vec<f64>>,
    /// Offset
    pub offset: Option<Vec<f64>>,
    /// Center of rotation
    pub center_of_rotation: Option<Vec<f64>>,
    /// Anatomical orientation
    pub anatomical_orientation: Option<String>,
    /// Number of channels per element
    pub element_number_of_channels: Option<usize>,

    // === Custom fields ===
    /// User-defined custom fields
    pub custom_fields: HashMap<String, String>,

    // === Internal state ===
    /// Binary data start position in file (byte offset)
    pub(crate) data_offset: Option<u64>,
}

impl MetaData {
    /// Create a new empty metadata structure
    fn new() -> Self {
        MetaData {
            object_type: String::new(),
            ndims: 0,
            dim_size: Vec::new(),
            element_type: ElementType::MetUChar,
            element_spacing: Vec::new(),
            binary_data: false,
            element_data_file: String::new(),
            binary_data_byte_order_msb: None,
            compressed_data: None,
            compressed_data_size: None,
            transform_matrix: None,
            offset: None,
            center_of_rotation: None,
            anatomical_orientation: None,
            element_number_of_channels: None,
            custom_fields: HashMap::new(),
            data_offset: None,
        }
    }

    /// Create simple metadata for testing (test only)
    #[cfg(test)]
    pub fn new_for_test(dim_size: Vec<usize>, element_type: ElementType) -> Self {
        let ndims = dim_size.len();
        MetaData {
            object_type: "Image".to_string(),
            ndims,
            dim_size: dim_size.clone(),
            element_type,
            element_spacing: vec![1.0; ndims],
            binary_data: true,
            element_data_file: "LOCAL".to_string(),
            binary_data_byte_order_msb: Some(false), // Little-endian
            compressed_data: Some(false),
            compressed_data: Some(false),
            compressed_data_size: None,
            transform_matrix: None,
            offset: None,
            center_of_rotation: None,
            anatomical_orientation: None,
            element_number_of_channels: Some(1),
            custom_fields: HashMap::new(),
            data_offset: Some(0),
        }
    }

    /// Read file header metadata from file path
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, ReadError> {
        let file = File::open(path)?;

        let mut reader = BufReader::new(file);
        Self::from_reader(&mut reader)
    }

    /// Read file header metadata from BufReader
    pub fn from_reader<R: Read + Seek>(reader: &mut BufReader<R>) -> Result<Self, ReadError> {
        let mut metadata = MetaData::new();
        let mut line_buffer = String::new();

        loop {
            line_buffer.clear();
            let bytes_read = reader.read_line(&mut line_buffer)?;

            // End of file
            if bytes_read == 0 {
                break;
            }

            let line = line_buffer.trim();

            // Skip empty lines
            if line.is_empty() {
                continue;
            }

            // Parse key-value pairs
            if let Some((key, value)) = parse_key_value(line) {
                // Check if reached data section
                if key == "ElementDataFile" {
                    metadata.element_data_file = value.to_string();
                    
                    // If LOCAL, record current position as data start
                    if value.trim().eq_ignore_ascii_case("LOCAL") {
                        metadata.data_offset = Some(reader.stream_position()?);
                    }
                    break;
                }

                // Dispatch to different parsing logic based on key name
                metadata.parse_field(&key, &value)?;
            }
        }

        // Validate required fields
        metadata.validate()?;

        Ok(metadata)
    }

    /// Parse a single field
    fn parse_field(&mut self, key: &str, value: &str) -> Result<(), ReadError> {
        match key {
            // Required fields
            "ObjectType" => {
                self.object_type = value.to_string();
            }
            "NDims" => {
                self.ndims = value.trim().parse()?;
            }
            "DimSize" => {
                self.dim_size = parse_usize_array(value)?;
            }
            "ElementType" => {
                self.element_type = ElementType::from_str(value)?;
            }
            "ElementSpacing" => {
                self.element_spacing = parse_f64_array(value)?;
            }
            "BinaryData" => {
                self.binary_data = parse_bool(value)?;
            }

            // Optional fields
            "BinaryDataByteOrderMSB" => {
                self.binary_data_byte_order_msb = Some(parse_bool(value)?);
            }
            "CompressedData" => {
                self.compressed_data = Some(parse_bool(value)?);
            }
            "CompressedDataSize" => {
                self.compressed_data_size = Some(value.trim().parse()?);
            }
            "TransformMatrix" => {
                self.transform_matrix = Some(parse_f64_array(value)?);
            }
            "Offset" => {
                self.offset = Some(parse_f64_array(value)?);
            }
            "CenterOfRotation" => {
                self.center_of_rotation = Some(parse_f64_array(value)?);
            }
            "AnatomicalOrientation" => {
                self.anatomical_orientation = Some(value.to_string());
            }
            "ElementNumberOfChannels" => {
                self.element_number_of_channels = Some(value.trim().parse()?);
            }
            "Kinds" => {
                // Store Kinds field as custom field as well
                self.custom_fields.insert(key.to_string(), value.to_string());
            }

            // Unknown fields, store as custom fields
            _ => {
                self.custom_fields.insert(key.to_string(), value.to_string());
            }
        }

        Ok(())
    }

    /// Validate that all required fields are populated
    fn validate(&self) -> Result<(), ReadError> {
        // Check required fields
        if self.object_type.is_empty() {
            return Err(ReadError::MissingRequiredField("ObjectType".to_string()));
        }
        if self.ndims == 0 {
            return Err(ReadError::MissingRequiredField("NDims".to_string()));
        }
        if self.dim_size.is_empty() {
            return Err(ReadError::MissingRequiredField("DimSize".to_string()));
        }
        if self.element_spacing.is_empty() {
            return Err(ReadError::MissingRequiredField(
                "ElementSpacing".to_string(),
            ));
        }
        if self.element_data_file.is_empty() {
            return Err(ReadError::MissingRequiredField(
                "ElementDataFile".to_string(),
            ));
        }

        // Check data consistency
        if self.dim_size.len() != self.ndims {
            return Err(ReadError::InconsistentData(format!(
                "DimSize length ({}) does not match NDims ({})",
                self.dim_size.len(),
                self.ndims
            )));
        }
        if self.element_spacing.len() != self.ndims {
            return Err(ReadError::InconsistentData(format!(
                "ElementSpacing length ({}) does not match NDims ({})",
                self.element_spacing.len(),
                self.ndims
            )));
        }

        Ok(())
    }

    /// Get value of a custom field
    pub fn get_custom_field(&self, key: &str) -> Option<&String> {
        self.custom_fields.get(key)
    }

    /// Get binary data start position in file (byte offset)
    pub fn data_offset(&self) -> Option<u64> {
        self.data_offset
    }

    /// Calculate total number of data elements
    pub fn total_elements(&self) -> usize {
        self.dim_size.iter().product()
    }

    /// Calculate total bytes of uncompressed data
    pub fn total_data_bytes(&self) -> usize {
        let elements = self.total_elements();
        let channels = self.element_number_of_channels.unwrap_or(1);
        let element_size = self.element_type.byte_size();
        elements * channels * element_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[test]
    fn test_read_minimal_mha_header() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 720 440 384
ElementType = MET_UCHAR
ElementSpacing = 0.0896 0.0896 1
BinaryData = True
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let metadata = MetaData::from_reader(&mut reader).unwrap();

        assert_eq!(metadata.object_type, "Image");
        assert_eq!(metadata.ndims, 3);
        assert_eq!(metadata.dim_size, vec![720, 440, 384]);
        assert_eq!(metadata.element_type, ElementType::MetUChar);
        assert_eq!(metadata.element_spacing, vec![0.0896, 0.0896, 1.0]);
        assert_eq!(metadata.binary_data, true);
        assert_eq!(metadata.element_data_file, "LOCAL");
    }

    #[test]
    fn test_read_mha_header_with_optional_fields() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 512 512 100
ElementType = MET_FLOAT
ElementSpacing = 1.0 1.0 1.5
BinaryData = True
BinaryDataByteOrderMSB = False
CompressedData = False
AnatomicalOrientation = RAI
ElementNumberOfChannels = 1
Offset = 0 0 0
TransformMatrix = 1 0 0 0 1 0 0 0 1
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let metadata = MetaData::from_reader(&mut reader).unwrap();

        assert_eq!(metadata.ndims, 3);
        assert_eq!(metadata.element_type, ElementType::MetFloat);
        assert_eq!(metadata.binary_data_byte_order_msb, Some(false));
        assert_eq!(metadata.compressed_data, Some(false));
        assert_eq!(metadata.anatomical_orientation, Some("RAI".to_string()));
        assert_eq!(metadata.element_number_of_channels, Some(1));
        assert_eq!(metadata.offset, Some(vec![0.0, 0.0, 0.0]));
        assert_eq!(
            metadata.transform_matrix,
            Some(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        );
    }

    #[test]
    fn test_read_mha_header_with_custom_fields() {
        let mha_data = "\
ObjectType = Image
NDims = 2
DimSize = 100 100
ElementType = MET_UCHAR
ElementSpacing = 1.0 1.0
BinaryData = True
CustomField1 = CustomValue1
CustomField2 = 123.456
Seq_Frame0000_Timestamp = 1757408799.589000
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let metadata = MetaData::from_reader(&mut reader).unwrap();

        assert_eq!(
            metadata.get_custom_field("CustomField1"),
            Some(&"CustomValue1".to_string())
        );
        assert_eq!(
            metadata.get_custom_field("CustomField2"),
            Some(&"123.456".to_string())
        );
        assert_eq!(
            metadata.get_custom_field("Seq_Frame0000_Timestamp"),
            Some(&"1757408799.589000".to_string())
        );
        assert_eq!(metadata.get_custom_field("NonExistent"), None);
    }

    #[test]
    fn test_missing_required_field() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 100 100 100
ElementType = MET_UCHAR
BinaryData = True
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let result = MetaData::from_reader(&mut reader);

        assert!(result.is_err());
        match result {
            Err(ReadError::MissingRequiredField(field)) => {
                assert_eq!(field, "ElementSpacing");
            }
            _ => panic!("Expected MissingRequiredField error"),
        }
    }

    #[test]
    fn test_inconsistent_dimensions() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 100 100
ElementType = MET_UCHAR
ElementSpacing = 1.0 1.0 1.0
BinaryData = True
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let result = MetaData::from_reader(&mut reader);

        assert!(result.is_err());
        match result {
            Err(ReadError::InconsistentData(_)) => {}
            _ => panic!("Expected InconsistentData error"),
        }
    }

    #[test]
    fn test_total_elements() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 10 20 30
ElementType = MET_UCHAR
ElementSpacing = 1.0 1.0 1.0
BinaryData = True
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let metadata = MetaData::from_reader(&mut reader).unwrap();

        assert_eq!(metadata.total_elements(), 10 * 20 * 30);
    }

    #[test]
    fn test_total_data_bytes() {
        let mha_data = "\
ObjectType = Image
NDims = 3
DimSize = 10 10 10
ElementType = MET_FLOAT
ElementSpacing = 1.0 1.0 1.0
BinaryData = True
ElementNumberOfChannels = 3
ElementDataFile = LOCAL
";

        let cursor = Cursor::new(mha_data.as_bytes());
        let mut reader = BufReader::new(cursor);
        let metadata = MetaData::from_reader(&mut reader).unwrap();

        // 10 * 10 * 10 = 1000 elements
        // 3 channels
        // 4 bytes per float
        // Total: 1000 * 3 * 4 = 12000
        assert_eq!(metadata.total_data_bytes(), 12000);
    }

    #[test]
    fn test_read_actual_mha_file() {
        // Test reading actual MHA file
        let result = MetaData::from_file("assets/example.mha");
        
        assert!(result.is_ok(), "Failed to read example.mha: {:?}", result.err());
        
        let metadata = result.unwrap();
        
        // Verify basic fields
        assert_eq!(metadata.object_type, "Image");
        assert_eq!(metadata.ndims, 3);
        assert_eq!(metadata.dim_size, vec![720, 440, 384]);
        assert_eq!(metadata.element_type, ElementType::MetUChar);
        assert_eq!(metadata.element_spacing, vec![0.0896, 0.0896, 1.0]);
        assert_eq!(metadata.binary_data, true);
        assert_eq!(metadata.element_data_file, "LOCAL");
        
        // Verify optional fields
        assert_eq!(metadata.binary_data_byte_order_msb, Some(false));
        assert_eq!(metadata.compressed_data, Some(true));
        assert_eq!(metadata.compressed_data_size, Some(7203990));
        assert_eq!(metadata.anatomical_orientation, Some("RAI".to_string()));
        assert_eq!(metadata.element_number_of_channels, Some(1));
        
        // Verify custom fields
        assert!(metadata.get_custom_field("Seq_Frame0000_Timestamp").is_some());
        assert!(metadata.get_custom_field("UltrasoundImageType").is_some());
        
        // Verify data offset position is recorded
        assert!(metadata.data_offset().is_some());
        
        println!("Total elements: {}", metadata.total_elements());
        println!("Total data bytes (uncompressed): {}", metadata.total_data_bytes());
        println!("Custom fields count: {}", metadata.custom_fields.len());
    }
}
