/// Element type enumeration
#[derive(Debug, Clone, PartialEq)]
pub enum ElementType {
    MetUChar,   // MET_UCHAR (8-bit unsigned)
    MetChar,    // MET_CHAR (8-bit signed)
    MetUShort,  // MET_USHORT (16-bit unsigned)
    MetShort,   // MET_SHORT (16-bit signed)
    MetUInt,    // MET_UINT (32-bit unsigned)
    MetInt,     // MET_INT (32-bit signed)
    MetFloat,   // MET_FLOAT (32-bit floating point)
    MetDouble,  // MET_DOUBLE (64-bit floating point)
}

impl ElementType {
    /// Parse element type from string
    pub fn from_str(s: &str) -> Result<Self, ReadError> {
        match s.trim() {
            "MET_UCHAR" => Ok(ElementType::MetUChar),
            "MET_CHAR" => Ok(ElementType::MetChar),
            "MET_USHORT" => Ok(ElementType::MetUShort),
            "MET_SHORT" => Ok(ElementType::MetShort),
            "MET_UINT" => Ok(ElementType::MetUInt),
            "MET_INT" => Ok(ElementType::MetInt),
            "MET_FLOAT" => Ok(ElementType::MetFloat),
            "MET_DOUBLE" => Ok(ElementType::MetDouble),
            _ => Err(ReadError::InvalidValue(
                "ElementType".to_string(),
                format!("Unknown element type: {}", s),
            )),
        }
    }

    /// Get byte size of element type
    pub fn byte_size(&self) -> usize {
        match self {
            ElementType::MetUChar | ElementType::MetChar => 1,
            ElementType::MetUShort | ElementType::MetShort => 2,
            ElementType::MetUInt | ElementType::MetInt | ElementType::MetFloat => 4,
            ElementType::MetDouble => 8,
        }
    }
}

/// Read error types
#[derive(Debug)]
pub enum ReadError {
    IoError(std::io::Error),
    ParseError(String),
    MissingRequiredField(String),
    InvalidValue(String, String),
    InconsistentData(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::IoError(e) => write!(f, "IO Error: {}", e),
            ReadError::ParseError(msg) => write!(f, "Parse Error: {}", msg),
            ReadError::MissingRequiredField(field) => {
                write!(f, "Missing required field: {}", field)
            }
            ReadError::InvalidValue(field, msg) => {
                write!(f, "Invalid value for {}: {}", field, msg)
            }
            ReadError::InconsistentData(msg) => write!(f, "Inconsistent data: {}", msg),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<std::io::Error> for ReadError {
    fn from(err: std::io::Error) -> Self {
        ReadError::IoError(err)
    }
}

impl From<std::num::ParseIntError> for ReadError {
    fn from(err: std::num::ParseIntError) -> Self {
        ReadError::ParseError(format!("Failed to parse integer: {}", err))
    }
}

impl From<std::num::ParseFloatError> for ReadError {
    fn from(err: std::num::ParseFloatError) -> Self {
        ReadError::ParseError(format!("Failed to parse float: {}", err))
    }
}

// === Helper parsing functions ===

/// Parse key-value pairs (split by =)
pub(crate) fn parse_key_value(line: &str) -> Option<(String, String)> {
    let parts: Vec<&str> = line.splitn(2, '=').collect();
    if parts.len() == 2 {
        Some((parts[0].trim().to_string(), parts[1].trim().to_string()))
    } else {
        None
    }
}

/// Parse boolean values
pub(crate) fn parse_bool(s: &str) -> Result<bool, ReadError> {
    match s.trim().to_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(ReadError::InvalidValue(
            "boolean".to_string(),
            format!("Invalid boolean value: {}", s),
        )),
    }
}

/// Parse usize array (whitespace-separated)
pub(crate) fn parse_usize_array(s: &str) -> Result<Vec<usize>, ReadError> {
    s.split_whitespace()
        .map(|v| {
            v.parse::<usize>()
                .map_err(|e| ReadError::ParseError(format!("Failed to parse usize: {}", e)))
        })
        .collect()
}

/// Parse f64 array (whitespace-separated)
pub(crate) fn parse_f64_array(s: &str) -> Result<Vec<f64>, ReadError> {
    s.split_whitespace()
        .map(|v| {
            v.parse::<f64>()
                .map_err(|e| ReadError::ParseError(format!("Failed to parse f64: {}", e)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_element_type() {
        assert_eq!(
            ElementType::from_str("MET_UCHAR").unwrap(),
            ElementType::MetUChar
        );
        assert_eq!(
            ElementType::from_str("MET_FLOAT").unwrap(),
            ElementType::MetFloat
        );
        assert!(ElementType::from_str("INVALID").is_err());
    }

    #[test]
    fn test_element_type_byte_size() {
        assert_eq!(ElementType::MetUChar.byte_size(), 1);
        assert_eq!(ElementType::MetShort.byte_size(), 2);
        assert_eq!(ElementType::MetFloat.byte_size(), 4);
        assert_eq!(ElementType::MetDouble.byte_size(), 8);
    }

    #[test]
    fn test_parse_bool() {
        assert_eq!(parse_bool("True").unwrap(), true);
        assert_eq!(parse_bool("true").unwrap(), true);
        assert_eq!(parse_bool("False").unwrap(), false);
        assert_eq!(parse_bool("false").unwrap(), false);
        assert_eq!(parse_bool("1").unwrap(), true);
        assert_eq!(parse_bool("0").unwrap(), false);
        assert!(parse_bool("invalid").is_err());
    }

    #[test]
    fn test_parse_key_value() {
        let (key, value) = parse_key_value("ObjectType = Image").unwrap();
        assert_eq!(key, "ObjectType");
        assert_eq!(value, "Image");

        let (key, value) = parse_key_value("DimSize = 720 440 384").unwrap();
        assert_eq!(key, "DimSize");
        assert_eq!(value, "720 440 384");

        assert!(parse_key_value("InvalidLine").is_none());
    }

    #[test]
    fn test_parse_usize_array() {
        let result = parse_usize_array("720 440 384").unwrap();
        assert_eq!(result, vec![720, 440, 384]);

        let result = parse_usize_array("1 2 3").unwrap();
        assert_eq!(result, vec![1, 2, 3]);

        assert!(parse_usize_array("1 abc 3").is_err());
    }

    #[test]
    fn test_parse_f64_array() {
        let result = parse_f64_array("0.0896 0.0896 1").unwrap();
        assert_eq!(result, vec![0.0896, 0.0896, 1.0]);

        let result = parse_f64_array("1.5 2.5 3.5").unwrap();
        assert_eq!(result, vec![1.5, 2.5, 3.5]);

        assert!(parse_f64_array("1.0 invalid 3.0").is_err());
    }
}
