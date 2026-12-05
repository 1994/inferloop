//! Bounded GGUF container parsing.
use super::metadata::{Metadata, MetadataValue};
use super::tensor::{GgufType, elements, row_major_shape};
use infer_core::{Error, ErrorCode, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// GGUF file magic, little-endian.
const MAGIC: &[u8; 4] = b"GGUF";
/// Bytes of the GGUF magic.
const MAGIC_BYTES: usize = 4;
/// Smallest container version this parser accepts.
const VERSION_MIN: u32 = 2;
/// Largest container version this parser accepts.
const VERSION_MAX: u32 = 3;
/// Default tensor-data alignment when the file does not declare one.
const DEFAULT_ALIGNMENT: u64 = 32;
/// Largest accepted tensor-data alignment.
const MAX_ALIGNMENT: u64 = 64 * 1024 * 1024;
/// Bytes per `u8`.
const U8_BYTES: usize = 1;
/// Bytes per `u16`.
const U16_BYTES: usize = 2;
/// Bytes per `u32`.
const U32_BYTES: usize = 4;
/// Bytes per `u64`.
const U64_BYTES: usize = 8;
/// Bytes per `f32`.
const F32_BYTES: usize = 4;
/// Bytes per `f64`.
const F64_BYTES: usize = 8;
/// Default maximum bytes consumed by metadata and tensor headers.
const DEFAULT_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Default maximum single string length.
const DEFAULT_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Default maximum metadata entries.
const DEFAULT_METADATA_ENTRIES: u64 = 1_000_000;
/// Default maximum tensor entries.
const DEFAULT_TENSOR_ENTRIES: u64 = 1_000_000;
/// Default maximum elements in one metadata array.
const DEFAULT_ARRAY_ELEMENTS: u64 = 4_000_000;
/// Default maximum tensor rank.
const DEFAULT_TENSOR_DIMS: u32 = 8;
/// Maximum nesting of metadata arrays.
const MAX_ARRAY_DEPTH: u32 = 4;
/// Metadata value type id for `u8`.
const KV_U8: u32 = 0;
/// Metadata value type id for `i8`.
const KV_I8: u32 = 1;
/// Metadata value type id for `u16`.
const KV_U16: u32 = 2;
/// Metadata value type id for `i16`.
const KV_I16: u32 = 3;
/// Metadata value type id for `u32`.
const KV_U32: u32 = 4;
/// Metadata value type id for `i32`.
const KV_I32: u32 = 5;
/// Metadata value type id for `f32`.
const KV_F32: u32 = 6;
/// Metadata value type id for `bool`.
const KV_BOOL: u32 = 7;
/// Metadata value type id for a string.
const KV_STRING: u32 = 8;
/// Metadata value type id for an array.
const KV_ARRAY: u32 = 9;
/// Metadata value type id for `u64`.
const KV_U64: u32 = 10;
/// Metadata value type id for `i64`.
const KV_I64: u32 = 11;
/// Metadata value type id for `f64`.
const KV_F64: u32 = 12;
/// Maximum number of shards accepted for a split GGUF container.
const MAX_SPLIT_SHARDS: u64 = 1024;
/// Width of the zero-padded decimal indices in llama.cpp split GGUF filenames (`-00001-of-00002.gguf`).
const SPLIT_SUFFIX_WIDTH: usize = 5;

/// The only valid true value of a boolean.
const BOOL_TRUE: u8 = 1;

/// Resource limits applied while reading one container.
#[derive(Debug, Clone, Copy)]
pub struct GgufLimits {
    /// Bytes consumed by metadata and tensor headers.
    pub header_bytes: u64,
    /// Largest accepted single string.
    pub string_bytes: u64,
    /// Largest accepted metadata entry count.
    pub metadata_entries: u64,
    /// Largest accepted tensor count.
    pub tensor_entries: u64,
    /// Largest accepted metadata array element count.
    pub array_elements: u64,
    /// Largest accepted tensor rank.
    pub tensor_dims: u32,
}

impl Default for GgufLimits {
    fn default() -> Self {
        Self {
            header_bytes: DEFAULT_HEADER_BYTES,
            string_bytes: DEFAULT_STRING_BYTES,
            metadata_entries: DEFAULT_METADATA_ENTRIES,
            tensor_entries: DEFAULT_TENSOR_ENTRIES,
            array_elements: DEFAULT_ARRAY_ELEMENTS,
            tensor_dims: DEFAULT_TENSOR_DIMS,
        }
    }
}

/// One tensor's validated descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
    offset: u64,
    byte_len: u64,
    shard: usize,
}

impl TensorInfo {
    /// Stored tensor name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// GGML dimensions, fastest axis first.
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Row-major shape.
    /// # Errors
    /// Returns an invalid-input error when a dimension exceeds the address space.
    pub fn shape(&self) -> Result<Vec<usize>> {
        row_major_shape(&self.dims)
    }

    /// Element count.
    /// # Errors
    /// Returns an invalid-input error when the count overflows.
    pub fn elements(&self) -> Result<u64> {
        elements(&self.dims)
    }

    /// Stored tensor type.
    #[must_use]
    pub const fn ty(&self) -> GgufType {
        self.ty
    }

    /// Stored bytes relative to the tensor-data section.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Stored payload bytes.
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// File metadata for one physical shard of a GGUF container.
#[derive(Debug, Clone)]
struct ShardInfo {
    path: PathBuf,
    data_start: u64,
    file_len: u64,
}

/// One parsed physical GGUF shard before split merging.
struct ParsedShard {
    shard: ShardInfo,
    version: u32,
    metadata: Metadata,
    tensors: BTreeMap<String, TensorInfo>,
}

/// One opened GGUF container (single file or merged split set).
#[derive(Debug, Clone)]
pub struct GgufFile {
    shards: Vec<ShardInfo>,
    version: u32,
    metadata: Metadata,
    tensors: BTreeMap<String, TensorInfo>,
}

impl GgufFile {
    /// Open a container with the default resource limits.
    /// # Errors
    /// Returns an I/O, invalid-input, capacity or unsupported error for a malformed or unsupported file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, &GgufLimits::default())
    }

    /// Open a container with explicit resource limits. When the file declares `split.count > 1`,
    /// its sibling shards (`-00002-of-NNNNN.gguf`, ...) are opened and merged transparently.
    /// # Errors
    /// Returns an I/O, invalid-input, capacity or unsupported error for a malformed or unsupported file.
    pub fn open_with(path: impl AsRef<Path>, limits: &GgufLimits) -> Result<Self> {
        let first = open_single(path.as_ref(), limits, 0)?;
        let split_count = first.metadata.u64("split.count")?.unwrap_or(1);
        if split_count == 0 || split_count > MAX_SPLIT_SHARDS {
            return Err(Error::invalid(format!(
                "invalid GGUF split.count {split_count}"
            )));
        }
        let split_no = first.metadata.u64("split.no")?.unwrap_or(0);
        if split_count == 1 {
            if split_no != 0 {
                return Err(Error::invalid(format!(
                    "GGUF split.no is {split_no} for a single-shard file"
                )));
            }
            return Ok(Self {
                shards: vec![first.shard],
                version: first.version,
                metadata: first.metadata,
                tensors: first.tensors,
            });
        }
        if split_no != 0 {
            return Err(Error::invalid(format!(
                "GGUF shard {} of {split_count} cannot be opened directly; open shard 1 instead",
                split_no + 1
            )));
        }
        open_split(first, split_count, limits)
    }

    /// Container version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Parsed metadata from the primary shard.
    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Declared model architecture.
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.metadata.architecture()
    }

    /// Tensor descriptors across all shards, sorted by name.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// One tensor descriptor.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Number of physical shard files backing this container.
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Absolute file offset of the primary shard's tensor-data section.
    #[must_use]
    pub fn data_start(&self) -> u64 {
        self.shards[0].data_start
    }

    /// File size of the primary shard at open time.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.shards[0].file_len
    }

    /// Physical `(shard_path, absolute_offset, byte_len)` of tensor `name`, for direct host
    /// memory mapping without copying the tensor into heap memory.
    /// # Errors
    /// Returns an invalid-input error for an unknown tensor or an offset overflow.
    pub fn tensor_location(&self, name: &str) -> Result<(&Path, u64, u64)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing GGUF tensor {name}")))?;
        let shard = self
            .shards
            .get(info.shard)
            .ok_or_else(|| Error::invariant("GGUF tensor shard index out of bounds"))?;
        let start = shard
            .data_start
            .checked_add(info.offset)
            .ok_or_else(|| Error::invalid("GGUF tensor offset overflow"))?;
        Ok((&shard.path, start, info.byte_len))
    }

    /// Read one stored tensor within `budget` bytes.
    /// # Errors
    /// Returns an invalid-input error for an unknown tensor, or a capacity error when the payload
    /// exceeds `budget`.
    pub fn read_tensor(&self, name: &str, budget: u64) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing GGUF tensor {name}")))?;
        self.read_range(name, 0, info.byte_len, budget)
    }

    /// Read `len` stored bytes of tensor `name` starting `offset` bytes into it, such as one
    /// expert of a stacked bank.
    /// # Errors
    /// Rejects an unknown tensor, a range outside it, a read over `budget` or an I/O failure.
    pub fn read_range(&self, name: &str, offset: u64, len: u64, budget: u64) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing GGUF tensor {name}")))?;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > info.byte_len)
        {
            return Err(Error::invalid(format!(
                "GGUF tensor {name}: range outside the tensor"
            )));
        }
        if len > budget {
            return Err(Error::new(
                ErrorCode::Capacity,
                "GGUF tensor exceeds read budget",
            ));
        }
        let shard = self
            .shards
            .get(info.shard)
            .ok_or_else(|| Error::invariant("GGUF tensor shard index out of bounds"))?;
        let start = shard
            .data_start
            .checked_add(info.offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or_else(|| Error::invalid("GGUF tensor offset overflow"))?;
        let mut file = File::open(&shard.path)
            .map_err(|e| Error::invalid(format!("{}: {e}", shard.path.display())))?;
        file.seek(SeekFrom::Start(start))
            .map_err(|e| Error::invalid(e.to_string()))?;
        let mut bytes = vec![
            0u8;
            usize::try_from(len)
                .map_err(|_| Error::invalid("GGUF tensor exceeds address space"))?
        ];
        file.read_exact(&mut bytes)
            .map_err(|e| Error::invalid(e.to_string()))?;
        Ok(bytes)
    }
}

/// Parse one physical GGUF file without chasing sibling split shards.
fn open_single(path: &Path, limits: &GgufLimits, shard: usize) -> Result<ParsedShard> {
    let path = path.to_path_buf();
    let file = File::open(&path).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| Error::invalid(e.to_string()))?
        .len();
    let mut reader = Reader::new(file, limits.header_bytes);
    let mut magic = [0u8; MAGIC_BYTES];
    reader.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(Error::invalid("GGUF magic mismatch"));
    }
    let version = reader.u32()?;
    if !(VERSION_MIN..=VERSION_MAX).contains(&version) {
        return Err(Error::unsupported(format!("GGUF version {version}")));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if metadata_count > limits.metadata_entries {
        return Err(Error::new(
            ErrorCode::Capacity,
            "GGUF metadata entry count exceeds budget",
        ));
    }
    if tensor_count > limits.tensor_entries {
        return Err(Error::new(
            ErrorCode::Capacity,
            "GGUF tensor entry count exceeds budget",
        ));
    }
    // Version 2 and 3 share the same metadata and tensor-info encoding.
    let metadata = read_metadata(&mut reader, metadata_count, limits)?;
    let alignment = alignment(&metadata)?;
    let (tensors, intervals) = read_tensors(&mut reader, tensor_count, limits, shard)?;
    let data_start = align_up(reader.position(), alignment)?;
    if data_start > file_len {
        return Err(Error::invalid("GGUF tensor data starts past end of file"));
    }
    validate_ranges(&intervals, data_start, file_len, alignment)?;
    Ok(ParsedShard {
        shard: ShardInfo {
            path,
            data_start,
            file_len,
        },
        version,
        metadata,
        tensors,
    })
}

/// Open and merge sibling shards `1..split_count` for a split GGUF container.
fn open_split(first: ParsedShard, split_count: u64, limits: &GgufLimits) -> Result<GgufFile> {
    let count = usize::try_from(split_count)
        .map_err(|_| Error::invalid("GGUF split.count exceeds usize"))?;
    let mut shards = Vec::with_capacity(count);
    let first_path = first.shard.path.clone();
    shards.push(first.shard);
    let mut tensors = first.tensors;
    let expected_total = first.metadata.u64("split.tensors.count")?;
    for index in 1..count {
        let sibling_path = split_shard_path(&first_path, index, count)?;
        let parsed = open_single(&sibling_path, limits, index)?;
        let shard_count = parsed.metadata.u64("split.count")?;
        let shard_no = parsed.metadata.u64("split.no")?;
        if shard_count != Some(split_count) || shard_no != Some(index as u64) {
            return Err(Error::invalid(format!(
                "GGUF split shard {} reports split.no={shard_no:?}, split.count={shard_count:?}",
                sibling_path.display()
            )));
        }
        shards.push(parsed.shard);
        for (name, info) in parsed.tensors {
            if tensors.insert(name.clone(), info).is_some() {
                return Err(Error::invalid(format!(
                    "duplicate GGUF tensor {name} across split shards"
                )));
            }
        }
    }
    if let Some(expected) = expected_total
        && tensors.len() as u64 != expected
    {
        return Err(Error::invalid(format!(
            "GGUF split tensor count is {}, expected split.tensors.count {expected}",
            tensors.len()
        )));
    }
    Ok(GgufFile {
        shards,
        version: first.version,
        metadata: first.metadata,
        tensors,
    })
}

/// Derive sibling path `index` (`0`-based) from shard 0's `*-00001-of-NNNNN.gguf` path.
fn split_shard_path(first_path: &Path, index: usize, count: usize) -> Result<PathBuf> {
    let file_name = first_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| Error::invalid("split GGUF filename is not valid UTF-8"))?;
    let expected_suffix = format!(
        "-{:0SPLIT_SUFFIX_WIDTH$}-of-{:0SPLIT_SUFFIX_WIDTH$}.gguf",
        1, count
    );
    let stem = file_name.strip_suffix(&expected_suffix).ok_or_else(|| {
        Error::invalid(format!(
            "split GGUF file {file_name} does not end with {expected_suffix}"
        ))
    })?;
    let sibling = format!(
        "{stem}-{:0SPLIT_SUFFIX_WIDTH$}-of-{:0SPLIT_SUFFIX_WIDTH$}.gguf",
        index + 1,
        count
    );
    Ok(first_path.with_file_name(sibling))
}

/// Read the metadata map, rejecting duplicate keys.
fn read_metadata(reader: &mut Reader, count: u64, limits: &GgufLimits) -> Result<Metadata> {
    let mut map = BTreeMap::new();
    for _ in 0..count {
        let key = reader.string(limits.string_bytes)?;
        let value = reader.value(limits, 0)?;
        if map.insert(key.clone(), value).is_some() {
            return Err(Error::invalid(format!("duplicate GGUF metadata key {key}")));
        }
    }
    Ok(Metadata::from_map(map))
}

/// One stored range: offset relative to the tensor-data section, byte length and name.
type Interval = (u64, u64, String);

/// Read every tensor descriptor, rejecting duplicate names and unsupported types.
fn read_tensors(
    reader: &mut Reader,
    count: u64,
    limits: &GgufLimits,
    shard: usize,
) -> Result<(BTreeMap<String, TensorInfo>, Vec<Interval>)> {
    let mut tensors = BTreeMap::new();
    let mut intervals = Vec::new();
    for _ in 0..count {
        let name = reader.string(limits.string_bytes)?;
        if name.is_empty() {
            return Err(Error::invalid("empty GGUF tensor name"));
        }
        let rank = reader.u32()?;
        if rank == 0 || rank > limits.tensor_dims {
            return Err(Error::invalid(format!("GGUF tensor {name} rank {rank}")));
        }
        let rank = usize::try_from(rank).map_err(|e| Error::invalid(e.to_string()))?;
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            let dim = reader.u64()?;
            if dim == 0 {
                return Err(Error::invalid(format!(
                    "GGUF tensor {name} has a zero dimension"
                )));
            }
            dims.push(dim);
        }
        let ty = GgufType::from_id(reader.u32()?);
        let offset = reader.u64()?;
        let byte_len = ty.byte_len(elements(&dims)?)?;
        let info = TensorInfo {
            name: name.clone(),
            dims,
            ty,
            offset,
            byte_len,
            shard,
        };
        if tensors.insert(name.clone(), info).is_some() {
            return Err(Error::invalid(format!("duplicate GGUF tensor {name}")));
        }
        intervals.push((offset, byte_len, name));
    }
    Ok((tensors, intervals))
}

/// Check alignment, bounds and overlap of every stored tensor range.
fn validate_ranges(
    intervals: &[Interval],
    data_start: u64,
    file_len: u64,
    alignment: u64,
) -> Result<()> {
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();
    let mut end = 0u64;
    for (offset, bytes, name) in &sorted {
        if !offset.is_multiple_of(alignment) {
            return Err(Error::invalid(format!(
                "tensor {name} offset is not aligned"
            )));
        }
        let start = data_start
            .checked_add(*offset)
            .ok_or_else(|| Error::invalid("GGUF tensor offset overflow"))?;
        let tensor_end = start
            .checked_add(*bytes)
            .ok_or_else(|| Error::invalid("GGUF tensor size overflow"))?;
        if tensor_end > file_len {
            return Err(Error::invalid(format!(
                "tensor {name} ends past end of file"
            )));
        }
        if *offset < end {
            return Err(Error::invalid("GGUF tensors overlap"));
        }
        end = *offset + *bytes;
    }
    Ok(())
}

/// Declared tensor-data alignment.
fn alignment(metadata: &Metadata) -> Result<u64> {
    let alignment = metadata
        .u64("general.alignment")?
        .unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(Error::invalid("invalid GGUF alignment"));
    }
    Ok(alignment)
}

/// Round `value` up to the next multiple of `alignment`.
fn align_up(value: u64, alignment: u64) -> Result<u64> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| Error::invalid("GGUF alignment overflow"))
}

/// A bounded little-endian reader over the header region.
struct Reader {
    file: File,
    read: u64,
    limit: u64,
}

impl Reader {
    const fn new(file: File, limit: u64) -> Self {
        Self {
            file,
            read: 0,
            limit,
        }
    }

    const fn position(&self) -> u64 {
        self.read
    }

    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<()> {
        let length = bytes.len() as u64;
        if self
            .read
            .checked_add(length)
            .is_none_or(|end| end > self.limit)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "GGUF header exceeds budget",
            ));
        }
        self.file
            .read_exact(bytes)
            .map_err(|e| Error::invalid(e.to_string()))?;
        self.read += length;
        Ok(())
    }

    fn bytes(&mut self, length: u64) -> Result<Vec<u8>> {
        let length = usize::try_from(length)
            .map_err(|_| Error::new(ErrorCode::Capacity, "GGUF string exceeds address space"))?;
        let mut bytes = vec![0u8; length];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        let mut bytes = [0u8; U8_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(bytes[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let mut bytes = [0u8; U16_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn u32(&mut self) -> Result<u32> {
        let mut bytes = [0u8; U32_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64> {
        let mut bytes = [0u8; U64_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()?.cast_signed())
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()?.cast_signed())
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()?.cast_signed())
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()?.cast_signed())
    }

    fn f32(&mut self) -> Result<f32> {
        let mut bytes = [0u8; F32_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(f32::from_le_bytes(bytes))
    }

    fn f64(&mut self) -> Result<f64> {
        let mut bytes = [0u8; F64_BYTES];
        self.read_exact(&mut bytes)?;
        Ok(f64::from_le_bytes(bytes))
    }

    fn string(&mut self, limit: u64) -> Result<String> {
        let length = self.u64()?;
        if length > limit {
            return Err(Error::new(
                ErrorCode::Capacity,
                "GGUF string exceeds budget",
            ));
        }
        String::from_utf8(self.bytes(length)?).map_err(|e| Error::invalid(e.to_string()))
    }

    /// Read one metadata value. `depth` bounds nested arrays.
    fn value(&mut self, limits: &GgufLimits, depth: u32) -> Result<MetadataValue> {
        let kind = self.u32()?;
        self.typed_value(kind, limits, depth)
    }

    fn typed_value(&mut self, kind: u32, limits: &GgufLimits, depth: u32) -> Result<MetadataValue> {
        Ok(match kind {
            KV_U8 => MetadataValue::U8(self.u8()?),
            KV_I8 => MetadataValue::I8(self.i8()?),
            KV_U16 => MetadataValue::U16(self.u16()?),
            KV_I16 => MetadataValue::I16(self.i16()?),
            KV_U32 => MetadataValue::U32(self.u32()?),
            KV_I32 => MetadataValue::I32(self.i32()?),
            KV_F32 => MetadataValue::F32(self.f32()?),
            KV_BOOL => MetadataValue::Bool(match self.u8()? {
                0 => false,
                BOOL_TRUE => true,
                _ => return Err(Error::invalid("invalid GGUF boolean")),
            }),
            KV_STRING => MetadataValue::String(self.string(limits.string_bytes)?),
            KV_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(Error::invalid("GGUF metadata array nesting"));
                }
                let element_kind = self.u32()?;
                let count = self.u64()?;
                if count > limits.array_elements {
                    return Err(Error::new(
                        ErrorCode::Capacity,
                        "GGUF metadata array exceeds budget",
                    ));
                }
                let mut values = Vec::with_capacity(
                    usize::try_from(count.min(limits.array_elements)).unwrap_or(0),
                );
                for _ in 0..count {
                    values.push(self.typed_value(element_kind, limits, depth + 1)?);
                }
                MetadataValue::Array(values)
            }
            KV_U64 => MetadataValue::U64(self.u64()?),
            KV_I64 => MetadataValue::I64(self.i64()?),
            KV_F64 => MetadataValue::F64(self.f64()?),
            other => {
                return Err(Error::invalid(format!(
                    "unknown GGUF metadata type {other}"
                )));
            }
        })
    }
}
