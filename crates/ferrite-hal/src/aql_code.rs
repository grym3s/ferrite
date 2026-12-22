//! Pure-Rust AMDGPU code object reader: clang offload bundle extraction,
//! 64-bit ELF `PT_NOTE` (`NT_AMDGPU_METADATA`) MsgPack decoding, and
//! explicit + hidden kernel argument packing for direct HSA AQL dispatch.
//!
//! Zero external crate dependencies beyond `crate::HalError`.

use crate::HalError;

const OFFLOAD_BUNDLE_MAGIC: &[u8; 24] = b"__CLANG_OFFLOAD_BUNDLE__";
const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const PT_NOTE: u32 = 4;
const NT_AMDGPU_METADATA: u32 = 32;
const HSA_TRIPLE_PREFIX: &str = "amdgcn-amd-amdhsa--";

/// Implicit kernel argument kind appended by LLVM's AMDGPU backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenArg {
    None,
    Pad,
    BlockCountX,
    BlockCountY,
    BlockCountZ,
    GroupSizeX,
    GroupSizeY,
    GroupSizeZ,
    RemainderX,
    RemainderY,
    RemainderZ,
    GlobalOffsetX,
    GlobalOffsetY,
    GlobalOffsetZ,
    GridDims,
    DynamicLds,
    Unsupported,
}

/// Layout of one explicit or implicit kernel argument in the kernarg segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelArgLayout {
    pub offset: u32,
    pub size: u32,
    pub hidden: HiddenArg,
}

/// Kernel metadata decoded from `amdhsa.kernels` inside `NT_AMDGPU_METADATA`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HsaKernelMeta {
    pub symbol: String,
    pub kernarg_size: u32,
    pub group_size: u32,
    pub private_size: u32,
    pub dynamic_stack: bool,
    pub args: Vec<KernelArgLayout>,
}

fn err(op: &'static str, msg: impl Into<String>) -> HalError {
    HalError::InvalidInput {
        op,
        msg: msg.into(),
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let s = bytes.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn is_gfx1201_triple(triple: &str) -> bool {
    if let Some(pos) = triple.find(HSA_TRIPLE_PREFIX) {
        let target = &triple[pos + HSA_TRIPLE_PREFIX.len()..];
        let proc = target.split(':').next().unwrap_or("");
        return proc == "gfx1201";
    }
    false
}

/// Extracts the `gfx1201` ELF code object from a `__CLANG_OFFLOAD_BUNDLE__`
/// fat binary, or passes through a raw `\x7fELF` code object unchanged.
pub fn extract_gfx1201_code_object(bytes: &[u8]) -> Result<&[u8], HalError> {
    if bytes.starts_with(ELF_MAGIC) {
        return Ok(bytes);
    }
    if bytes.starts_with(b"CCOB") {
        return Err(err(
            "extract_gfx1201_code_object",
            "compressed offload bundles (CCOB) are not supported; compile without --offload-compress",
        ));
    }
    if bytes.len() < 32 || !bytes.starts_with(OFFLOAD_BUNDLE_MAGIC) {
        return Err(err(
            "extract_gfx1201_code_object",
            "input is neither an ELF code object nor a __CLANG_OFFLOAD_BUNDLE__",
        ));
    }

    let n = read_u64_le(bytes, 24).ok_or_else(|| {
        err(
            "extract_gfx1201_code_object",
            "truncated offload bundle header",
        )
    })?;
    if n == 0 || n > 4096 {
        return Err(err(
            "extract_gfx1201_code_object",
            format!("implausible offload bundle entry count: {n}"),
        ));
    }

    let mut pos: usize = 32;
    let mut found_triples = Vec::new();
    let mut best: Option<(usize, usize, usize)> = None; // (feature_count, off, size)

    for _ in 0..n {
        let off = read_u64_le(bytes, pos).ok_or_else(|| {
            err("extract_gfx1201_code_object", "truncated bundle entry offset")
        })?;
        let size = read_u64_le(bytes, pos + 8).ok_or_else(|| {
            err("extract_gfx1201_code_object", "truncated bundle entry size")
        })?;
        let tl = read_u64_le(bytes, pos + 16).ok_or_else(|| {
            err(
                "extract_gfx1201_code_object",
                "truncated bundle entry triple length",
            )
        })?;
        if tl > 4096 {
            return Err(err(
                "extract_gfx1201_code_object",
                format!("implausible triple length: {tl}"),
            ));
        }
        let tl_usize = tl as usize;
        let triple_start = pos + 24;
        let triple_end = triple_start.checked_add(tl_usize).ok_or_else(|| {
            err("extract_gfx1201_code_object", "triple length overflow")
        })?;
        let triple_bytes = bytes.get(triple_start..triple_end).ok_or_else(|| {
            err("extract_gfx1201_code_object", "truncated bundle entry triple")
        })?;
        pos = triple_end;

        let triple = std::str::from_utf8(triple_bytes).map_err(|_| {
            err(
                "extract_gfx1201_code_object",
                "non-UTF8 offload bundle triple",
            )
        })?;
        if size == 0 {
            continue;
        }
        found_triples.push(triple.to_owned());
        if is_gfx1201_triple(triple) {
            let off_usize = usize::try_from(off).map_err(|_| {
                err("extract_gfx1201_code_object", "entry offset overflows usize")
            })?;
            let size_usize = usize::try_from(size).map_err(|_| {
                err("extract_gfx1201_code_object", "entry size overflows usize")
            })?;
            let end = off_usize.checked_add(size_usize).ok_or_else(|| {
                err("extract_gfx1201_code_object", "entry range overflows usize")
            })?;
            if end > bytes.len() {
                return Err(err(
                    "extract_gfx1201_code_object",
                    format!(
                        "bundle entry '{triple}' ({off_usize}..{end}) exceeds bundle length {}",
                        bytes.len()
                    ),
                ));
            }
            // Prefer an exact unpinned/standard gfx1201 entry (fewer ':' modifiers) or first match.
            let feat_count = triple.matches(':').count();
            let replace = match best {
                None => true,
                Some((prev_feat, _, _)) => feat_count < prev_feat,
            };
            if replace {
                best = Some((feat_count, off_usize, size_usize));
            }
        }
    }

    if let Some((_, off, size)) = best {
        return Ok(&bytes[off..off + size]);
    }

    Err(err(
        "extract_gfx1201_code_object",
        format!(
            "no gfx1201 code object in offload bundle (found: [{}])",
            found_triples.join(", ")
        ),
    ))
}

// ---------------------------------------------------------------------------
// Minimal MsgPack DOM decoder (matches aql_code.cpp subset).
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum MpValue<'a> {
    Nil,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Str(&'a str),
    Arr(Vec<MpValue<'a>>),
    Map(Vec<(&'a str, MpValue<'a>)>),
    Other,
}

impl<'a> MpValue<'a> {
    fn get(&self, key: &str) -> Option<&MpValue<'a>> {
        match self {
            MpValue::Map(entries) => {
                for (k, v) in entries {
                    if *k == key {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&'a str> {
        match self {
            MpValue::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match *self {
            MpValue::Int(v) => u32::try_from(v).ok(),
            MpValue::Uint(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match *self {
            MpValue::Bool(b) => Some(b),
            MpValue::Int(v) => Some(v != 0),
            MpValue::Uint(v) => Some(v != 0),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[MpValue<'a>]> {
        match self {
            MpValue::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct MpReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> MpReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], HalError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| err("parse_code_object_kernels", "msgpack length overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| err("parse_code_object_kernels", "truncated msgpack payload"))?;
        self.pos = end;
        Ok(slice)
    }

    fn take_u8(&mut self) -> Result<u8, HalError> {
        Ok(self.take(1)?[0])
    }

    fn take_be_u16(&mut self) -> Result<u16, HalError> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn take_be_u32(&mut self) -> Result<u32, HalError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn take_be_u64(&mut self) -> Result<u64, HalError> {
        let b = self.take(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self, len: usize) -> Result<&'a str, HalError> {
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map_err(|_| err("parse_code_object_kernels", "non-UTF8 msgpack string"))
    }

    fn read_arr(&mut self, count: usize, depth: usize) -> Result<MpValue<'a>, HalError> {
        if count > self.remaining() {
            return Err(err(
                "parse_code_object_kernels",
                "msgpack array exceeds remaining bytes",
            ));
        }
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(self.read_value(depth + 1)?);
        }
        Ok(MpValue::Arr(items))
    }

    fn read_map(&mut self, pairs: usize, depth: usize) -> Result<MpValue<'a>, HalError> {
        let needed = pairs.saturating_mul(2);
        if needed > self.remaining() {
            return Err(err(
                "parse_code_object_kernels",
                "msgpack map exceeds remaining bytes",
            ));
        }
        let mut entries = Vec::with_capacity(pairs);
        for _ in 0..pairs {
            let key = match self.read_value(depth + 1)? {
                MpValue::Str(s) => s,
                _ => "",
            };
            let val = self.read_value(depth + 1)?;
            entries.push((key, val));
        }
        Ok(MpValue::Map(entries))
    }

    fn read_value(&mut self, depth: usize) -> Result<MpValue<'a>, HalError> {
        if depth > 64 {
            return Err(err(
                "parse_code_object_kernels",
                "msgpack nesting depth exceeds limit",
            ));
        }
        let c = self.take_u8()?;
        match c {
            0x00..=0x7f => Ok(MpValue::Uint(u64::from(c))),
            0xe0..=0xff => Ok(MpValue::Int(i64::from(c as i8))),
            0x80..=0x8f => self.read_map(usize::from(c & 0x0f), depth),
            0x90..=0x9f => self.read_arr(usize::from(c & 0x0f), depth),
            0xa0..=0xbf => Ok(MpValue::Str(self.read_str(usize::from(c & 0x1f))?)),
            0xc0 => Ok(MpValue::Nil),
            0xc2 => Ok(MpValue::Bool(false)),
            0xc3 => Ok(MpValue::Bool(true)),
            0xc4 => {
                let n = usize::from(self.take_u8()?);
                let _ = self.take(n)?;
                Ok(MpValue::Other)
            }
            0xc5 => {
                let n = usize::from(self.take_be_u16()?);
                let _ = self.take(n)?;
                Ok(MpValue::Other)
            }
            0xc6 => {
                let n = self.take_be_u32()? as usize;
                let _ = self.take(n)?;
                Ok(MpValue::Other)
            }
            0xca => {
                let _ = self.take(4)?;
                Ok(MpValue::Other)
            }
            0xcb => {
                let _ = self.take(8)?;
                Ok(MpValue::Other)
            }
            0xcc => Ok(MpValue::Uint(u64::from(self.take_u8()?))),
            0xcd => Ok(MpValue::Uint(u64::from(self.take_be_u16()?))),
            0xce => Ok(MpValue::Uint(u64::from(self.take_be_u32()?))),
            0xcf => Ok(MpValue::Uint(self.take_be_u64()?)),
            0xd0 => Ok(MpValue::Int(i64::from(self.take_u8()? as i8))),
            0xd1 => Ok(MpValue::Int(i64::from(self.take_be_u16()? as i16))),
            0xd2 => Ok(MpValue::Int(i64::from(self.take_be_u32()? as i32))),
            0xd3 => Ok(MpValue::Int(self.take_be_u64()? as i64)),
            0xd9 => {
                let n = usize::from(self.take_u8()?);
                Ok(MpValue::Str(self.read_str(n)?))
            }
            0xda => {
                let n = usize::from(self.take_be_u16()?);
                Ok(MpValue::Str(self.read_str(n)?))
            }
            0xdb => {
                let n = self.take_be_u32()? as usize;
                Ok(MpValue::Str(self.read_str(n)?))
            }
            0xdc => {
                let n = usize::from(self.take_be_u16()?);
                self.read_arr(n, depth)
            }
            0xdd => {
                let n = self.take_be_u32()? as usize;
                self.read_arr(n, depth)
            }
            0xde => {
                let n = usize::from(self.take_be_u16()?);
                self.read_map(n, depth)
            }
            0xdf => {
                let n = self.take_be_u32()? as usize;
                self.read_map(n, depth)
            }
            _ => Err(err(
                "parse_code_object_kernels",
                format!("unsupported msgpack tag 0x{c:02x}"),
            )),
        }
    }
}

fn hidden_kind(value_kind: &str) -> HiddenArg {
    if !value_kind.starts_with("hidden_") {
        return HiddenArg::None;
    }
    match value_kind {
        "hidden_none" => HiddenArg::Pad,
        "hidden_block_count_x" => HiddenArg::BlockCountX,
        "hidden_block_count_y" => HiddenArg::BlockCountY,
        "hidden_block_count_z" => HiddenArg::BlockCountZ,
        "hidden_group_size_x" => HiddenArg::GroupSizeX,
        "hidden_group_size_y" => HiddenArg::GroupSizeY,
        "hidden_group_size_z" => HiddenArg::GroupSizeZ,
        "hidden_remainder_x" => HiddenArg::RemainderX,
        "hidden_remainder_y" => HiddenArg::RemainderY,
        "hidden_remainder_z" => HiddenArg::RemainderZ,
        "hidden_global_offset_x" => HiddenArg::GlobalOffsetX,
        "hidden_global_offset_y" => HiddenArg::GlobalOffsetY,
        "hidden_global_offset_z" => HiddenArg::GlobalOffsetZ,
        "hidden_grid_dims" => HiddenArg::GridDims,
        "hidden_dynamic_lds_size" => HiddenArg::DynamicLds,
        _ => HiddenArg::Unsupported,
    }
}

fn decode_metadata_note(desc: &[u8]) -> Result<Vec<HsaKernelMeta>, HalError> {
    let mut reader = MpReader::new(desc);
    let root = reader.read_value(0)?;
    let kernels_arr = root
        .get("amdhsa.kernels")
        .and_then(MpValue::as_arr)
        .ok_or_else(|| {
            err(
                "parse_code_object_kernels",
                "AMDGPU metadata note missing amdhsa.kernels array",
            )
        })?;

    let mut out = Vec::with_capacity(kernels_arr.len());
    for k in kernels_arr {
        let symbol = match k.get(".symbol").and_then(MpValue::as_str) {
            Some(s) => s.to_owned(),
            None => match k
                .get(".name")
                .or_else(|| k.get("name"))
                .and_then(MpValue::as_str)
            {
                Some(name) => format!("{name}.kd"),
                None => continue,
            },
        };
        let kernarg_size = k
            .get(".kernarg_segment_size")
            .and_then(MpValue::as_u32)
            .unwrap_or(0);
        let group_size = k
            .get(".group_segment_fixed_size")
            .and_then(MpValue::as_u32)
            .unwrap_or(0);
        let private_size = k
            .get(".private_segment_fixed_size")
            .and_then(MpValue::as_u32)
            .unwrap_or(0);
        let dynamic_stack = k
            .get(".uses_dynamic_stack")
            .and_then(MpValue::as_bool)
            .unwrap_or(false);

        let mut args = Vec::new();
        if let Some(raw_args) = k.get(".args").and_then(MpValue::as_arr) {
            args.reserve(raw_args.len());
            for a in raw_args {
                let offset = a.get(".offset").and_then(MpValue::as_u32).unwrap_or(0);
                let size = a.get(".size").and_then(MpValue::as_u32).unwrap_or(0);
                let kind = a
                    .get(".value_kind")
                    .and_then(MpValue::as_str)
                    .unwrap_or("");
                args.push(KernelArgLayout {
                    offset,
                    size,
                    hidden: hidden_kind(kind),
                });
            }
        }

        out.push(HsaKernelMeta {
            symbol,
            kernarg_size,
            group_size,
            private_size,
            dynamic_stack,
            args,
        });
    }
    Ok(out)
}

/// Parses 64-bit ELF `PT_NOTE` (`NT_AMDGPU_METADATA` type `32`, name `"AMDGPU\0"`)
/// and decodes MsgPack `amdhsa.kernels` metadata.
pub fn parse_code_object_kernels(elf: &[u8]) -> Result<Vec<HsaKernelMeta>, HalError> {
    if elf.len() < 64 || !elf.starts_with(ELF_MAGIC) || elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(err(
            "parse_code_object_kernels",
            "not a 64-bit little-endian ELF code object",
        ));
    }

    let phoff = read_u64_le(elf, 32).ok_or_else(|| {
        err("parse_code_object_kernels", "truncated ELF e_phoff")
    })?;
    let phentsize = read_u16_le(elf, 54).ok_or_else(|| {
        err("parse_code_object_kernels", "truncated ELF e_phentsize")
    })?;
    let phnum = read_u16_le(elf, 56).ok_or_else(|| {
        err("parse_code_object_kernels", "truncated ELF e_phnum")
    })?;

    if phentsize < 56 {
        return Err(err(
            "parse_code_object_kernels",
            format!("invalid ELF phentsize: {phentsize}"),
        ));
    }
    let phoff_usize = usize::try_from(phoff).map_err(|_| {
        err("parse_code_object_kernels", "ELF phoff overflows usize")
    })?;
    let ph_bytes = usize::from(phentsize)
        .checked_mul(usize::from(phnum))
        .ok_or_else(|| err("parse_code_object_kernels", "ELF program header table overflow"))?;
    let ph_end = phoff_usize
        .checked_add(ph_bytes)
        .ok_or_else(|| err("parse_code_object_kernels", "ELF program header end overflow"))?;
    if ph_end > elf.len() {
        return Err(err(
            "parse_code_object_kernels",
            "ELF program headers run past end of code object",
        ));
    }

    for h in 0..usize::from(phnum) {
        let ph = &elf[phoff_usize + h * usize::from(phentsize)..];
        let p_type = read_u32_le(ph, 0).unwrap_or(0);
        let p_offset = read_u64_le(ph, 8).unwrap_or(0);
        let p_filesz = read_u64_le(ph, 32).unwrap_or(0);
        if p_type != PT_NOTE {
            continue;
        }
        let Ok(off) = usize::try_from(p_offset) else {
            continue;
        };
        let Ok(fsz) = usize::try_from(p_filesz) else {
            continue;
        };
        let Some(end) = off.checked_add(fsz) else {
            continue;
        };
        if end > elf.len() {
            continue;
        }

        let mut note = &elf[off..end];
        while note.len() >= 12 {
            let namesz = read_u32_le(note, 0).unwrap_or(0) as usize;
            let descsz = read_u32_le(note, 4).unwrap_or(0) as usize;
            let ntype = read_u32_le(note, 8).unwrap_or(0);
            let payload = &note[12..];
            let Some(n_al) = namesz.checked_add(3).map(|v| v & !3) else {
                break;
            };
            let Some(d_al) = descsz.checked_add(3).map(|v| v & !3) else {
                break;
            };
            if n_al > payload.len() || d_al > payload.len() - n_al {
                break;
            }
            let name = &payload[..namesz];
            let desc = &payload[n_al..n_al + descsz];
            note = &payload[n_al + d_al..];

            if ntype == NT_AMDGPU_METADATA && name == b"AMDGPU\0" {
                return decode_metadata_note(desc);
            }
        }
    }

    Err(err(
        "parse_code_object_kernels",
        "code object has no NT_AMDGPU_METADATA note",
    ))
}

/// Packs explicit kernel arguments at their exact metadata offsets and populates
/// all compiler-inserted `HiddenArg` fields (`BlockCountX/Y/Z`, `GroupSizeX/Y/Z`,
/// `RemainderX/Y/Z = 0`, `GlobalOffsetX/Y/Z = 0`, `GridDims = 1/2/3`, `DynamicLds`).
pub fn pack_kernargs(
    meta: &HsaKernelMeta,
    explicit_args: &[&[u8]],
    grid: [u32; 3],
    block: [u32; 3],
    dynamic_lds: u32,
    dst: &mut [u8],
) -> Result<(), HalError> {
    let required = meta.kernarg_size as usize;
    if dst.len() < required {
        return Err(err(
            "pack_kernargs",
            format!(
                "destination buffer too small for {}: need {required} B, got {} B",
                meta.symbol,
                dst.len()
            ),
        ));
    }

    dst.fill(0);

    let grid_dims: u64 = if grid[2] > 1 || block[2] > 1 {
        3
    } else if grid[1] > 1 || block[1] > 1 {
        2
    } else {
        1
    };

    let mut explicit_idx = 0usize;
    for arg in &meta.args {
        let off = arg.offset as usize;
        let sz = arg.size as usize;
        let end = off.checked_add(sz).ok_or_else(|| {
            err("pack_kernargs", "argument offset + size overflows usize")
        })?;
        if end > dst.len() {
            return Err(err(
                "pack_kernargs",
                format!(
                    "argument range {off}..{end} exceeds kernarg buffer {} B in {}",
                    dst.len(),
                    meta.symbol
                ),
            ));
        }

        match arg.hidden {
            HiddenArg::None => {
                let src = explicit_args.get(explicit_idx).ok_or_else(|| {
                    err(
                        "pack_kernargs",
                        format!(
                            "missing explicit arg #{explicit_idx} for {}",
                            meta.symbol
                        ),
                    )
                })?;
                if src.len() != sz {
                    return Err(err(
                        "pack_kernargs",
                        format!(
                            "explicit arg #{explicit_idx} size mismatch for {}: expected {sz} B, got {} B",
                            meta.symbol,
                            src.len()
                        ),
                    ));
                }
                dst[off..end].copy_from_slice(src);
                explicit_idx += 1;
            }
            HiddenArg::Pad => {}
            HiddenArg::Unsupported => {
                return Err(err(
                    "pack_kernargs",
                    format!(
                        "kernel {} requires unsupported hidden argument at offset {off}",
                        meta.symbol
                    ),
                ));
            }
            hidden => {
                if sz > 8 {
                    return Err(err(
                        "pack_kernargs",
                        format!("hidden argument size {sz} > 8 in {}", meta.symbol),
                    ));
                }
                let val: u64 = match hidden {
                    HiddenArg::BlockCountX => u64::from(grid[0]),
                    HiddenArg::BlockCountY => u64::from(grid[1]),
                    HiddenArg::BlockCountZ => u64::from(grid[2]),
                    HiddenArg::GroupSizeX => u64::from(block[0]),
                    HiddenArg::GroupSizeY => u64::from(block[1]),
                    HiddenArg::GroupSizeZ => u64::from(block[2]),
                    HiddenArg::RemainderX | HiddenArg::RemainderY | HiddenArg::RemainderZ => 0,
                    HiddenArg::GlobalOffsetX
                    | HiddenArg::GlobalOffsetY
                    | HiddenArg::GlobalOffsetZ => 0,
                    HiddenArg::GridDims => grid_dims,
                    HiddenArg::DynamicLds => u64::from(dynamic_lds),
                    HiddenArg::None | HiddenArg::Pad | HiddenArg::Unsupported => unreachable!(),
                };
                let bytes = val.to_le_bytes();
                dst[off..end].copy_from_slice(&bytes[..sz]);
            }
        }
    }

    if explicit_idx != explicit_args.len() {
        return Err(err(
            "pack_kernargs",
            format!(
                "too many explicit args for {}: expected {explicit_idx}, got {}",
                meta.symbol,
                explicit_args.len()
            ),
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal MsgPack encoder for building synthetic NT_AMDGPU_METADATA notes.
    fn mp_str(out: &mut Vec<u8>, s: &str) {
        let b = s.as_bytes();
        if b.len() < 32 {
            out.push(0xa0 | (b.len() as u8));
        } else {
            out.push(0xd9);
            out.push(b.len() as u8);
        }
        out.extend_from_slice(b);
    }

    fn mp_uint(out: &mut Vec<u8>, v: u32) {
        if v <= 0x7f {
            out.push(v as u8);
        } else if v <= u8::MAX as u32 {
            out.push(0xcc);
            out.push(v as u8);
        } else if v <= u16::MAX as u32 {
            out.push(0xcd);
            out.extend_from_slice(&(v as u16).to_be_bytes());
        } else {
            out.push(0xce);
            out.extend_from_slice(&v.to_be_bytes());
        }
    }

    fn mp_bool(out: &mut Vec<u8>, v: bool) {
        out.push(if v { 0xc3 } else { 0xc2 });
    }

    fn mp_arg(out: &mut Vec<u8>, offset: u32, size: u32, value_kind: &str) {
        out.push(0x83); // fixmap(3)
        mp_str(out, ".offset");
        mp_uint(out, offset);
        mp_str(out, ".size");
        mp_uint(out, size);
        mp_str(out, ".value_kind");
        mp_str(out, value_kind);
    }

    fn build_synthetic_elf_with_note(note_desc: &[u8]) -> Vec<u8> {
        let phoff = 64u64;
        let phentsize = 56u16;
        let phnum = 1u16;
        let note_off = 64u64 + 56u64; // 120
        let namesz = 7u32; // "AMDGPU\0"
        let descsz = note_desc.len() as u32;
        let n_al = (namesz as usize + 3) & !3; // 8
        let d_al = (descsz as usize + 3) & !3;
        let note_filesz = (12 + n_al + d_al) as u64;

        let mut elf = vec![0u8; (note_off + note_filesz) as usize];
        // ELF64 header
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[6] = 1; // EV_CURRENT
        elf[32..40].copy_from_slice(&phoff.to_le_bytes());
        elf[54..56].copy_from_slice(&phentsize.to_le_bytes());
        elf[56..58].copy_from_slice(&phnum.to_le_bytes());

        // Elf64_Phdr: p_type @0, p_offset @8, p_filesz @32
        let ph = &mut elf[64..120];
        ph[0..4].copy_from_slice(&PT_NOTE.to_le_bytes());
        ph[8..16].copy_from_slice(&note_off.to_le_bytes());
        ph[32..40].copy_from_slice(&note_filesz.to_le_bytes());

        // Elf64_Nhdr
        let n = &mut elf[note_off as usize..];
        n[0..4].copy_from_slice(&namesz.to_le_bytes());
        n[4..8].copy_from_slice(&descsz.to_le_bytes());
        n[8..12].copy_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
        n[12..19].copy_from_slice(b"AMDGPU\0");
        n[12 + n_al..12 + n_al + note_desc.len()].copy_from_slice(note_desc);
        elf
    }

    fn build_synthetic_metadata_elf() -> Vec<u8> {
        let mut mp = Vec::new();
        // Root map(1): "amdhsa.kernels" -> arr(1)
        mp.push(0x81);
        mp_str(&mut mp, "amdhsa.kernels");
        mp.push(0x91); // arr(1)

        // Kernel map(7)
        mp.push(0x87);
        mp_str(&mut mp, ".name");
        mp_str(&mut mp, "test_kernel_v1");
        mp_str(&mut mp, ".symbol");
        mp_str(&mut mp, "test_kernel_v1.kd");
        mp_str(&mut mp, ".kernarg_segment_size");
        mp_uint(&mut mp, 64);
        mp_str(&mut mp, ".group_segment_fixed_size");
        mp_uint(&mut mp, 256);
        mp_str(&mut mp, ".private_segment_fixed_size");
        mp_uint(&mut mp, 16);
        mp_str(&mut mp, ".uses_dynamic_stack");
        mp_bool(&mut mp, false);
        mp_str(&mut mp, ".args");
        // 17 args (2 explicit + 15 hidden/pad) -> array16 (0xdc)
        mp.push(0xdc);
        mp.extend_from_slice(&17u16.to_be_bytes());
        mp_arg(&mut mp, 0, 8, "global_buffer");
        mp_arg(&mut mp, 8, 4, "by_value");
        mp_arg(&mut mp, 12, 4, "hidden_none");
        mp_arg(&mut mp, 16, 4, "hidden_block_count_x");
        mp_arg(&mut mp, 20, 4, "hidden_block_count_y");
        mp_arg(&mut mp, 24, 4, "hidden_block_count_z");
        mp_arg(&mut mp, 28, 2, "hidden_group_size_x");
        mp_arg(&mut mp, 30, 2, "hidden_group_size_y");
        mp_arg(&mut mp, 32, 2, "hidden_group_size_z");
        mp_arg(&mut mp, 34, 2, "hidden_remainder_x");
        mp_arg(&mut mp, 36, 2, "hidden_remainder_y");
        mp_arg(&mut mp, 38, 2, "hidden_remainder_z");
        mp_arg(&mut mp, 40, 8, "hidden_global_offset_x");
        mp_arg(&mut mp, 48, 4, "hidden_global_offset_y");
        mp_arg(&mut mp, 52, 4, "hidden_global_offset_z");
        mp_arg(&mut mp, 56, 2, "hidden_grid_dims");
        mp_arg(&mut mp, 60, 4, "hidden_dynamic_lds_size");

        build_synthetic_elf_with_note(&mp)
    }

    fn build_offload_bundle(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(OFFLOAD_BUNDLE_MAGIC);
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());

        // Compute header size first so offsets are exact.
        let mut header_len = 32usize;
        for (triple, _) in entries {
            header_len += 24 + triple.len();
        }

        let mut payload_off = header_len as u64;
        for (triple, data) in entries {
            out.extend_from_slice(&payload_off.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&(triple.len() as u64).to_le_bytes());
            out.extend_from_slice(triple.as_bytes());
            payload_off += data.len() as u64;
        }
        for (_, data) in entries {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn raw_elf_and_offload_bundle_extraction() {
        let elf = build_synthetic_metadata_elf();
        // Raw ELF passes through directly.
        assert_eq!(extract_gfx1201_code_object(&elf).unwrap(), elf.as_slice());

        // Clang offload bundle selects gfx1201 and ignores host/other-arch entries.
        let decoy = b"\x7fELF_decoy_gfx1151";
        let bundle = build_offload_bundle(&[
            ("host-x86_64-unknown-linux-gnu", b""),
            ("hipv4-amdgcn-amd-amdhsa--gfx1151", decoy),
            ("hipv4-amdgcn-amd-amdhsa--gfx1201", &elf),
        ]);
        let extracted = extract_gfx1201_code_object(&bundle).unwrap();
        assert_eq!(extracted, elf.as_slice());

        // Missing gfx1201 fails closed.
        let missing = build_offload_bundle(&[("hipv4-amdgcn-amd-amdhsa--gfx1151", decoy)]);
        assert!(extract_gfx1201_code_object(&missing).is_err());

        // Compressed bundle fails with helpful error.
        assert!(extract_gfx1201_code_object(b"CCOB\x00\x00\x00\x00").is_err());
    }

    #[test]
    fn parse_pt_note_msgpack_and_pack_kernargs() {
        let elf = build_synthetic_metadata_elf();
        let kernels = parse_code_object_kernels(&elf).unwrap();
        assert_eq!(kernels.len(), 1);
        let meta = &kernels[0];
        assert_eq!(meta.symbol, "test_kernel_v1.kd");
        assert_eq!(meta.kernarg_size, 64);
        assert_eq!(meta.group_size, 256);
        assert_eq!(meta.private_size, 16);
        assert!(!meta.dynamic_stack);
        assert_eq!(meta.args.len(), 17);
        assert_eq!(meta.args[0].hidden, HiddenArg::None);
        assert_eq!(meta.args[2].hidden, HiddenArg::Pad);
        assert_eq!(meta.args[3].hidden, HiddenArg::BlockCountX);
        assert_eq!(meta.args[15].hidden, HiddenArg::GridDims);
        assert_eq!(meta.args[16].hidden, HiddenArg::DynamicLds);

        let ptr_arg: u64 = 0x1234_5678_9abc_def0;
        let count_arg: u32 = 42;
        let mut buf = vec![0xAAu8; 64];
        pack_kernargs(
            meta,
            &[&ptr_arg.to_le_bytes(), &count_arg.to_le_bytes()],
            [17, 3, 1],
            [256, 2, 1],
            1024,
            &mut buf,
        )
        .unwrap();

        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().unwrap()), ptr_arg);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), count_arg);
        assert_eq!(u32::from_le_bytes(buf[12..16].try_into().unwrap()), 0); // hidden_none pad
        assert_eq!(u32::from_le_bytes(buf[16..20].try_into().unwrap()), 17); // BlockCountX
        assert_eq!(u32::from_le_bytes(buf[20..24].try_into().unwrap()), 3); // BlockCountY
        assert_eq!(u32::from_le_bytes(buf[24..28].try_into().unwrap()), 1); // BlockCountZ
        assert_eq!(u16::from_le_bytes(buf[28..30].try_into().unwrap()), 256); // GroupSizeX
        assert_eq!(u16::from_le_bytes(buf[30..32].try_into().unwrap()), 2); // GroupSizeY
        assert_eq!(u16::from_le_bytes(buf[32..34].try_into().unwrap()), 1); // GroupSizeZ
        assert_eq!(u16::from_le_bytes(buf[34..36].try_into().unwrap()), 0); // RemainderX
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 0); // GlobalOffsetX
        assert_eq!(u16::from_le_bytes(buf[56..58].try_into().unwrap()), 2); // GridDims = 2
        assert_eq!(u32::from_le_bytes(buf[60..64].try_into().unwrap()), 1024); // DynamicLds
    }

    #[test]
    fn pack_kernargs_rejects_mismatched_args_and_unsupported_hidden() {
        let mut elf = build_synthetic_metadata_elf();
        let mut kernels = parse_code_object_kernels(&elf).unwrap();
        let meta = &mut kernels[0];

        let mut buf = vec![0u8; 64];
        // Wrong explicit arg count.
        assert!(pack_kernargs(meta, &[&0u64.to_le_bytes()], [1, 1, 1], [64, 1, 1], 0, &mut buf).is_err());
        // Wrong explicit arg size.
        assert!(pack_kernargs(
            meta,
            &[&0u32.to_le_bytes(), &0u32.to_le_bytes()],
            [1, 1, 1],
            [64, 1, 1],
            0,
            &mut buf
        )
        .is_err());

        // Unsupported hidden arg refuses cleanly.
        meta.args.push(KernelArgLayout {
            offset: 60,
            size: 4,
            hidden: HiddenArg::Unsupported,
        });
        assert!(pack_kernargs(
            meta,
            &[&0u64.to_le_bytes(), &0u32.to_le_bytes()],
            [1, 1, 1],
            [64, 1, 1],
            0,
            &mut buf
        )
        .is_err());
        let _ = &mut elf;
    }

    #[test]
    fn real_built_hsaco_if_present_decodes_cleanly() {
        let target_build = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/debug/build/ferrite-kernels");
        let Ok(entries) = std::fs::read_dir(&target_build) else {
            return;
        };
        for entry in entries.flatten() {
            let hsaco_path = entry.path().join("out/ferrite_step_advance.hsaco");
            if hsaco_path.is_file() {
                let bytes = std::fs::read(&hsaco_path).unwrap();
                let elf = extract_gfx1201_code_object(&bytes).unwrap();
                let kernels = parse_code_object_kernels(elf).unwrap();
                assert!(
                    kernels.iter().any(|k| k.symbol == "ferrite_step_advance_v1.kd"),
                    "expected ferrite_step_advance_v1.kd in {hsaco_path:?}, got {kernels:?}"
                );
                return;
            }
        }
    }
}
