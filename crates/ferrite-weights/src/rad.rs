//! Native `.rad` v2 binary container reader (matching `abi/rad_format.h` and `abi/rad_encoding.h`).
//!
//! Uses `mmap(PROT_READ, MAP_PRIVATE)` with zero bulk copies so a 42.8 GiB container
//! opens in milliseconds and cleanly separates `CpuMmapOnly` (PLE N-gram table) from
//! `VramResident` (trunk, 10,240 MoE experts, DFlash2 drafter).

use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
};

use memmap2::Mmap;
use serde::Serialize;
use thiserror::Error;

pub const RAD_MAGIC: u32 = 0x3144_4152; // "RAD1" little-endian
pub const RAD_FORMAT_VER: u32 = 2;
pub const RAD_MAX_RANK: usize = 6;
pub const RAD_ENC_MAX_PLANES: usize = 8;
pub const RAD_ENC_STR: usize = 24;

pub const RAD_P_INT: u32 = 1;
pub const RAD_P_STR: u32 = 2;
pub const RAD_KV_F64: u32 = 100;

#[derive(Debug, Error)]
pub enum RadError {
    #[error("I/O error opening {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid .rad magic: expected 0x{RAD_MAGIC:08x}, got 0x{0:08x}")]
    BadMagic(u32),
    #[error("unsupported .rad version: expected {RAD_FORMAT_VER}, got {0}")]
    BadVersion(u32),
    #[error("truncated or out-of-bounds .rad table: {0}")]
    Bounds(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum MappingTier {
    /// Stays in host RAM / mmap (never consumes R9700 VRAM), e.g., 19.07 GiB PLE n-gram table.
    CpuMmapOnly,
    /// Vision tower tensors (`v.*`), kept in host mmap unless vision serving is enabled.
    VisionMmap,
    /// Skipped at load time (e.g., MTP block 40 when DFlash2 drafter is present).
    SkippedMtpUnderDflash2,
    /// Loaded and relaid out into R9700 32 GiB GDDR6 VRAM.
    VramResident,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RadDtype {
    F32 = 1,
    F16 = 2,
    Bf16 = 3,
    F8E4M3 = 4,
    F8E5M2 = 5,
    I8 = 8,
    U8 = 9,
    I16 = 10,
    I32 = 11,
    I64 = 12,
    U32 = 13,
    Bool = 14,
    I4 = 16,
    I2 = 17,
    Fp4E2M1 = 18,
    U4 = 19,
    U2 = 20,
    E8M0 = 21,
    U1 = 22,
    I3 = 23,
    U3 = 24,
    I5 = 25,
    U5 = 26,
    I6 = 27,
    U6 = 28,
    I7 = 29,
    U7 = 30,
    U9 = 31,
    U10 = 32,
    U11 = 33,
    U12 = 34,
    Fp6E2M3 = 35,
    Fp6E3M2 = 36,
    U16 = 37,
    I4R = 38,
    I6R = 39,
}

impl RadDtype {
    pub fn name_from_raw(raw: u32) -> &'static str {
        match raw {
            1 => "f32",
            2 => "f16",
            3 => "bf16",
            4 => "fp8_e4m3",
            5 => "fp8_e5m2",
            8 => "i8",
            9 => "u8",
            10 => "i16",
            11 => "i32",
            12 => "i64",
            13 => "u32",
            14 => "bool",
            16 => "i4",
            17 => "i2",
            18 => "fp4_e2m1",
            19 => "u4",
            20 => "u2",
            21 => "e8m0",
            22 => "u1",
            23 => "i3",
            24 => "u3",
            25 => "i5",
            26 => "u5",
            27 => "i6",
            28 => "u6",
            29 => "i7",
            30 => "u7",
            31 => "u9",
            32 => "u10",
            33 => "u11",
            34 => "u12",
            35 => "fp6_e2m3",
            36 => "fp6_e3m2",
            37 => "u16",
            38 => "i4r",
            39 => "i6r",
            _ if raw >= 256 => "plugin-private",
            _ => "invalid",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadFileHeader {
    pub magic: u32,
    pub version: u32,
    pub file_bytes: u64,
    pub arch_id: u64,
    pub model_name: u64,
    pub quant: u64,
    pub recipe: u64,
    pub created_by: u64,
    pub str_off: u64,
    pub str_bytes: u64,
    pub meta_off: u64,
    pub meta_count: u64,
    pub dir_off: u64,
    pub dir_count: u64,
    pub plane_off: u64,
    pub plane_count: u64,
    pub enc_off: u64,
    pub enc_count: u64,
    pub vocab_off: u64,
    pub vocab_bytes: u64,
    pub prof_off: u64,
    pub prof_count: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub aux_vocab_off: u64,
    pub aux_vocab_bytes: u64,
    pub reserved: [u64; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadFileKv {
    pub key: u64,
    pub kv_type: u32,
    pub pad: u32,
    pub raw_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadFileEntry {
    pub name: u64,
    pub quantizer: u64,
    pub options: u64,
    pub enc: u32,
    pub rank: u32,
    pub shape: [i64; RAD_MAX_RANK],
    pub layer: i32,
    pub expert: i32,
    pub slot: i32,
    pub n_planes: u32,
    pub plane_first: u64,
    pub offset: u64,
    pub bytes: u64,
    pub reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadFilePlane {
    pub offset: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadEncPlane {
    pub role: [u8; RAD_ENC_STR],
    pub dtype: u32,
    pub kind: u32,
    pub block: [i64; 2],
    pub extent: [i64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadEncoding {
    pub scheme: [u8; RAD_ENC_STR],
    pub transform: [u8; RAD_ENC_STR],
    pub n_planes: i32,
    pub reserved: i32,
    pub plane: [RadEncPlane; RAD_ENC_MAX_PLANES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadVocabHeader {
    pub kind: u32,
    pub n_tokens: u32,
    pub n_merges: u32,
    pub n_steps: u32,
    pub tok_text_off: u64,
    pub tok_score_off: u64,
    pub tok_type_off: u64,
    pub merge_off: u64,
    pub step_off: u64,
    pub bos: i32,
    pub eos: i32,
    pub eot: i32,
    pub pad_id: i32,
    pub unk: i32,
    pub sep: i32,
    pub add_bos: u32,
    pub add_eos: u32,
    pub chat_template: u64,
    pub flags: u64,
    pub reserved: [u64; 3],
}

const _: () = {
    assert!(std::mem::size_of::<RadFileHeader>() == 248);
    assert!(std::mem::size_of::<RadFileKv>() == 24);
    assert!(std::mem::size_of::<RadFileEntry>() == 136);
    assert!(std::mem::size_of::<RadFilePlane>() == 16);
    assert!(std::mem::size_of::<RadEncPlane>() == 64);
    assert!(std::mem::size_of::<RadEncoding>() == 568);
    assert!(std::mem::size_of::<RadVocabHeader>() == 128);
};

#[derive(Clone, Debug, Serialize)]
pub enum RadKvValue {
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Debug, Serialize)]
pub struct RadEntryView {
    pub name: String,
    pub quantizer: String,
    pub scheme: String,
    pub transform: String,
    pub shape: Vec<i64>,
    pub layer: i32,
    pub expert: i32,
    pub offset: u64,
    pub bytes: u64,
    pub n_planes: u32,
    pub tier: MappingTier,
}

#[derive(Clone, Debug, Serialize)]
pub struct RadSummary {
    pub arch_id: String,
    pub model_name: String,
    pub quant: String,
    pub file_bytes: u64,
    pub dir_count: u64,
    pub enc_count: u64,
    pub has_dflash2: bool,
    pub n_vocab: u32,
    pub vram_resident_bytes: u64,
    pub cpu_mmap_bytes: u64,
    pub skipped_mtp_bytes: u64,
    pub routed_expert_count: usize,
    pub routed_expert_bytes: u64,
    pub dflash2_bytes: u64,
    pub vision_bytes: u64,
}

pub struct RadContainer {
    path: PathBuf,
    mmap: Mmap,
    header: RadFileHeader,
    by_name: HashMap<String, usize>,
    has_dflash2: bool,
}

fn cstr_from_fixed(buf: &[u8]) -> &str {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    std::str::from_utf8(&buf[..end]).unwrap_or("")
}

/// Scheme name of an encoding record (NUL-truncated fixed string).
pub fn encoding_scheme(enc: &RadEncoding) -> &str {
    cstr_from_fixed(&enc.scheme)
}

/// Transform name of an encoding record (NUL-truncated fixed string).
pub fn encoding_transform(enc: &RadEncoding) -> &str {
    cstr_from_fixed(&enc.transform)
}

/// Role name of an encoding plane descriptor (NUL-truncated fixed string).
pub fn plane_role(ep: &RadEncPlane) -> &str {
    cstr_from_fixed(&ep.role)
}

impl RadContainer {
    /// Open and validate a `.rad` v2 container via read-only `mmap`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RadError> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| RadError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // Safety: file is opened read-only and never mutated by this process.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| RadError::Io {
                path: path.to_path_buf(),
                source,
            })?
        };
        if mmap.len() < std::mem::size_of::<RadFileHeader>() {
            return Err(RadError::Bounds("file smaller than RadFileHeader"));
        }
        let header: RadFileHeader =
            unsafe { std::ptr::read_unaligned(mmap.as_ptr().cast::<RadFileHeader>()) };
        if header.magic != RAD_MAGIC {
            return Err(RadError::BadMagic(header.magic));
        }
        if header.version != RAD_FORMAT_VER {
            return Err(RadError::BadVersion(header.version));
        }
        Self::check_table_bounds(&mmap, header.str_off, header.str_bytes, 1, "string blob")?;
        Self::check_table_bounds(
            &mmap,
            header.meta_off,
            header.meta_count,
            std::mem::size_of::<RadFileKv>(),
            "meta table",
        )?;
        Self::check_table_bounds(
            &mmap,
            header.dir_off,
            header.dir_count,
            std::mem::size_of::<RadFileEntry>(),
            "dir table",
        )?;
        Self::check_table_bounds(
            &mmap,
            header.plane_off,
            header.plane_count,
            std::mem::size_of::<RadFilePlane>(),
            "plane table",
        )?;
        Self::check_table_bounds(
            &mmap,
            header.enc_off,
            header.enc_count,
            std::mem::size_of::<RadEncoding>(),
            "encoding table",
        )?;

        let mut tmp = Self {
            path: path.to_path_buf(),
            mmap,
            header,
            by_name: HashMap::new(),
            has_dflash2: false,
        };
        let n = header.dir_count as usize;
        tmp.by_name.reserve(n);
        let mut has_dflash2 = false;
        for i in 0..n {
            let e = tmp.entry_raw(i);
            let name = tmp.get_str(e.name).to_owned();
            if name.starts_with("dflash.") || name.contains("dflash") {
                has_dflash2 = true;
            }
            tmp.by_name.insert(name, i);
        }
        tmp.has_dflash2 = has_dflash2;
        Ok(tmp)
    }

    fn check_table_bounds(
        mmap: &Mmap,
        off: u64,
        count: u64,
        elem_size: usize,
        label: &'static str,
    ) -> Result<(), RadError> {
        let total = count
            .checked_mul(elem_size as u64)
            .and_then(|n| off.checked_add(n))
            .ok_or(RadError::Bounds(label))?;
        if total > mmap.len() as u64 {
            return Err(RadError::Bounds(label));
        }
        Ok(())
    }

    pub fn header(&self) -> &RadFileHeader {
        &self.header
    }

    /// Filesystem path this `.rad` container was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn has_dflash2(&self) -> bool {
        self.has_dflash2
    }

    pub fn get_str(&self, off: u64) -> &str {
        if off == 0 {
            return "";
        }
        let start = (self.header.str_off + off) as usize;
        let end = (self.header.str_off + self.header.str_bytes) as usize;
        if start >= end || end > self.mmap.len() {
            return "";
        }
        cstr_from_fixed(&self.mmap[start..end])
    }

    pub fn entry_raw(&self, idx: usize) -> RadFileEntry {
        let off = self.header.dir_off as usize + idx * std::mem::size_of::<RadFileEntry>();
        unsafe { std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadFileEntry>()) }
    }

    pub fn encoding_raw(&self, idx: u32) -> RadEncoding {
        let off = self.header.enc_off as usize + (idx as usize) * std::mem::size_of::<RadEncoding>();
        unsafe { std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadEncoding>()) }
    }

    pub fn plane_raw(&self, idx: u64) -> RadFilePlane {
        let off =
            self.header.plane_off as usize + (idx as usize) * std::mem::size_of::<RadFilePlane>();
        unsafe { std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadFilePlane>()) }
    }

    pub fn vocab_header(&self) -> Option<RadVocabHeader> {
        if self.header.vocab_bytes < std::mem::size_of::<RadVocabHeader>() as u64 {
            return None;
        }
        let off = self.header.vocab_off as usize;
        if off + std::mem::size_of::<RadVocabHeader>() > self.mmap.len() {
            return None;
        }
        Some(unsafe {
            std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadVocabHeader>())
        })
    }

    pub fn metadata(&self) -> HashMap<String, RadKvValue> {
        let mut out = HashMap::with_capacity(self.header.meta_count as usize);
        for i in 0..self.header.meta_count as usize {
            let off = self.header.meta_off as usize + i * std::mem::size_of::<RadFileKv>();
            let kv: RadFileKv =
                unsafe { std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadFileKv>()) };
            let key = self.get_str(kv.key).to_owned();
            let val = match kv.kv_type {
                RAD_P_INT => RadKvValue::Int(kv.raw_val as i64),
                RAD_KV_F64 => RadKvValue::Float(f64::from_bits(kv.raw_val)),
                RAD_P_STR => RadKvValue::Str(self.get_str(kv.raw_val).to_owned()),
                _ => RadKvValue::Int(kv.raw_val as i64),
            };
            out.insert(key, val);
        }
        out
    }

    /// Classify a weight entry into `CpuMmapOnly`, `VisionMmap`, `SkippedMtpUnderDflash2`, or `VramResident`.
    /// Enforces our R9700 OCuLink invariant: PLE stays in host RAM/mmap; vision tower tensors stay in
    /// host mmap rather than wasting VRAM during text-only serving; all trunk MoE experts stay 100%
    /// resident in 32 GiB VRAM.
    pub fn classify_tier(&self, name: &str, layer: i32, n_trunk_layers: i32) -> MappingTier {
        if name.contains("ple_ngram") || name.contains("ngram_embd") {
            return MappingTier::CpuMmapOnly;
        }
        if name.starts_with("v.") || name.contains("vision") || name.contains("visual") {
            return MappingTier::VisionMmap;
        }
        if self.has_dflash2
            && n_trunk_layers > 0
            && layer >= n_trunk_layers
            && !name.contains("dflash")
        {
            return MappingTier::SkippedMtpUnderDflash2;
        }
        MappingTier::VramResident
    }

    pub fn entry_by_name(&self, name: &str) -> Option<RadEntryView> {
        let &idx = self.by_name.get(name)?;
        let n_layers = self.meta_int("n_layers").unwrap_or(40) as i32;
        Some(self.view_entry(idx, n_layers))
    }

    /// Raw bytes `[off, off+n)` from the mmap, `None` if out of bounds.
    /// Vocab payload offsets (`tok_text_off`, `merge_off`, ...) are absolute file offsets.
    pub fn read_at(&self, off: u64, n: usize) -> Option<&[u8]> {
        let start = off as usize;
        let end = start.checked_add(n)?;
        if end > self.mmap.len() {
            return None;
        }
        Some(&self.mmap[start..end])
    }

    /// Entire read-only mmap backing slice (used for startup `madvise` page-cache hygiene).
    #[must_use]
    pub fn mmap_slice(&self) -> &[u8] {
        &self.mmap
    }

    pub fn plane_bytes(&self, plane: RadFilePlane) -> Result<&[u8], RadError> {
        let start = plane.offset as usize;
        let end = start
            .checked_add(plane.bytes as usize)
            .ok_or(RadError::Bounds("plane overflow"))?;
        if end > self.mmap.len() {
            return Err(RadError::Bounds("plane out of bounds"));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn meta_int(&self, key: &str) -> Option<i64> {
        for i in 0..self.header.meta_count as usize {
            let off = self.header.meta_off as usize + i * std::mem::size_of::<RadFileKv>();
            let kv: RadFileKv =
                unsafe { std::ptr::read_unaligned(self.mmap.as_ptr().add(off).cast::<RadFileKv>()) };
            if kv.kv_type == RAD_P_INT && self.get_str(kv.key) == key {
                return Some(kv.raw_val as i64);
            }
        }
        None
    }

    fn view_entry(&self, idx: usize, n_trunk_layers: i32) -> RadEntryView {
        let e = self.entry_raw(idx);
        let enc = self.encoding_raw(e.enc);
        let name = self.get_str(e.name).to_owned();
        let tier = self.classify_tier(&name, e.layer, n_trunk_layers);
        let rank = (e.rank as usize).min(RAD_MAX_RANK);
        RadEntryView {
            name,
            quantizer: self.get_str(e.quantizer).to_owned(),
            scheme: cstr_from_fixed(&enc.scheme).to_owned(),
            transform: cstr_from_fixed(&enc.transform).to_owned(),
            shape: e.shape[..rank].to_vec(),
            layer: e.layer,
            expert: e.expert,
            offset: e.offset,
            bytes: e.bytes,
            n_planes: e.n_planes,
            tier,
        }
    }

    pub fn summarize(&self) -> RadSummary {
        let n_trunk_layers = self.meta_int("n_layers").unwrap_or(40) as i32;
        let mut vram_resident_bytes = 0u64;
        let mut cpu_mmap_bytes = 0u64;
        let mut skipped_mtp_bytes = 0u64;
        let mut routed_expert_count = 0usize;
        let mut routed_expert_bytes = 0u64;
        let mut dflash2_bytes = 0u64;
        let mut vision_bytes = 0u64;

        for i in 0..self.header.dir_count as usize {
            let e = self.entry_raw(i);
            let name = self.get_str(e.name);
            let tier = self.classify_tier(name, e.layer, n_trunk_layers);
            match tier {
                MappingTier::CpuMmapOnly => cpu_mmap_bytes += e.bytes,
                MappingTier::VisionMmap => vision_bytes += e.bytes,
                MappingTier::SkippedMtpUnderDflash2 => skipped_mtp_bytes += e.bytes,
                MappingTier::VramResident => {
                    vram_resident_bytes += e.bytes;
                    if e.expert >= 0 {
                        routed_expert_bytes += e.bytes;
                        if name.contains("gate_up") {
                            routed_expert_count += 1;
                        }
                    }
                    if name.starts_with("dflash.") || name.contains("dflash") {
                        dflash2_bytes += e.bytes;
                    }
                    if name.starts_with("v.") || name.contains("vision") || name.contains("visual") {
                        vision_bytes += e.bytes;
                    }
                }
            }
        }

        RadSummary {
            arch_id: self.get_str(self.header.arch_id).to_owned(),
            model_name: self.get_str(self.header.model_name).to_owned(),
            quant: self.get_str(self.header.quant).to_owned(),
            file_bytes: self.header.file_bytes,
            dir_count: self.header.dir_count,
            enc_count: self.header.enc_count,
            has_dflash2: self.has_dflash2,
            n_vocab: self.vocab_header().map(|v| v.n_tokens).unwrap_or(0),
            vram_resident_bytes,
            cpu_mmap_bytes,
            skipped_mtp_bytes,
            routed_expert_count,
            routed_expert_bytes,
            dflash2_bytes,
            vision_bytes,
        }
    }
}
