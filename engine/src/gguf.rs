//! GGUF v3 reader over mmap, with llama.cpp split files (`-00001-of-0000N.gguf`) read as one model.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Value::F32(v) => v as f64,
            Value::F64(v) => v,
            _ => return self.as_u64().map(|v| v as f64),
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// ggml type ids used by the V4.1 GSQ files (143 is llama-tq's PTQ1_0, not upstream ggml).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GType {
    F32 = 0,
    F16 = 1,
    /// ggml Q5_1: d, m fp16, qh[4], qs[16], 32 weights / 24 B
    Q5_1 = 7,
    Q8_0 = 8,
    /// ggml Q2_K: scales/mins[16], qs[64], d fp16, dmin fp16
    Q2K = 10,
    Q3K = 11,
    /// ggml Q4_K: d, dmin fp16, scales[12] (6-bit scale and min per 32), qs[128]               144 B
    Q4K = 12,
    /// ggml Q5_K: d, dmin fp16, scales[12] (6-bit scale and min per 32), qh[32], qs[128]       176 B
    Q5K = 13,
    Q6K = 14,
    /// ggml's codebook types (Unsloth's UD experts), 256 weights per block: d f16 then
    /// IQ2_XXS: 8 x (4 grid indices into IQ2XXS_GRID, u32 of 4 x 7 sign bits + 4-bit scale)          66 B
    Iq2Xxs = 16,
    /// IQ2_XS: 32 x u16 (9-bit IQ2XS_GRID index + 7 sign bits), 8 scale bytes (4 bits per 16 weights)  74 B
    Iq2Xs = 17,
    /// IQ3_XXS: d fp16, grid indices[64], scales/signs[32]
    Iq3Xxs = 18,
    /// IQ1_S: 32 index bytes, 8 x u16 (3 index bits per group, 3-bit scale, delta sign)               50 B
    Iq1S = 19,
    /// IQ2_S: 32 index bytes, 32 sign bytes, 8 high-index bytes (2 bits per group), 8 scale bytes      82 B
    Iq2S = 22,
    /// IQ1_M: 32 index bytes, 16 qh bytes (a nibble per 8 weights: 3 index bits + delta sign), 8 scale bytes
    /// (3 bits per 16 weights; their top nibbles are d f16), no other d                                           56 B
    Iq1M = 29,
    /// ggml IQ4_NL, 32 weights per block: d fp16, qs[16] (4-bit indices into kvalues_iq4nl)      18 B
    Iq4Nl = 20,
    /// [qwen4exp] ggml IQ4_XS, 256 weights per block: d fp16, scales_h u16 (2 high bits per 32), scales_l[4] (4 low bits
    /// per 32), qs[128] (per 32: 16 bytes, low nibbles = weights 0..15, high = 16..31); value = d (ls - 32) kv[code] 136 B
    Iq4Xs = 23,
    I8 = 24,
    I32 = 26,
    BF16 = 30,
    Q2_0 = 42,
    /// ggml MXFP4: per 32 weights an E8M0 byte e then 16 bytes of E2M1 codes (low nibbles = weights 0..15,
    /// high = 16..31); value = (2 * e2m1) * 2^(e - 128). The checkpoint's FP4 experts, bit-exact
    Mxfp4 = 39,
    Ptq1_0 = 143,
    /// dsx's T16 trellis expert matrix at 1.5 / 2 / 2.5 bits per weight (lxe/dsx; crate::t16): dims
    /// [k, n, experts], each k x n matrix one blob `trellis | suh | svh`, so not a sequence of rows
    T16K15 = 1010,
    T16K2 = 1011,
    T16K25 = 1012,
    /// exllamav3's own mul1 trellis expert matrix (turboderp's EXL3 quants) at 1.5 / 2 / 2.5 / 3 bits per
    /// weight: T16's blob layout (dims [k, n, experts], `trellis | suh | svh`), EXL3's tensor-core tile order and mul1
    /// codebook (crate::t16, SPEC in quant/README.md)
    Exl3M1K15 = 1020,
    Exl3M1K2 = 1021,
    Exl3M1K25 = 1022,
    Exl3M1K3 = 1023,
    Exl3M1K4 = 1024,
    Exl3M1K5 = 1025,
    Exl3M1K6 = 1026,
    /// HF checkpoint FP8 E4M3, E8M0 scale per 32x32 block (not a GGUF type)
    Fp8B32 = 1000,
    /// HF checkpoint FP4 E2M1, two per byte (low nibble first), E8M0 scale per 32 (not a GGUF type)
    Fp4 = 1001,
}

impl GType {
    pub fn from_id(id: u32) -> Result<GType> {
        Ok(match id {
            0 => GType::F32,
            1 => GType::F16,
            7 => GType::Q5_1,
            8 => GType::Q8_0,
            10 => GType::Q2K,
            11 => GType::Q3K,
            12 => GType::Q4K,
            13 => GType::Q5K,
            14 => GType::Q6K,
            16 => GType::Iq2Xxs,
            17 => GType::Iq2Xs,
            18 => GType::Iq3Xxs,
            19 => GType::Iq1S,
            20 => GType::Iq4Nl,
            22 => GType::Iq2S,
            23 => GType::Iq4Xs,
            29 => GType::Iq1M,
            24 => GType::I8,
            26 => GType::I32,
            30 => GType::BF16,
            39 => GType::Mxfp4,
            42 => GType::Q2_0,
            143 => GType::Ptq1_0,
            1010 => GType::T16K15,
            1011 => GType::T16K2,
            1012 => GType::T16K25,
            1020 => GType::Exl3M1K15,
            1021 => GType::Exl3M1K2,
            1022 => GType::Exl3M1K25,
            1023 => GType::Exl3M1K3,
            1024 => GType::Exl3M1K4,
            1025 => GType::Exl3M1K5,
            1026 => GType::Exl3M1K6,
            _ => bail!("unsupported ggml type {id}"),
        })
    }
    /// (weights per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            GType::F32 => (1, 4),
            GType::F16 | GType::BF16 => (1, 2),
            GType::I8 => (1, 1),
            GType::I32 => (1, 4),
            GType::Q5_1 => (32, 24),
            GType::Q8_0 => (32, 34),
            GType::Q2K => (256, 84),
            GType::Q3K => (256, 110),
            GType::Q4K => (256, 144),
            GType::Q5K => (256, 176),
            GType::Q6K => (256, 210),
            GType::Iq2Xxs => (256, 66),
            GType::Iq2Xs => (256, 74),
            GType::Iq3Xxs => (256, 98),
            GType::Iq1S => (256, 50),
            GType::Iq2S => (256, 82),
            GType::Iq1M => (256, 56),
            GType::Iq4Nl => (32, 18),
            GType::Iq4Xs => (256, 136),
            GType::Q2_0 => (64, 18),
            GType::Mxfp4 => (32, 17),
            GType::Ptq1_0 => (128, 28),
            // per weight, not counting suh / svh: a T16 matrix is not a sequence of rows (crate::t16::matrix_bytes)
            GType::T16K15 | GType::Exl3M1K15 => (16, 3),
            GType::T16K2 | GType::Exl3M1K2 => (4, 1),
            GType::T16K25 | GType::Exl3M1K25 => (16, 5),
            GType::Exl3M1K3 => (8, 3),
            GType::Exl3M1K4 => (2, 1),
            GType::Exl3M1K5 => (8, 5),
            GType::Exl3M1K6 => (4, 3),
            GType::Fp8B32 => (1, 1),
            GType::Fp4 => (2, 1),
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        let (w, b) = self.block();
        assert!(n % w == 0, "{self:?}: row of {n} is not a whole number of blocks");
        n / w * b
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GType,
    pub shard: usize,
    /// absolute byte offset in the shard file
    pub offset: u64,
    pub bytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn row_len(&self) -> usize {
        self.dims[0] as usize
    }
    pub fn n_rows(&self) -> usize {
        (self.n_elements() / self.dims[0]) as usize
    }
}

pub struct Gguf {
    pub kv: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    pub order: Vec<String>,
    pub paths: Vec<PathBuf>,
    pub maps: Vec<Mmap>,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
    f: &'a Path,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = match self.p.checked_add(n) {
            Some(e) if e <= self.b.len() => e,
            _ => bail!("{}: gguf header truncated at {}", self.f.display(), self.p),
        };
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into()?)),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into()?)),
            _ => bail!("bad gguf value type {ty}"),
        })
    }
}

/// `a-00001-of-00003.gguf` -> all three paths; anything else -> itself.
pub fn split_paths(first: &Path) -> Vec<PathBuf> {
    let s = first.to_string_lossy();
    if let Some(i) = s.rfind("-00001-of-") {
        let rest = &s[i + 10..];
        if let Some(n) = rest.strip_suffix(".gguf").and_then(|n| n.parse::<usize>().ok()) {
            return (1..=n)
                .map(|k| PathBuf::from(format!("{}-{:05}-of-{}", &s[..i], k, rest)))
                .collect();
        }
    }
    vec![first.to_path_buf()]
}

/// The key/value metadata of one GGUF file (the first shard of a split model carries it), without its tensor table:
/// the tokenizer and chat template of a model whose tensor types this reader does not know.
pub fn read_metadata(path: &Path) -> Result<HashMap<String, Value>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let map = unsafe { Mmap::map(&f)? };
    let mut c = Cursor { b: &map, p: 0, f: path };
    if c.take(4)? != b"GGUF" {
        bail!("{} is not GGUF", path.display());
    }
    let ver = c.u32()?;
    if ver != 3 {
        bail!("gguf version {ver} (want 3)");
    }
    let _tensors = c.u64()?;
    let nkv = c.u64()? as usize;
    let mut kv = HashMap::with_capacity(nkv.min(1 << 16));
    for _ in 0..nkv {
        let k = c.string()?;
        let t = c.u32()?;
        let v = c.value(t)?;
        kv.entry(k).or_insert(v);
    }
    Ok(kv)
}

impl Gguf {
    pub fn open(first: &Path) -> Result<Gguf> {
        Self::open_with_ple(first, None)
    }

    /// Open a GGUF (or split sequence), optionally supplying a standalone PLE/engram GGUF file (`--ple`)
    /// whose tensors override (or supply when the last split shard is absent) `per_layer_token_embd.*`.
    pub fn open_with_ple(first: &Path, ple: Option<&Path>) -> Result<Gguf> {
        let mut paths = split_paths(first);
        if let Some(ple_path) = ple {
            // llama.cpp --ple convention: if the final split shard is absent, assume it held only the PLE table
            if paths.len() > 1 && !paths.last().unwrap().exists() {
                paths.pop();
            }
            paths.push(ple_path.to_path_buf());
        }
        let mut g = Gguf { kv: HashMap::new(), tensors: HashMap::new(), order: vec![], paths: paths.clone(), maps: vec![] };
        for (shard, p) in paths.iter().enumerate() {
            let f = File::open(p).with_context(|| format!("open {}", p.display()))?;
            let map = unsafe { Mmap::map(&f)? };
            let mut c = Cursor { b: &map, p: 0, f: p };
            if c.take(4)? != b"GGUF" {
                bail!("{} is not GGUF", p.display());
            }
            let ver = c.u32()?;
            if ver != 3 {
                bail!("gguf version {ver} (want 3)");
            }
            let nt = c.u64()? as usize;
            let nkv = c.u64()? as usize;
            let mut shard_align: Option<u64> = None;
            for _ in 0..nkv {
                let k = c.string()?;
                let t = c.u32()?;
                let v = c.value(t)?;
                if k == "general.alignment" {
                    shard_align = v.as_u64();
                }
                g.kv.entry(k).or_insert(v);
            }
            let align = shard_align.or_else(|| g.kv.get("general.alignment").and_then(|v| v.as_u64())).unwrap_or(32);
            ensure!(align.is_power_of_two(), "{}: general.alignment {align} is not a power of two", p.display());
            // a tensor info is at least 24 bytes (name length, dim count, type, offset)
            ensure!(nt <= (map.len() - c.p) / 24, "{}: {nt} tensors cannot fit in the file", p.display());
            let mut infos = Vec::with_capacity(nt);
            for _ in 0..nt {
                let name = c.string()?;
                let nd = c.u32()? as usize;
                let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
                let ty = GType::from_id(c.u32()?).with_context(|| format!("tensor {name}"))?;
                let off = c.u64()?;
                infos.push((name, dims, ty, off));
            }
            let data = (c.p as u64).div_ceil(align) * align;
            for (name, dims, ty, off) in infos {
                let bad = || format!("tensor {name} in {}: bad shape {dims:?} for {ty:?}", p.display());
                let n = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).with_context(bad)?;
                ensure!(dims.first().is_some_and(|&d| d > 0), bad());
                let bytes = match crate::t16::k2(ty) {
                    // T16: [k, n, experts...], each k x n matrix stored as trellis | suh | svh; k and n in whole 128-wide
                    // Hadamard blocks (numerics::fwht_blocks, the decoders' rotation), which also makes them whole tiles
                    Some(_) => {
                        ensure!(dims.len() >= 2 && dims[1] > 0 && dims[0] % 128 == 0 && dims[1] % 128 == 0, bad());
                        // k, n >= 128 and k * n <= u64::MAX: matrix_bytes cannot overflow
                        (crate::t16::matrix_bytes(ty, dims[0] as usize, dims[1] as usize) as u64).checked_mul(n / dims[0] / dims[1])
                    }
                    None => {
                        let (w, b) = ty.block();
                        ensure!(dims[0] % w as u64 == 0, bad());
                        // ty.row_bytes(dims[0]) * rows, checked
                        (dims[0] / w as u64).checked_mul(b as u64).and_then(|r| r.checked_mul(n / dims[0]))
                    }
                }
                .with_context(bad)?;
                let offset = data.checked_add(off).with_context(bad)?;
                if offset.checked_add(bytes).is_none_or(|e| e > map.len() as u64) {
                    bail!("tensor {name} runs past the end of {}", p.display());
                }
                let ti = TensorInfo { name: name.clone(), dims, ty, shard, offset, bytes };
                g.order.push(name.clone());
                g.tensors.insert(name, ti);
            }
            g.maps.push(map);
        }
        Ok(g)
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not in the model"))
    }

    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.maps[t.shard][t.offset as usize..(t.offset + t.bytes) as usize]
    }

    /// `model::drop_file_pages` on every shard (its mapping, then its page cache); how many.
    pub fn drop_pages(&self) -> usize {
        self.paths.iter().zip(&self.maps).filter(|(p, m)| File::open(p).map(|f| crate::model::drop_file_pages(&f, Some(m))).is_ok()).count()
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.kv.get(key).and_then(|v| v.as_u64()).with_context(|| format!("metadata {key}"))
    }
    pub fn f64(&self, key: &str) -> Result<f64> {
        self.kv.get(key).and_then(|v| v.as_f64()).with_context(|| format!("metadata {key}"))
    }
    pub fn arr_u64(&self, key: &str) -> Result<Vec<u64>> {
        match self.kv.get(key) {
            Some(Value::Arr(v)) => v.iter().map(|x| x.as_u64().context("non-integer array item")).collect(),
            _ => bail!("metadata array {key}"),
        }
    }
}
