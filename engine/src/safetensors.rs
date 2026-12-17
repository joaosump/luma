//! Minimal mmap reader for sharded HF safetensors checkpoints (model.safetensors.index.json).

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensors {
    pub files: Vec<PathBuf>,
    maps: Vec<Option<Mmap>>,
    pub tensors: HashMap<String, StTensor>,
}

impl SafeTensors {
    /// Open only the shards that hold `wanted` tensors (all shards if `wanted` is empty).
    pub fn open(dir: &Path, wanted: &[&str]) -> Result<SafeTensors> {
        let idx: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).context("index json")?)?;
        let wm = idx["weight_map"].as_object().context("weight_map")?;
        let mut files: Vec<String> = vec![];
        for (name, f) in wm {
            if wanted.is_empty() || wanted.contains(&name.as_str()) {
                let f = f.as_str().with_context(|| format!("index json: {name} file is not a string"))?.to_string();
                if !files.contains(&f) {
                    files.push(f);
                }
            }
        }
        let mut st = SafeTensors { files: vec![], maps: vec![], tensors: HashMap::new() };
        for f in &files {
            st.add_file(&dir.join(f))?;
        }
        Ok(st)
    }

    /// One standalone .safetensors file.
    pub fn open_file(path: &Path) -> Result<SafeTensors> {
        let mut st = SafeTensors { files: vec![], maps: vec![], tensors: HashMap::new() };
        st.add_file(path)?;
        Ok(st)
    }

    fn add_file(&mut self, p: &Path) -> Result<()> {
        let fi = self.files.len();
        let file = File::open(p).with_context(|| format!("open {}", p.display()))?;
        let map = unsafe { Mmap::map(&file)? };
        ensure!(map.len() >= 8, "{}: shorter than a safetensors header", p.display());
        let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
        ensure!(n <= map.len() - 8, "{}: header length {n} runs past the end", p.display());
        let hdr: serde_json::Value = serde_json::from_slice(&map[8..8 + n]).with_context(|| format!("{} header", p.display()))?;
        for (name, v) in hdr.as_object().context("header")? {
            if name == "__metadata__" {
                continue;
            }
            let bad = || format!("{name} in {}: bad shape or data_offsets", p.display());
            let off = v["data_offsets"].as_array().with_context(bad)?;
            let at = |i: usize| off.get(i).and_then(|o| o.as_u64()).and_then(|o| (8 + n).checked_add(o as usize));
            let t = StTensor {
                dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                shape: v["shape"].as_array().with_context(bad)?.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>().with_context(bad)?,
                file: fi,
                start: at(0).with_context(bad)?,
                end: at(1).with_context(bad)?,
            };
            ensure!(t.start <= t.end, bad());
            if t.end > map.len() {
                bail!("{name} runs past the end of {}", p.display());
            }
            // the bytes are what the shape and dtype say (readers size rows from the shape, not the offsets); a dtype
            // this table lacks is left to its reader, which names the dtypes it takes
            if let Some(sz) = dtype_bytes(&t.dtype) {
                let want = t.shape.iter().try_fold(sz, |a, &d| a.checked_mul(d));
                ensure!(want == Some(t.end - t.start), "{name} in {}: {} bytes for shape {:?} of {}", p.display(), t.end - t.start, t.shape, t.dtype);
            }
            self.tensors.insert(name.clone(), t);
        }
        self.files.push(p.to_path_buf());
        self.maps.push(Some(map));
        Ok(())
    }

    pub fn get(&self, name: &str) -> Result<&StTensor> {
        self.tensors.get(name).with_context(|| format!("safetensors: no {name}"))
    }

    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        &self.maps[t.file].as_ref().unwrap()[t.start..t.end]
    }

    /// `model::drop_file_pages` on every shard opened (its mapping, then its page cache); how many.
    pub fn drop_pages(&self) -> usize {
        self.files.iter().zip(&self.maps).filter(|(p, m)| File::open(p).map(|f| crate::model::drop_file_pages(&f, m.as_ref())).is_ok()).count()
    }

    /// `experts::prefetch_file` (readahead on the cold-io helpers) of every shard opened, whole.
    #[cfg(feature = "cuda")]
    pub fn prefetch(&self) {
        crate::experts::prefetch_file(self.maps.iter().flatten().map(|m| &m[..]));
    }
}

/// Bytes per element of a safetensors dtype (the fixed-size ones).
fn dtype_bytes(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}
