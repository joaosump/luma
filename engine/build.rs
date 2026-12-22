use std::hash::{DefaultHasher, Hash, Hasher};
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    commit();
    kernels();
}

/// `LUMA_COMMIT` (crate::COMMIT): the commit the sources are at, for `--version`, the startup log and the dashboard.
/// A build outside a git checkout (a source archive) takes it from the `LUMA_COMMIT` variable, else "unknown".
fn commit() {
    println!("cargo:rerun-if-env-changed=LUMA_COMMIT");
    let git = |args: &[&str]| -> Option<String> {
        let o = Command::new("git").args(args).output().ok()?;
        let s = String::from_utf8(o.stdout).ok()?.trim().to_string();
        (o.status.success() && !s.is_empty()).then_some(s)
    };
    // run again when HEAD moves: HEAD itself (a checkout), the branch it names (a commit) and packed-refs (a gc)
    let mut watch = vec!["HEAD".to_string(), "packed-refs".to_string()];
    watch.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for p in watch.iter().filter_map(|r| git(&["rev-parse", "--path-format=absolute", "--git-path", r])) {
        println!("cargo:rerun-if-changed={p}");
    }
    let commit = env::var("LUMA_COMMIT").ok().filter(|c| !c.is_empty()).or_else(|| git(&["rev-parse", "--short=7", "HEAD"]));
    println!("cargo:rustc-env=LUMA_COMMIT={}", commit.as_deref().unwrap_or("unknown"));
}

/// The CUDA kernels (`src/kernels/luma.cu` and its headers) as one fatbin for the architectures in `CUDA_ARCHS`, and with
/// 120 among them `sm120a.cu` as a second one for sm_120a (empty without). A build script rerun that leaves the kernels,
/// the architectures and nvcc (its path and `--version`) as they were (a new commit) keeps the fatbins.
fn kernels() {
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCHS");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("luma.fatbin");
    let out_120a = out.with_file_name("sm120a.fatbin");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        fs::write(&out, []).unwrap();
        fs::write(&out_120a, []).unwrap();
        return;
    }
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        for p in ["/usr/local/cuda-13/bin/nvcc", "/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "nvcc".to_string()
    });
    // 86 = RTX 3090; 120 = RTX 5090
    let archs = env::var("CUDA_ARCHS").unwrap_or_else(|_| "86,120".into());
    let archs: Vec<&str> = archs.split(',').map(str::trim).collect();
    assert!(
        archs.iter().all(|a| !a.is_empty() && a.bytes().all(|b| b.is_ascii_digit())),
        "CUDA_ARCHS={:?}: compute capabilities without the dot, comma separated (e.g. 86,120)",
        archs.join(",")
    );
    let flags = ["--fatbin", "-std=c++17", "-O3", "--prec-div=true", "--prec-sqrt=true", "-lineinfo"];
    let stamp = out.with_extension("stamp");
    // an in-place toolkit upgrade keeps nvcc's path: its version is in the key too
    let version = Command::new(&nvcc).arg("--version").output().map(|o| o.stdout).unwrap_or_default();
    let key = {
        let mut h = DefaultHasher::new();
        (&nvcc, &version, &archs, flags).hash(&mut h);
        let mut files: Vec<PathBuf> = fs::read_dir("src/kernels").unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        for f in files {
            (f.to_string_lossy().into_owned(), fs::read(&f).unwrap()).hash(&mut h);
        }
        format!("{:016x}", h.finish())
    };
    if out.metadata().is_ok_and(|m| m.len() > 0) && out_120a.exists() && fs::read_to_string(&stamp).is_ok_and(|s| s == key) {
        return;
    }
    let compile = |archs: &[&str], src: &str, out: &PathBuf| {
        let mut cmd = Command::new(&nvcc);
        cmd.args(flags);
        for a in archs {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        cmd.args([src, "-o"]).arg(out);
        let st = cmd.status().expect("nvcc is required for the cuda feature");
        assert!(st.success(), "kernel compilation failed: {src}");
    };
    compile(&archs, "src/kernels/luma.cu", &out);
    if archs.contains(&"120") {
        compile(&["120a"], "src/kernels/sm120a.cu", &out_120a);
    } else {
        fs::write(&out_120a, []).unwrap();
    }
    fs::write(&stamp, key).unwrap();
}
