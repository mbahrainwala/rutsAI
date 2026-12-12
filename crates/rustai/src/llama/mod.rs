//! llama.cpp backend for NVIDIA (CUDA) and AMD (ROCm/HIP or Vulkan) GPUs, which OpenVINO can't
//! drive. rustAI downloads a pinned prebuilt llama.cpp release for the detected GPU, runs its
//! `llama-server` as a child process per loaded model, and talks to it over HTTP on localhost.

pub mod server;

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use sha2::Digest;

use crate::gpu::{self, Backend};
use crate::models::Progress;
use crate::paths::Paths;

/// The llama.cpp build rustAI uses (the one llama.cpp v1.1.1 points to). Bump together with the
/// checksums below.
pub const LLAMA_BUILD: &str = "b12977";
const RELEASE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download";

/// A release file and its SHA-256 (from the GitHub release).
struct Asset {
    file: &'static str,
    sha256: &'static str,
}

const CUDA_13: [Asset; 2] = [
    Asset {
        file: "llama-b12977-bin-win-cuda-13.5-x64.zip",
        sha256: "9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e",
    },
    Asset {
        file: "cudart-llama-bin-win-cuda-13.5-x64.zip",
        sha256: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
];
const CUDA_12: [Asset; 2] = [
    Asset {
        file: "llama-b12977-bin-win-cuda-12.4-x64.zip",
        sha256: "0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591",
    },
    Asset {
        file: "cudart-llama-bin-win-cuda-12.4-x64.zip",
        sha256: "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    },
];
const ROCM: [Asset; 1] = [Asset {
    file: "llama-b12977-bin-win-rocm-10.0-x64.zip",
    sha256: "b9db5b399f73743623151d88bd246588b733423e8fedc1566228ba08a78d3d9e",
}];
const VULKAN: [Asset; 1] = [Asset {
    file: "llama-b12977-bin-win-vulkan-x64.zip",
    sha256: "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
}];

/// The build variant for `backend` ("cuda-13.5", "cuda-12.4", "rocm-10.0", "vulkan") and its files.
fn variant(backend: Backend) -> Option<(&'static str, &'static [Asset])> {
    match backend {
        Backend::Openvino => None,
        // CUDA 13 builds need a driver that supports CUDA 13; older drivers get the 12.4 build.
        Backend::Cuda if gpu::cuda_driver_version().is_some_and(|v| v < 13.0) => {
            Some(("cuda-12.4", &CUDA_12))
        }
        Backend::Cuda => Some(("cuda-13.5", &CUDA_13)),
        Backend::Rocm => Some(("rocm-10.0", &ROCM)),
        Backend::Vulkan => Some(("vulkan", &VULKAN)),
    }
}

fn install_dir(paths: &Paths, variant: &str) -> PathBuf {
    paths.home.join("llama").join(format!("{LLAMA_BUILD}-{variant}"))
}

fn exe_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// `llama-server` for `backend` if it is installed.
pub fn installed_server(paths: &Paths, backend: Backend) -> Option<PathBuf> {
    let (v, _) = variant(backend)?;
    let exe = install_dir(paths, v).join(exe_name());
    exe.exists().then_some(exe)
}

/// Download (once) and return `llama-server` for `backend`. Every file is checked against its
/// pinned SHA-256 before it is unpacked.
pub fn ensure_server(paths: &Paths, backend: Backend, p: Progress) -> Result<PathBuf> {
    if let Some(exe) = installed_server(paths, backend) {
        return Ok(exe);
    }
    if !cfg!(all(windows, target_arch = "x86_64")) {
        bail!(
            "rustAI downloads llama.cpp automatically only on 64-bit Windows; install llama.cpp yourself \
             and set [gpu] llama_server = \"/path/to/llama-server\""
        );
    }
    let Some((v, assets)) = variant(backend) else {
        bail!("the OpenVINO backend doesn't use llama.cpp");
    };
    let dir = install_dir(paths, v);
    let tmp = dir.with_extension("partial");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let downloads = paths.home.join("llama").join("downloads");
    for a in assets {
        let zip = downloads.join(a.file);
        if !zip.exists() || sha256_file(&zip).ok().as_deref() != Some(a.sha256) {
            p.say(&format!("Downloading llama.cpp {LLAMA_BUILD} ({v}): {}", a.file));
            crate::runtime::download(
                &format!("{RELEASE_URL}/{LLAMA_BUILD}/{}", a.file),
                &zip,
                None,
                Some(p),
            )?;
        }
        let got = sha256_file(&zip)?;
        if got != a.sha256 {
            let _ = std::fs::remove_file(&zip);
            bail!(
                "{} failed its checksum (expected {}, got {got}); the download was deleted, try again",
                a.file,
                a.sha256
            );
        }
        extract_flat(&zip, &tmp).with_context(|| format!("unpacking {}", a.file))?;
    }
    if !tmp.join(exe_name()).exists() {
        bail!("llama.cpp archive did not contain {}", exe_name());
    }
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&tmp, &dir)?;
    // The archives aren't needed once unpacked.
    let _ = std::fs::remove_dir_all(&downloads);
    p.say(&format!("✓ llama.cpp {LLAMA_BUILD} ({v}) installed in {}", dir.display()));
    Ok(dir.join(exe_name()))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Unpack a zip into `dest`, keeping its (flat) layout. Entries escaping `dest` are skipped.
fn extract_flat(zip_path: &Path, dest: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(File::open(zip_path)?)?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out)?;
        } else {
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            io::copy(&mut entry, &mut File::create(&out)?)?;
        }
    }
    Ok(())
}

/// A compute device as llama.cpp names it, e.g. `CUDA0: NVIDIA GeForce RTX 4070 (8188 MiB, 7300 MiB free)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaDevice {
    /// "CUDA0", "ROCm0", "Vulkan0", …
    pub id: String,
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Devices `llama-server` can offload to (`--list-devices`).
pub fn list_devices(exe: &Path) -> Result<Vec<LlamaDevice>> {
    list_devices_with(exe, None)
}

/// Environment variable through which ggml loads one more backend library next to the ones in
/// llama-server's folder (e.g. `ggml-vulkan.dll` into the CUDA build, for the Intel iGPU).
pub const EXTRA_BACKEND_ENV: &str = "GGML_BACKEND_PATH";

/// Like [`list_devices`], with an extra backend library loaded (see [`EXTRA_BACKEND_ENV`]).
pub fn list_devices_with(exe: &Path, extra_backend: Option<&Path>) -> Result<Vec<LlamaDevice>> {
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--list-devices");
    if let Some(dll) = extra_backend {
        cmd.env(EXTRA_BACKEND_ENV, dll);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd
        .output()
        .with_context(|| format!("running {}", exe.display()))?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(parse_devices(&text))
}

fn parse_devices(text: &str) -> Vec<LlamaDevice> {
    let re = regex::Regex::new(r"^\s*([A-Za-z]+\d+):\s*(.*?)\s*\((\d+) MiB, (\d+) MiB free\)")
        .expect("valid regex");
    text.lines()
        .filter_map(|l| {
            let c = re.captures(l)?;
            let mib = |i: usize| c[i].parse::<u64>().ok().map(|m| m * 1024 * 1024);
            Some(LlamaDevice {
                id: c[1].to_string(),
                name: c[2].to_string(),
                total_bytes: mib(3)?,
                free_bytes: mib(4)?,
            })
        })
        .collect()
}

/// The backend rustAI actually uses, the llama-server for it, and the GPU it offloads to.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub backend: Backend,
    pub exe: PathBuf,
    pub device: LlamaDevice,
}

/// Resolve a llama.cpp backend on this machine: install its llama-server if needed and pick the
/// GPU. If the CUDA or ROCm build can't see a GPU (driver problems, unsupported card), fall back
/// to Vulkan. Returns `None` (with the reason logged through `p`) when no llama.cpp GPU works,
/// so the caller uses OpenVINO. Cached per process.
pub fn resolve(
    paths: &Paths,
    wanted: Backend,
    custom_exe: Option<&Path>,
    p: Progress,
) -> Option<Resolved> {
    static CACHE: Mutex<Option<(Backend, Option<Resolved>)>> = Mutex::new(None);
    if let Some((b, r)) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *b == wanted
    {
        return r.clone();
    }
    let mut order = vec![wanted];
    if matches!(wanted, Backend::Cuda | Backend::Rocm) {
        order.push(Backend::Vulkan);
    }
    let mut result = None;
    for backend in order {
        let exe = match custom_exe {
            Some(e) => e.to_path_buf(),
            None => match ensure_server(paths, backend, p) {
                Ok(e) => e,
                Err(e) => {
                    p.say(&format!("! llama.cpp ({backend}) unavailable: {e:#}"));
                    continue;
                }
            },
        };
        let devices = match list_devices(&exe) {
            Ok(d) => d,
            Err(e) => {
                p.say(&format!("! llama.cpp ({backend}) failed to start: {e:#}"));
                continue;
            }
        };
        match pick_device(&devices, gpu::best_discrete(gpu::detect()).map(|g| g.name.as_str())) {
            Some(device) => {
                result = Some(Resolved {
                    backend,
                    exe,
                    device,
                });
                break;
            }
            None => p.say(&format!(
                "! llama.cpp ({backend}) sees no GPU{}",
                if backend == Backend::Vulkan {
                    ""
                } else {
                    "; trying Vulkan"
                }
            )),
        }
    }
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((wanted, result.clone()));
    result
}

/// The llama.cpp backend configured in `cfg` for this machine (installing it if needed), or
/// `None` when models run on OpenVINO.
pub fn plan(paths: &Paths, cfg: &crate::config::GpuConfig, p: Progress) -> Option<Resolved> {
    let backend = cfg.wanted_backend();
    if !backend.is_llama() {
        return None;
    }
    resolve(paths, backend, cfg.llama_server.as_deref().map(Path::new), p)
}

/// The Vulkan backend library of the pinned build (installing that build if needed), which lets
/// a CUDA or ROCm llama-server also use the Intel iGPU. `None` (with the reason through `p`)
/// when it can't be installed.
pub fn vulkan_backend(paths: &Paths, p: Progress) -> Option<PathBuf> {
    let name = if cfg!(windows) { "ggml-vulkan.dll" } else { "libggml-vulkan.so" };
    match ensure_server(paths, Backend::Vulkan, p) {
        Ok(exe) => {
            let dll = exe.parent()?.join(name);
            dll.exists().then_some(dll)
        }
        Err(e) => {
            p.say(&format!("! llama.cpp Vulkan backend unavailable: {e:#}"));
            None
        }
    }
}

/// The iGPU as `r`'s llama-server can use it: the device, and the extra backend library to load
/// for it (`None` when `r` is the Vulkan build itself). Installs the Vulkan build the first time
/// a CUDA/ROCm machine needs it. Cached per process. `Err` says why there is none.
pub fn igpu_for(paths: &Paths, r: &Resolved, p: Progress) -> Result<(LlamaDevice, Option<PathBuf>), String> {
    type Found = Result<(LlamaDevice, Option<PathBuf>), String>;
    static CACHE: Mutex<Option<(PathBuf, Found)>> = Mutex::new(None);
    if let Some((exe, found)) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *exe == r.exe
    {
        return found.clone();
    }
    let found: Found = (|| {
        if !gpu::detect().iter().any(|g| g.integrated) {
            return Err("no integrated GPU found".to_string());
        }
        let extra = match r.backend {
            Backend::Vulkan => None,
            _ => Some(vulkan_backend(paths, p).ok_or("llama.cpp's Vulkan backend (needed for the iGPU) could not be installed")?),
        };
        let devices = list_devices_with(&r.exe, extra.as_deref()).map_err(|e| format!("{e:#}"))?;
        let dev = igpu_device(&devices).ok_or("llama.cpp sees no integrated GPU through Vulkan")?;
        Ok((dev, extra))
    })();
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((r.exe.clone(), found.clone()));
    found
}

/// The integrated GPU among llama.cpp's devices: a Vulkan device named like an integrated GPU
/// Windows reports (or, failing that, an Intel one).
pub fn igpu_device(devices: &[LlamaDevice]) -> Option<LlamaDevice> {
    igpu_among(devices, gpu::detect())
}

fn igpu_among(devices: &[LlamaDevice], gpus: &[gpu::Gpu]) -> Option<LlamaDevice> {
    let same = |a: &str, b: &str| {
        let (a, b) = (a.to_lowercase(), b.to_lowercase());
        a.contains(&b) || b.contains(&a)
    };
    let vulkan = || devices.iter().filter(|d| d.id.starts_with("Vulkan"));
    vulkan()
        .find(|d| gpus.iter().any(|g| g.integrated && same(&d.name, &g.name)))
        .or_else(|| {
            vulkan().find(|d| {
                d.name.to_lowercase().contains("intel")
                    && !gpus.iter().any(|g| !g.integrated && same(&d.name, &g.name))
            })
        })
        .cloned()
}

/// The GPU to offload to: the one named like the PC's main discrete GPU, else the one with
/// the most memory.
fn pick_device(devices: &[LlamaDevice], prefer: Option<&str>) -> Option<LlamaDevice> {
    let prefer = prefer.map(str::to_lowercase);
    devices
        .iter()
        .find(|d| {
            prefer
                .as_deref()
                .is_some_and(|p| d.name.to_lowercase().contains(p) || p.contains(&d.name.to_lowercase()))
        })
        .or_else(|| devices.iter().max_by_key(|d| d.total_bytes))
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_list_devices() {
        let text = "Available devices:\n  Vulkan0: Intel(R) Graphics (18354 MiB, 17586 MiB free)\n  \
                    Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 15900 MiB free)\n";
        let d = parse_devices(text);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].id, "Vulkan0");
        assert_eq!(d[1].name, "AMD Radeon RX 7800 XT");
        assert_eq!(d[1].total_bytes, 16368 * 1024 * 1024);
        // The discrete card is chosen over the iGPU.
        let picked = pick_device(&d, Some("AMD Radeon RX 7800 XT")).unwrap();
        assert_eq!(picked.id, "Vulkan1");
        assert_eq!(pick_device(&d, None).unwrap().id, "Vulkan0");
    }

    #[test]
    fn finds_igpu_next_to_cuda() {
        // The CUDA build with ggml-vulkan.dll added, on an RTX 5060 laptop with an Intel iGPU.
        let text = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8123 MiB, 7043 MiB free)\n  \
                    Vulkan0: NVIDIA GeForce RTX 5060 Laptop GPU (7899 MiB, 7043 MiB free)\n  \
                    Vulkan1: Intel(R) Graphics (16094 MiB, 15326 MiB free)\n";
        let d = parse_devices(text);
        let gpu = |name: &str, integrated| gpu::Gpu {
            name: name.into(),
            vendor: gpu::Vendor::Other,
            vram_bytes: 0,
            integrated,
        };
        let gpus = [gpu("NVIDIA GeForce RTX 5060 Laptop GPU", false), gpu("Intel(R) Graphics", true)];
        assert_eq!(igpu_among(&d, &gpus).unwrap().id, "Vulkan1");
        // Without Windows' list, the Intel Vulkan device is still found.
        assert_eq!(igpu_among(&d, &[]).unwrap().id, "Vulkan1");
        // No Vulkan devices: no iGPU.
        assert!(igpu_among(&d[..1], &gpus).is_none());
    }
}
