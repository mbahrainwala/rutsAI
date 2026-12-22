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

/// The llama.cpp build rustAI uses (latest on 2026-12-21; adds the Qwen4 fixes). Bump together with the
/// checksums below.
pub const LLAMA_BUILD: &str = "b13584";
const RELEASE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download";

/// A release file and its SHA-256 (from the GitHub release).
struct Asset {
    file: &'static str,
    sha256: &'static str,
}

const CUDA_13: [Asset; 2] = [
    Asset {
        file: "llama-b13584-bin-win-cuda-13.5-x64.zip",
        sha256: "3517d60026fdd97df5e972770d32ac14096fe00934a475dadf09d3ad52d573cd",
    },
    Asset {
        file: "cudart-llama-bin-win-cuda-13.5-x64.zip",
        sha256: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
];
const CUDA_12: [Asset; 2] = [
    Asset {
        file: "llama-b13584-bin-win-cuda-12.4-x64.zip",
        sha256: "922db537f07f4b24088c2476643cc88988b12f27df6b7c2315a02a9d6e0685ea",
    },
    Asset {
        file: "cudart-llama-bin-win-cuda-12.4-x64.zip",
        sha256: "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    },
];
const ROCM: [Asset; 1] = [Asset {
    file: "llama-b13584-bin-win-rocm-10.0-x64.zip",
    sha256: "ca99b493ee7ca04eab513548c048f3a750d9d2945f1fc754be93880d5299d43d",
}];
const VULKAN: [Asset; 1] = [Asset {
    file: "llama-b13584-bin-win-vulkan-x64.zip",
    sha256: "7d4e626f47b5e200819ab21745386cd745dbcf0e8fc5015418ee30740eb5cf0f",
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
    paths
        .home
        .join("llama")
        .join(format!("{LLAMA_BUILD}-{variant}"))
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
            p.say(&format!(
                "Downloading llama.cpp {LLAMA_BUILD} ({v}): {}",
                a.file
            ));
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
    p.say(&format!(
        "✓ llama.cpp {LLAMA_BUILD} ({v}) installed in {}",
        dir.display()
    ));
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
    let out = std::process::Command::new(exe)
        .arg("--list-devices")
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
        match pick_device(
            &devices,
            gpu::best_discrete(gpu::detect()).map(|g| g.name.as_str()),
        ) {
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
    resolve(
        paths,
        backend,
        cfg.llama_server.as_deref().map(Path::new),
        p,
    )
}

/// Whether llama.cpp's device `d` is a discrete GPU: named like one Windows reports as not
/// integrated (an Intel iGPU driven through Vulkan is not).
pub fn is_discrete(d: &LlamaDevice) -> bool {
    is_discrete_among(d, gpu::detect())
}

fn is_discrete_among(d: &LlamaDevice, gpus: &[gpu::Gpu]) -> bool {
    let name = d.name.to_lowercase();
    gpus.iter().any(|g| {
        let g_name = g.name.to_lowercase();
        !g.integrated && (name.contains(&g_name) || g_name.contains(&name))
    })
}

/// The GPU to offload to: the one named like the PC's main discrete GPU, else the one with
/// the most memory.
fn pick_device(devices: &[LlamaDevice], prefer: Option<&str>) -> Option<LlamaDevice> {
    let prefer = prefer.map(str::to_lowercase);
    devices
        .iter()
        .find(|d| {
            prefer.as_deref().is_some_and(|p| {
                d.name.to_lowercase().contains(p) || p.contains(&d.name.to_lowercase())
            })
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
    fn tells_discrete_from_integrated() {
        // An RTX 5060 laptop with an Intel iGPU, as llama.cpp's CUDA and Vulkan builds list them.
        let text = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8123 MiB, 7043 MiB free)\n  \
                    Vulkan1: Intel(R) Graphics (16094 MiB, 15326 MiB free)\n";
        let d = parse_devices(text);
        let gpu = |name: &str, integrated| gpu::Gpu {
            name: name.into(),
            vendor: gpu::Vendor::Other,
            vram_bytes: 0,
            integrated,
        };
        let gpus = [
            gpu("NVIDIA GeForce RTX 5060 Laptop GPU", false),
            gpu("Intel(R) Graphics", true),
        ];
        assert!(is_discrete_among(&d[0], &gpus));
        assert!(!is_discrete_among(&d[1], &gpus));
        // A GPU Windows didn't report is not assumed to be discrete.
        assert!(!is_discrete_among(&d[0], &[]));
    }
}
