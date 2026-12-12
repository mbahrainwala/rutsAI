//! `rustai setup` / `rustai doctor`: installs the OpenVINO GenAI runtime and the conversion venv,
//! and reports which devices OpenVINO can see.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use openvino_genai_sys::{Api, OV_OK, cstr, ov_available_devices_t, ov_core_t};

use crate::paths::Paths;

/// Pinned runtime. 2026.5.0.0's Windows archive decodes ~20x slower on NPU 3720 than 2026.5.1
/// (measured 1.0 vs 18.4 tok/s on Qwen2.5-1.5B INT4), so older installs are upgraded by `setup`.
pub const OV_VERSION: &str = "2026.5.1.0";
/// Prefix of the runtime's `version.txt` for the pinned release.
pub const OV_VERSION_TXT_PREFIX: &str = "2026.5.1";
pub const OV_ARCHIVE_URL: &str = "https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5.1/windows/openvino_genai_windows_2026.5.1.0_x86_64.zip";

/// Python packages for HF -> OpenVINO IR conversion. Versions are pinned to the runtime above
/// so the exported tokenizer/detokenizer IR matches `openvino_tokenizers.dll`.
pub const VENV_PACKAGES: &[&str] = &[
    "openvino~=2026.5.1",
    "openvino-tokenizers~=2026.5.1",
    "optimum-intel[openvino]",
    "nncf",
    "torch",
    "transformers",
    "accelerate",
    "sentencepiece",
    "tiktoken",
    "protobuf",
];
pub const TORCH_CPU_INDEX: &str = "https://download.pytorch.org/whl/cpu";

pub fn load_api(paths: &Paths) -> Result<Api> {
    Api::load(&paths.runtime_dir()).map_err(|e| anyhow::anyhow!(e))
}

/// Installed runtime version (first line of `version.txt`), if any.
pub fn installed_version(paths: &Paths) -> Option<String> {
    if !paths
        .runtime_dir()
        .join("bin/intel64/Release/openvino_genai_c.dll")
        .exists()
    {
        return None;
    }
    let v = std::fs::read_to_string(paths.runtime_dir().join("version.txt")).unwrap_or_default();
    Some(v.trim().to_string())
}

pub fn setup(paths: &Paths, archive: Option<PathBuf>, skip_venv: bool) -> Result<()> {
    let installed = installed_version(paths);
    if let Some(v) = installed
        .as_deref()
        .filter(|v| !v.starts_with(OV_VERSION_TXT_PREFIX))
    {
        println!("Upgrading OpenVINO GenAI runtime {v} -> {OV_VERSION}…");
        std::fs::remove_dir_all(paths.runtime_root())?;
        // Blobs compiled by another NPU compiler/plugin build must not be reused.
        let _ = std::fs::remove_dir_all(paths.npu_cache());
    }
    if installed
        .as_deref()
        .is_some_and(|v| v.starts_with(OV_VERSION_TXT_PREFIX))
    {
        println!(
            "✓ OpenVINO GenAI runtime {OV_VERSION} already installed at {}",
            paths.runtime_root().display()
        );
    } else {
        let zip_path = match archive {
            Some(p) => p,
            None => {
                let dest = paths.home.join(format!("openvino_genai_{OV_VERSION}.zip"));
                if !dest.exists() {
                    println!("Downloading OpenVINO GenAI {OV_VERSION} runtime…");
                    download(OV_ARCHIVE_URL, &dest, None, None)?;
                }
                dest
            }
        };
        println!("Extracting {}…", zip_path.display());
        extract_strip_top(&zip_path, &paths.runtime_root())?;
        if zip_path.starts_with(&paths.home) {
            let _ = std::fs::remove_file(&zip_path);
        }
        println!("✓ Runtime installed at {}", paths.runtime_root().display());
    }

    if skip_venv {
        println!(
            "Skipping conversion venv (--skip-venv). Only pre-converted OpenVINO models can be pulled."
        );
    } else {
        ensure_venv(paths)?;
    }

    std::fs::create_dir_all(paths.models())?;
    std::fs::create_dir_all(paths.npu_cache())?;
    println!();
    doctor(paths)
}

/// Create the managed Python venv used only for model conversion.
pub fn ensure_venv(paths: &Paths) -> Result<()> {
    if paths.venv_optimum_cli().exists() {
        println!("✓ Conversion venv ready at {}", paths.venv().display());
        return Ok(());
    }
    let python = find_python()?;
    println!("Creating conversion venv with {python}…");
    run(Command::new(&python).args(["-m", "venv"]).arg(paths.venv()))?;
    let py = paths.venv_python();
    run(Command::new(&py).args(["-m", "pip", "install", "--upgrade", "pip"]))?;
    println!("Installing optimum-intel + OpenVINO {OV_VERSION} tooling (CPU-only torch)…");
    run(Command::new(&py)
        .args(["-m", "pip", "install", "--extra-index-url", TORCH_CPU_INDEX])
        .args(VENV_PACKAGES))?;
    println!("✓ Conversion venv ready");
    Ok(())
}

fn find_python() -> Result<String> {
    for cand in ["python", "py"] {
        if Command::new(cand)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Ok(cand.to_string());
        }
    }
    bail!("Python 3.10+ is required for model conversion but was not found on PATH")
}

pub fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status().with_context(|| format!("running {cmd:?}"))?;
    if !status.success() {
        bail!("command failed ({status}): {cmd:?}");
    }
    Ok(())
}

pub fn doctor(paths: &Paths) -> Result<()> {
    println!("rustAI home:     {}", paths.home.display());
    println!("Models folder:   {}", paths.models().display());
    let api = match load_api(paths) {
        Ok(a) => a,
        Err(e) => {
            println!("✗ Runtime:       {e}");
            bail!("runtime missing");
        }
    };
    let version = installed_version(paths).unwrap_or_default();
    if version.starts_with(OV_VERSION_TXT_PREFIX) {
        println!("✓ Runtime:       OpenVINO GenAI {version}");
    } else {
        println!(
            "! Runtime:       OpenVINO GenAI {version} (expected {OV_VERSION}; run `rustai setup` to upgrade)"
        );
    }

    let devices = available_devices(&api)?;
    println!("  Devices:       {}", devices.join(", "));
    if devices.iter().any(|d| d == "NPU") {
        let name = device_property(&api, "NPU", "FULL_DEVICE_NAME").unwrap_or_default();
        let drv = device_property(&api, "NPU", "NPU_DRIVER_VERSION").unwrap_or_default();
        let arch = device_property(&api, "NPU", "DEVICE_ARCHITECTURE").unwrap_or_default();
        println!("✓ NPU:           {name} (arch {arch}, driver {drv})");
    } else {
        println!("✗ NPU:           not visible to OpenVINO. Install/update the Intel NPU driver.");
    }

    if let Ok(map) = device_map(&api) {
        match &map.igpu {
            Some(g) => println!(
                "✓ iGPU:          {g} — {}",
                device_property(&api, g, "FULL_DEVICE_NAME").unwrap_or_default()
            ),
            None => println!("- iGPU:          none found (`--device igpu` unavailable)"),
        }
        println!(
            "✓ CPU:           {}",
            device_property(&api, "CPU", "FULL_DEVICE_NAME").unwrap_or_default()
        );
        if !map.excluded.is_empty() {
            println!(
                "  Never used:    {} (discrete GPU: separate memory)",
                map.excluded.join(", ")
            );
        }
        println!(
            "  RAM:           {:.1} GB",
            crate::models::total_ram() as f64 / 1e9
        );
    }

    if paths.venv_optimum_cli().exists() {
        println!("✓ Converter:     {}", paths.venv().display());
    } else {
        println!(
            "- Converter:     not installed (`rustai setup` creates it; needed only for non-OpenVINO repos)"
        );
    }
    Ok(())
}

pub fn available_devices(api: &Api) -> Result<Vec<String>> {
    unsafe {
        let mut core: *mut ov_core_t = std::ptr::null_mut();
        let st = (api.ov_core_create)(&mut core);
        if st != OV_OK {
            bail!("ov_core_create: {}", api.error_message(st));
        }
        let mut devs = ov_available_devices_t {
            devices: std::ptr::null_mut(),
            size: 0,
        };
        let st = (api.ov_core_get_available_devices)(core, &mut devs);
        let mut out = Vec::new();
        if st == OV_OK {
            for i in 0..devs.size {
                out.push(cstr(*devs.devices.add(i)));
            }
            (api.ov_available_devices_free)(&mut devs);
        }
        (api.ov_core_free)(core);
        if st != OV_OK {
            bail!("ov_core_get_available_devices: {}", api.error_message(st));
        }
        Ok(out)
    }
}

/// Map rustAI devices to OpenVINO device names. Only an *integrated* GPU is ever used for `igpu`;
/// discrete GPUs (e.g. an NVIDIA card, which OpenVINO may list as GPU.1) are recorded as excluded,
/// and an Intel discrete GPU is remembered as `dgpu` for draft models.
pub fn device_map(api: &Api) -> Result<crate::device::DeviceMap> {
    let mut map = crate::device::DeviceMap::default();
    let gops = |d: &str| {
        device_property(api, d, "DEVICE_GOPS").and_then(|v| crate::device::parse_gops(&v))
    };
    for d in available_devices(api)? {
        if d == "NPU" {
            map.npu = true;
            if let Some(g) = gops(&d) {
                map.gops.insert("npu".into(), g);
            }
        } else if d.starts_with("GPU") {
            let kind = device_property(api, &d, "DEVICE_TYPE")
                .unwrap_or_default()
                .to_lowercase();
            let name = device_property(api, &d, "FULL_DEVICE_NAME").unwrap_or_default();
            let integrated = kind.contains("integrated")
                && !name.contains("dGPU")
                && !name.to_lowercase().contains("nvidia");
            let intel = !name.to_lowercase().contains("nvidia")
                && !name.to_lowercase().contains("amd")
                && !name.to_lowercase().contains("radeon");
            if integrated && map.igpu.is_none() {
                if let Some(g) = gops(&d) {
                    map.gops.insert("igpu".into(), g);
                }
                map.igpu = Some(d);
            } else {
                if !integrated && intel && map.dgpu.is_none() {
                    if let Some(g) = gops(&d) {
                        map.gops.insert("dgpu".into(), g);
                    }
                    map.dgpu = Some(d.clone());
                }
                map.excluded.push(format!("{d} ({name})"));
            }
        }
    }
    Ok(map)
}

/// Names of NVIDIA/AMD graphics cards installed in this PC (from Windows, since OpenVINO can't
/// see them). Queried once, on first use.
pub fn other_gpus() -> &'static [String] {
    static GPUS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    GPUS.get_or_init(|| {
        if !cfg!(windows) {
            return Vec::new();
        }
        let out = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_VideoController).Name",
            ])
            .output();
        let Ok(out) = out else { return Vec::new() };
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|n| {
                let l = n.to_lowercase();
                l.contains("nvidia") || l.contains("radeon") || l.contains("amd")
            })
            .map(String::from)
            .collect()
    })
}

/// "Intel(R) AI Boost (arch 3720, driver 1005600)" or a not-found note.
pub fn npu_description(api: &Api) -> String {
    match device_property(api, "NPU", "FULL_DEVICE_NAME") {
        Some(name) => format!(
            "{name} (arch {}, driver {})",
            device_property(api, "NPU", "DEVICE_ARCHITECTURE").unwrap_or_default(),
            device_property(api, "NPU", "NPU_DRIVER_VERSION").unwrap_or_default()
        ),
        None => "NPU not found".into(),
    }
}

fn device_property(api: &Api, device: &str, key: &str) -> Option<String> {
    let dev = std::ffi::CString::new(device).ok()?;
    let key = std::ffi::CString::new(key).ok()?;
    unsafe {
        let mut core: *mut ov_core_t = std::ptr::null_mut();
        if (api.ov_core_create)(&mut core) != OV_OK {
            return None;
        }
        let mut val: *mut std::ffi::c_char = std::ptr::null_mut();
        let st = (api.ov_core_get_property)(core, dev.as_ptr(), key.as_ptr(), &mut val);
        let res = (st == OV_OK).then(|| cstr(val));
        if !val.is_null() {
            (api.ov_free)(val);
        }
        (api.ov_core_free)(core);
        res
    }
}

/// Stream `url` to `dest`, showing a progress bar (or, for non-interactive progress, logging every
/// ~10% of large files). Writes to `dest.part` and renames on success.
pub fn download(
    url: &str,
    dest: &Path,
    bearer: Option<&str>,
    progress: Option<crate::models::Progress>,
) -> Result<()> {
    let quiet = progress.is_some_and(|p| !p.interactive);
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .timeout(None)
        .build()?;
    let mut req = client.get(url);
    if let Some(t) = bearer {
        req = req.bearer_auth(t);
    }
    let mut resp = req
        .send()?
        .error_for_status()
        .with_context(|| format!("GET {url}"))?;
    let total = resp.content_length().unwrap_or(0);
    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        ProgressBar::new(total)
    };
    let mut next_report = 10u64;
    pb.set_style(
        ProgressStyle::with_template(
            "  {msg:30!} {bar:30} {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>12} {eta}",
        )
        .unwrap(),
    );
    pb.set_message(
        dest.file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
    );
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = dest.with_extension(format!(
        "{}part",
        dest.extension()
            .map(|e| format!("{}.", e.to_string_lossy()))
            .unwrap_or_default()
    ));
    let mut file = File::create(&part)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        pb.inc(n as u64);
        if let Some(p) = progress.filter(|_| quiet && total > 50_000_000) {
            let pct = pb.position() * 100 / total;
            if pct >= next_report {
                p.say(&format!("      {pct}% of {:.2} GB", total as f64 / 1e9));
                next_report = pct / 10 * 10 + 10;
            }
        }
    }
    file.flush()?;
    drop(file);
    pb.finish_and_clear();
    std::fs::rename(&part, dest)?;
    Ok(())
}

/// Extract a zip whose entries all sit under one top-level folder, dropping that folder.
fn extract_strip_top(zip_path: &Path, dest: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(File::open(zip_path)?)?;
    std::fs::create_dir_all(dest)?;
    let pb = ProgressBar::new(archive.len() as u64);
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let stripped: PathBuf = rel.components().skip(1).collect();
        if stripped.as_os_str().is_empty() {
            continue;
        }
        let out = dest.join(stripped);
        if entry.is_dir() {
            std::fs::create_dir_all(&out)?;
        } else {
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            io::copy(&mut entry, &mut File::create(&out)?)?;
        }
        pb.inc(1);
    }
    pb.finish_and_clear();
    Ok(())
}
