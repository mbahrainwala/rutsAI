//! The hardware of the PC this runs on: RAM and display adapters. Used by `rustai` to pick
//! backends and by both `rustai` and `rai` to suggest models that fit.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Other,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gpu {
    pub name: String,
    pub vendor: Vendor,
    /// Dedicated memory in bytes (for integrated GPUs, the shared-memory budget Windows reports).
    pub vram_bytes: u64,
    pub integrated: bool,
}

impl Gpu {
    pub fn describe(&self) -> String {
        format!(
            "{} ({:.0} GB{})",
            self.name,
            self.vram_bytes as f64 / 1e9,
            if self.integrated { ", integrated" } else { "" }
        )
    }
}

/// Total physical memory in bytes.
pub fn total_ram() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.total_memory()
}

/// The GPUs in this PC, detected once per process.
pub fn detect() -> &'static [Gpu] {
    static GPUS: OnceLock<Vec<Gpu>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let mut gpus = os_gpus();
        // nvidia-smi knows NVIDIA memory exactly (the registry value can be missing).
        for (name, vram) in nvidia_smi_gpus() {
            match gpus.iter_mut().find(|g| g.vendor == Vendor::Nvidia) {
                Some(g) if g.vram_bytes == 0 => g.vram_bytes = vram,
                Some(_) => {}
                None => gpus.push(Gpu {
                    name,
                    vendor: Vendor::Nvidia,
                    vram_bytes: vram,
                    integrated: false,
                }),
            }
        }
        gpus
    })
}

/// The discrete NVIDIA/AMD GPU with the most memory, if any.
pub fn best_discrete(gpus: &[Gpu]) -> Option<&Gpu> {
    gpus.iter()
        .filter(|g| !g.integrated && matches!(g.vendor, Vendor::Nvidia | Vendor::Amd))
        .max_by_key(|g| g.vram_bytes)
}

fn vendor_of(name: &str, provider: &str) -> Vendor {
    let s = format!("{name} {provider}").to_lowercase();
    if s.contains("nvidia") {
        Vendor::Nvidia
    } else if s.contains("amd") || s.contains("radeon") || s.contains("advanced micro devices") {
        Vendor::Amd
    } else if s.contains("intel") {
        Vendor::Intel
    } else {
        Vendor::Other
    }
}

/// Integrated GPUs share system memory: Intel graphics other than Arc, and AMD APUs (whose
/// names carry no model number, e.g. "AMD Radeon(TM) Graphics" or "Radeon 780M").
fn is_integrated(name: &str, vendor: Vendor) -> bool {
    let l = name.to_lowercase();
    match vendor {
        Vendor::Intel => {
            !l.contains("arc(tm) a")
                && !l.contains("arc a")
                && !l.contains("arc(tm) b")
                && !l.contains("arc b")
        }
        Vendor::Amd => {
            let discrete = regex::Regex::new(
                r"(?i)\brx\s*\d|pro\s*w\d|radeon\s*vii|instinct|radeon\s*pro\s*\d",
            )
            .expect("valid regex");
            !discrete.is_match(name)
        }
        Vendor::Nvidia => false,
        Vendor::Other => true,
    }
}

/// Display adapters from the OS. Windows: the display-class registry keys (name, provider and
/// the 64-bit memory size, which WMI caps at 4 GB).
fn os_gpus() -> Vec<Gpu> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let script = r#"$k='HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'; Get-ChildItem $k -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue; if ($p.DriverDesc) { "{0}`t{1}`t{2}" -f $p.DriverDesc, $p.'HardwareInformation.qwMemorySize', $p.ProviderName } }"#;
    let Ok(out) = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
    else {
        return Vec::new();
    };
    parse_os_gpus(&String::from_utf8_lossy(&out.stdout))
}

fn parse_os_gpus(text: &str) -> Vec<Gpu> {
    let mut gpus: Vec<Gpu> = Vec::new();
    for line in text.lines() {
        let mut parts = line.split('\t');
        let name = parts.next().unwrap_or("").trim().to_string();
        if name.is_empty()
            || name.to_lowercase().contains("basic display")
            || name.to_lowercase().contains("remote")
        {
            continue;
        }
        let vram = parts
            .next()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let provider = parts.next().unwrap_or("").trim();
        let vendor = vendor_of(&name, provider);
        if gpus.iter().any(|g| g.name == name) {
            continue;
        }
        gpus.push(Gpu {
            integrated: is_integrated(&name, vendor),
            name,
            vendor,
            vram_bytes: vram,
        });
    }
    gpus
}

/// (name, memory bytes) for each NVIDIA GPU, from nvidia-smi (empty if it isn't installed).
fn nvidia_smi_gpus() -> Vec<(String, u64)> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let (name, mib) = l.rsplit_once(',')?;
            Some((
                name.trim().to_string(),
                mib.trim().parse::<u64>().ok()? * 1024 * 1024,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_registry_lines() {
        let text = "Intel(R) Graphics\t19327352832\tIntel Corporation\n\
                    NVIDIA GeForce RTX 4070 Laptop GPU\t8585740288\tNVIDIA\n\
                    Microsoft Basic Display Adapter\t\tMicrosoft\n";
        let g = parse_os_gpus(text);
        assert_eq!(g.len(), 2);
        assert!(g[0].integrated && g[0].vendor == Vendor::Intel);
        assert!(!g[1].integrated && g[1].vendor == Vendor::Nvidia);
        assert_eq!(best_discrete(&g).unwrap().vram_bytes, 8585740288);
    }

    #[test]
    fn amd_integrated_vs_discrete() {
        assert!(is_integrated("AMD Radeon(TM) Graphics", Vendor::Amd));
        assert!(is_integrated("AMD Radeon 780M Graphics", Vendor::Amd));
        assert!(!is_integrated("AMD Radeon RX 7900 XTX", Vendor::Amd));
        assert!(!is_integrated(
            "Intel(R) Arc(TM) A770 Graphics",
            Vendor::Intel
        ));
        assert!(is_integrated("Intel(R) Iris(R) Xe Graphics", Vendor::Intel));
    }
}
