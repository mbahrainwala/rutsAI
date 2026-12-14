//! `rustai setup`: find GPUs and NPUs that have no working driver and offer to install the
//! vendor's driver tool with winget: Intel Driver & Support Assistant (NPU, Intel graphics) or
//! the NVIDIA App. Windows only; nothing is installed without the user's yes.

use std::process::Command;

/// A vendor whose GPU/NPU needs a driver, and the devices that showed it.
#[derive(Clone, Debug, PartialEq)]
pub struct Need {
    pub vendor: Vendor,
    pub devices: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    Intel,
    Nvidia,
    Amd,
}

impl Vendor {
    fn name(self) -> &'static str {
        match self {
            Vendor::Intel => "Intel",
            Vendor::Nvidia => "NVIDIA",
            Vendor::Amd => "AMD",
        }
    }

    /// The winget package that installs this vendor's drivers: (id, source, display name).
    fn winget(self) -> Option<(&'static str, &'static str, &'static str)> {
        match self {
            Vendor::Intel => Some((
                "Intel.IntelDriverAndSupportAssistant",
                "winget",
                "Intel Driver & Support Assistant",
            )),
            // The NVIDIA App, from the Microsoft Store catalog (winget's own has none).
            Vendor::Nvidia => Some(("XP8CLZL93F5Z4P", "msstore", "NVIDIA App")),
            Vendor::Amd => None,
        }
    }

    fn download_page(self) -> &'static str {
        match self {
            Vendor::Intel => "https://www.intel.com/content/www/us/en/support/detect.html",
            Vendor::Nvidia => "https://www.nvidia.com/en-us/software/nvidia-app/",
            Vendor::Amd => "https://www.amd.com/en/support/download/drivers.html",
        }
    }

    /// What to do once the tool is installed.
    fn next_step(self) -> &'static str {
        match self {
            Vendor::Intel => {
                "Open \"Intel Driver & Support Assistant\" from the Start menu and install the graphics and NPU drivers it offers"
            }
            Vendor::Nvidia => "Open the NVIDIA App and install the driver it offers under Drivers",
            Vendor::Amd => "Install AMD Software: Adrenalin Edition from the page above",
        }
    }
}

/// Intel, NVIDIA and AMD display adapters and NPUs on this PC that have no working driver,
/// grouped by vendor. Empty when everything has a driver (or off Windows).
pub fn missing() -> Vec<Need> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let script = "Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VEN_(8086|10DE|1002)&' } | \
                  ForEach-Object { '{0}|{1}|{2}|{3}' -f $_.InstanceId, $_.Status, $_.Class, $_.FriendlyName }";
    let Ok(out) = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
    else {
        return Vec::new();
    };
    let mut needs = parse(&String::from_utf8_lossy(&out.stdout));
    // An NVIDIA card whose driver can't run CUDA (too old, or broken) needs a new one too.
    if let Some(n) = needs_cuda_driver() {
        match needs.iter_mut().find(|x| x.vendor == Vendor::Nvidia) {
            Some(x) => x.devices.push(n),
            None => needs.push(Need {
                vendor: Vendor::Nvidia,
                devices: vec![n],
            }),
        }
    }
    needs
}

/// An NVIDIA GPU that Windows lists with a driver, but whose driver reports no CUDA support.
fn needs_cuda_driver() -> Option<String> {
    let gpus = crate::gpu::detect();
    let nvidia = gpus
        .iter()
        .find(|g| g.vendor == crate::gpu::Vendor::Nvidia)?;
    match crate::gpu::cuda_driver_version() {
        Some(v) if v >= 12.0 => None,
        Some(v) => Some(format!(
            "{} (driver supports CUDA {v}, rustAI needs 12 or newer)",
            nvidia.name
        )),
        None => Some(format!(
            "{} (driver doesn't report CUDA support)",
            nvidia.name
        )),
    }
}

/// Parse `InstanceId|Status|Class|FriendlyName` lines. A display adapter or NPU needs a driver
/// when Windows reports a problem with it, or runs it on the "Microsoft Basic Display Adapter"
/// fallback. A device with no driver at all has no class (or "Other devices"); it counts when
/// it's a PCI display controller (class code 03) or processing accelerator (12).
fn parse(text: &str) -> Vec<Need> {
    let mut needs: Vec<Need> = Vec::new();
    for line in text.lines() {
        let mut f = line.trim().splitn(4, '|');
        let (Some(id), Some(status), Some(class), Some(name)) =
            (f.next(), f.next(), f.next(), f.next())
        else {
            continue;
        };
        let up = id.to_uppercase();
        let vendor = if up.contains("VEN_8086&") {
            Vendor::Intel
        } else if up.contains("VEN_10DE&") {
            Vendor::Nvidia
        } else if up.contains("VEN_1002&") {
            Vendor::Amd
        } else {
            continue;
        };
        let relevant_class = matches!(class, "Display" | "ComputeAccelerator");
        let basic = name.to_lowercase().contains("basic display");
        let no_driver = class.is_empty() || class.eq_ignore_ascii_case("Other devices");
        let needs_driver = (relevant_class && (status != "OK" || basic))
            || (no_driver && status != "OK" && pci_class_is_gpu_or_npu(&up));
        if !needs_driver {
            continue;
        }
        let label = if name.is_empty() {
            id.to_string()
        } else {
            format!("{name} ({status})")
        };
        match needs.iter_mut().find(|n| n.vendor == vendor) {
            Some(n) => n.devices.push(label),
            None => needs.push(Need {
                vendor,
                devices: vec![label],
            }),
        }
    }
    needs
}

/// Whether a PCI instance id's class code is a display controller (`CC_03`) or a processing
/// accelerator (`CC_12`, where NPUs report). Instance ids rarely carry it, so an Intel/NVIDIA/AMD
/// device with no driver and no class code counts too: better to offer the driver tool once
/// too often than to miss an NPU.
fn pci_class_is_gpu_or_npu(instance_id: &str) -> bool {
    match instance_id.find("CC_") {
        Some(i) => matches!(instance_id.get(i + 3..i + 5), Some("03" | "12")),
        None => true,
    }
}

/// `doctor`: report devices without a working driver (installs nothing).
pub fn report() {
    if !cfg!(windows) {
        return;
    }
    let needs = missing();
    if needs.is_empty() {
        println!("✓ Drivers:       Intel/NVIDIA/AMD GPUs and NPU all have working drivers");
    }
    for need in needs {
        println!(
            "! Drivers:       {} needs a driver: {} (run `rustai setup`, or see {})",
            need.vendor.name(),
            need.devices.join(", "),
            need.vendor.download_page()
        );
    }
}

fn winget_available() -> bool {
    Command::new("winget")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Report missing drivers and, for each vendor, ask whether to install its driver tool with
/// winget (`interactive`; otherwise only report). `skip`: report nothing, install nothing.
pub fn setup(interactive: bool, skip: bool) {
    if skip || !cfg!(windows) {
        return;
    }
    let needs = missing();
    if needs.is_empty() {
        println!("✓ Drivers:       Intel/NVIDIA/AMD GPUs and NPU all have working drivers");
        return;
    }
    let winget = winget_available();
    for need in needs {
        let v = need.vendor;
        println!(
            "! Drivers:       {} needs a driver: {}",
            v.name(),
            need.devices.join(", ")
        );
        let Some((id, source, tool)) = v.winget().filter(|_| winget) else {
            println!(
                "  Download it from {}. {}.",
                v.download_page(),
                v.next_step()
            );
            continue;
        };
        if !interactive {
            println!(
                "  Install it with: winget install --id {id} --source {source}   (or run `rustai setup` in a terminal)"
            );
            continue;
        }
        if !ask(&format!("  Install {tool} with winget to get it? [Y/n] ")) {
            println!("  Skipped. Get it later from {}.", v.download_page());
            continue;
        }
        let ok = Command::new("winget")
            .args(["install", "--id", id, "--exact", "--source", source])
            .args(["--accept-package-agreements", "--accept-source-agreements"])
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            println!(
                "✓ {tool} installed. {}, then run `rustai doctor`.",
                v.next_step()
            );
        } else {
            println!(
                "! winget couldn't install {tool}. Get it from {} instead.",
                v.download_page()
            );
        }
    }
}

fn ask(prompt: &str) -> bool {
    use std::io::{BufRead, Write};
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).is_err() {
        return false;
    }
    !matches!(line.trim().to_lowercase().as_str(), "n" | "no")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthy_pc_needs_nothing() {
        // This RTX 5060 laptop, with all drivers installed.
        let text = "PCI\\VEN_8086&DEV_7D67&SUBSYS_18301025&REV_00\\3&11583659&0&10|OK|Display|Intel(R) Graphics\n\
                    PCI\\VEN_10DE&DEV_2D59&SUBSYS_18301025&REV_A1\\4&1|OK|Display|NVIDIA GeForce RTX 5060 Laptop GPU\n\
                    PCI\\VEN_8086&DEV_AD1D&SUBSYS_18301025&REV_00\\3&1|OK|ComputeAccelerator|Intel(R) AI Boost\n\
                    PCI\\VEN_8086&DEV_7E7F&SUBSYS_18301025&REV_20\\3&1|OK|System|Intel(R) SMBus\n";
        assert!(parse(text).is_empty());
    }

    #[test]
    fn finds_missing_drivers() {
        let text = "PCI\\VEN_8086&DEV_7D67&SUBSYS_1\\3&1|OK|Display|Microsoft Basic Display Adapter\n\
                    PCI\\VEN_8086&DEV_AD1D&SUBSYS_1\\3&2|Error||\n\
                    PCI\\VEN_8086&DEV_7E7F&SUBSYS_1&CC_0C05\\3&3|Error|Other devices|SMBus Controller\n\
                    PCI\\VEN_10DE&DEV_2D59&SUBSYS_1\\4&1|Error|Display|NVIDIA GeForce RTX 5060 Laptop GPU\n\
                    PCI\\VEN_1002&DEV_744C&SUBSYS_1\\4&2|OK|Display|AMD Radeon RX 7900 XTX\n";
        let n = parse(text);
        assert_eq!(n.len(), 2);
        assert_eq!(n[0].vendor, Vendor::Intel);
        // The basic-display iGPU and the driverless NPU; not the SMBus controller (class 0C).
        assert_eq!(n[0].devices.len(), 2);
        assert_eq!(n[1].vendor, Vendor::Nvidia);
    }

    #[test]
    fn vendors_have_a_way_to_get_drivers() {
        assert_eq!(
            Vendor::Intel.winget().unwrap().0,
            "Intel.IntelDriverAndSupportAssistant"
        );
        assert_eq!(Vendor::Nvidia.winget().unwrap().1, "msstore");
        assert!(Vendor::Amd.winget().is_none());
    }
}
