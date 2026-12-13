//! Models to suggest in `--help`: the sizes from a short list of well-tested families that fit
//! a machine's GPU or RAM. Shared by `rustai` (this PC) and `rai` (the server's hardware).

/// Bytes per parameter at the quantizations rustAI pulls: GGUF Q4_K_M (~4.9 bits/weight) and
/// OpenVINO INT4 (group-wise, with some layers kept at 8 bits).
pub const GGUF_Q4_BYTES_PER_PARAM: f64 = 0.62;
pub const OV_INT4_BYTES_PER_PARAM: f64 = 0.58;

/// GPU memory a GGUF model of `weights` bytes needs: weights, ~10% for the KV cache and compute
/// buffers, and 1 GB of headroom.
pub fn gguf_gpu_bytes(weights: u64) -> u64 {
    weights + weights / 10 + 1_000_000_000
}

/// Whether an OpenVINO model of `bytes` fits in `ram` (at most 60% of it; 0 = unknown, assume yes).
pub fn fits_ram(bytes: u64, ram: u64) -> bool {
    ram == 0 || bytes <= ram * 6 / 10
}

/// Names `pull` resolves on Hugging Face, with their size in billions of parameters and whether
/// they are mixture-of-experts (few active parameters, so fast even on the CPU).
const CATALOG: &[(&str, f64, bool)] = &[
    ("Qwen3-32B", 32.8, false),
    ("Qwen3-30B-A3B", 30.5, true),
    ("Qwen3.8-27B", 27.8, false),
    ("Qwen3-14B", 14.8, false),
    ("Qwen3.5-9B", 9.7, false),
    ("Qwen3-8B", 8.2, false),
    ("Qwen3-4B", 4.0, false),
    ("Qwen3-1.7B", 1.7, false),
    ("Qwen3-0.6B", 0.6, false),
];

/// The hardware models would run on.
#[derive(Clone, Debug, Default)]
pub struct Machine {
    pub ram_bytes: u64,
    /// The NVIDIA/AMD GPU llama.cpp would use: name and memory in bytes.
    pub gpu: Option<(String, u64)>,
}

impl Machine {
    /// The PC this runs on: its RAM and its biggest NVIDIA/AMD GPU (which llama.cpp would use).
    pub fn this_pc() -> Self {
        let gpu = crate::hw::best_discrete(crate::hw::detect())
            .filter(|g| g.vram_bytes > 0)
            .map(|g| (g.name.clone(), g.vram_bytes));
        Machine {
            ram_bytes: crate::hw::total_ram(),
            gpu,
        }
    }

    pub fn describe(&self) -> String {
        let mut s = format!("{:.0} GB RAM", self.ram_bytes as f64 / 1e9);
        if let Some((name, vram)) = &self.gpu {
            s += &format!(", {name} {:.0} GB", *vram as f64 / 1e9);
        }
        s
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub name: &'static str,
    pub on_gpu: bool,
    pub est_bytes: u64,
    pub moe: bool,
}

/// The catalog models that fit `m`, best first: up to three on the GPU (biggest first), then the
/// biggest that only fit in RAM, then smaller GPU sizes; five in all.
pub fn picks(m: &Machine) -> Vec<Pick> {
    let mut gpu = Vec::new();
    let mut cpu = Vec::new();
    for &(name, b, moe) in CATALOG {
        let gguf = (b * 1e9 * GGUF_Q4_BYTES_PER_PARAM) as u64;
        let ov = (b * 1e9 * OV_INT4_BYTES_PER_PARAM) as u64;
        if m.gpu
            .as_ref()
            .is_some_and(|(_, vram)| gguf_gpu_bytes(gguf) <= *vram)
        {
            gpu.push(Pick {
                name,
                on_gpu: true,
                est_bytes: gguf,
                moe,
            });
        } else if fits_ram(ov, m.ram_bytes) {
            cpu.push(Pick {
                name,
                on_gpu: false,
                est_bytes: ov,
                moe,
            });
        }
    }
    // MoE models run well on the CPU, so list them ahead of dense models there.
    cpu.sort_by_key(|p| !p.moe);
    let more_gpu = gpu.split_off(gpu.len().min(3));
    gpu.extend(cpu);
    gpu.extend(more_gpu);
    gpu.truncate(5);
    gpu
}

/// The help section: `<bin> pull <name>` lines for the models that fit `m`, which is `place`
/// (e.g. "this PC" or "server 'home'").
pub fn help_text(bin: &str, place: &str, m: &Machine) -> String {
    let picks = picks(m);
    if picks.is_empty() {
        return format!(
            "Recommended models: none of the usual sizes fit {place} ({}); try `{bin} pull Qwen3-0.6B`.",
            m.describe()
        );
    }
    let mut s = format!("Recommended models for {place} ({}):\n", m.describe());
    for (i, p) in picks.iter().enumerate() {
        s += &format!(
            "  {bin} pull {:<16} ~{:>4.1} GB  {}{}\n",
            p.name,
            p.est_bytes as f64 / 1e9,
            if p.on_gpu {
                "GPU (llama.cpp)"
            } else {
                "CPU (OpenVINO)"
            },
            match (i, p.moe) {
                (0, _) => "  ← best fit",
                (_, true) => "  (MoE: fast on CPU)",
                _ => "",
            }
        );
    }
    s += &format!("  A family name such as `{bin} pull Qwen3` lists every size that fits.");
    s
}

/// Whether the command line asks for the top-level or `pull` help (where the recommendations
/// go): no arguments, `help`, or `-h`/`--help` with no subcommand or `pull`. `value_opts` are
/// global options that take a value, so it isn't mistaken for the subcommand.
pub fn wants_help(args: &[String], value_opts: &[&str]) -> bool {
    let rest = args.get(1..).unwrap_or_default();
    if rest.is_empty() {
        return true;
    }
    let mut sub = None;
    let mut skip = false;
    for a in rest {
        if std::mem::take(&mut skip) {
            continue;
        }
        if value_opts.contains(&a.as_str()) {
            skip = true;
        } else if !a.starts_with('-') {
            sub = Some(a.as_str());
            break;
        }
    }
    match sub {
        Some("help") => true,
        None | Some("pull") => rest.iter().any(|a| a == "-h" || a == "--help"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(m: &Machine) -> Vec<&'static str> {
        picks(m).into_iter().map(|p| p.name).collect()
    }

    #[test]
    fn gpu_machine_prefers_biggest_on_gpu() {
        let m = Machine {
            ram_bytes: 32_000_000_000,
            gpu: Some(("RTX".into(), 24_000_000_000)),
        };
        let p = picks(&m);
        assert_eq!(p[0].name, "Qwen3-32B");
        let m = Machine {
            gpu: Some(("RTX".into(), 16_000_000_000)),
            ..m
        };
        assert_eq!(picks(&m)[0].name, "Qwen3-14B");
        assert!(p[..3].iter().all(|p| p.on_gpu));
        assert_eq!(p.len(), 5);
    }

    #[test]
    fn cpu_machine_lists_moe_first() {
        let m = Machine {
            ram_bytes: 64_000_000_000,
            gpu: None,
        };
        assert_eq!(names(&m)[..2], ["Qwen3-30B-A3B", "Qwen3-32B"]);
    }

    #[test]
    fn help_detection() {
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        let v = ["-s", "--server", "--api-key"];
        assert!(wants_help(&a("rai"), &v));
        assert!(wants_help(&a("rai --help"), &v));
        assert!(wants_help(&a("rai -s home -h"), &v));
        assert!(wants_help(&a("rai pull --help"), &v));
        assert!(wants_help(&a("rai help"), &v));
        assert!(!wants_help(&a("rai chat --help"), &v));
        assert!(!wants_help(&a("rai pull Qwen3"), &v));
    }

    #[test]
    fn ram_only_machines() {
        for gb in [16, 24] {
            let m = Machine {
                ram_bytes: gb * 1_000_000_000,
                gpu: None,
            };
            assert_eq!(
                names(&m),
                [
                    "Qwen3-14B",
                    "Qwen3.5-9B",
                    "Qwen3-8B",
                    "Qwen3-4B",
                    "Qwen3-1.7B"
                ]
            );
        }
        let m = Machine {
            ram_bytes: 16_000_000_000,
            gpu: Some(("RTX 4060".into(), 8_000_000_000)),
        };
        assert_eq!(
            names(&m),
            [
                "Qwen3.5-9B",
                "Qwen3-8B",
                "Qwen3-4B",
                "Qwen3-14B",
                "Qwen3-1.7B"
            ]
        );
    }

    #[test]
    fn small_machine_gets_small_models() {
        let m = Machine {
            ram_bytes: 6_000_000_000,
            gpu: None,
        };
        assert_eq!(names(&m), ["Qwen3-4B", "Qwen3-1.7B", "Qwen3-0.6B"]);
    }
}
