//! Models to suggest in `--help`: the sizes from a short list of well-tested families that fit
//! a machine's GPU or RAM. Shared by `rustai` (this PC) and `rai` (the server's hardware).

/// Bytes per parameter at the quantizations rustAI pulls: GGUF Q4_K_M (~4.9 bits/weight) and
/// OpenVINO INT4 (group-wise, with some layers kept at 8 bits).
pub const GGUF_Q4_BYTES_PER_PARAM: f64 = 0.62;
pub const OV_INT4_BYTES_PER_PARAM: f64 = 0.58;
/// OpenVINO INT4 for mixture-of-experts models, whose expert weights (nearly all of the model)
/// are all INT4: `OpenVINO/Qwen3.6-35B-A3B-int4-ov` is 19.4 GB for 35.95B parameters.
pub const OV_INT4_MOE_BYTES_PER_PARAM: f64 = 0.54;

/// OpenVINO INT4 bytes per parameter for a model.
pub fn ov_int4_bytes_per_param(moe: bool) -> f64 {
    if moe {
        OV_INT4_MOE_BYTES_PER_PARAM
    } else {
        OV_INT4_BYTES_PER_PARAM
    }
}

/// Whether a model or repo name marks a mixture-of-experts model by its active size, as in
/// `Qwen3.6-35B-A3B` or `Qwen3-30B-A3B-Instruct-2507`.
pub fn is_moe_name(name: &str) -> bool {
    let name = name.rsplit('/').next().unwrap_or(name);
    name.split('-').any(|part| {
        let p = part.as_bytes();
        p.len() >= 3
            && p[0].eq_ignore_ascii_case(&b'A')
            && p[1].is_ascii_digit()
            && p[p.len() - 1].eq_ignore_ascii_case(&b'B')
            && part[1..part.len() - 1].parse::<f64>().is_ok()
    })
}

/// Model families that only run as GGUF on llama.cpp: OpenVINO can't convert them.
const GGUF_ONLY_FAMILIES: &[&str] = &["Qwen4"];

/// Whether `name` (a family, model or repo name such as `Qwen4`, `Qwen4-35B-A3B` or
/// `unsloth/Qwen4-35B-A3B-GGUF`) belongs to a family that only runs as GGUF.
pub fn is_gguf_only(name: &str) -> bool {
    let name = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    GGUF_ONLY_FAMILIES.iter().any(|f| {
        let f = f.to_lowercase();
        name == f || name.starts_with(&format!("{f}-")) || name.starts_with(&format!("{f}."))
    })
}

/// Bytes per parameter of the ~3-bit GGUF quants (UD-IQ3_XXS and similar) a mixture-of-experts
/// model gets when it runs split between GPU and RAM: Qwen4-35B-A3B is 28.7 GB for 56.8B.
pub const GGUF_OFFLOAD_BYTES_PER_PARAM: f64 = 0.51;

/// Most GGUF weight bytes a mixture-of-experts model may have to run split between a GPU of
/// `vram` bytes and `ram` bytes of RAM: what fits on the GPU (less 1 GB for buffers), plus 65% of
/// RAM, the share [`fits_ram`] allows an MoE model. On 34 GB + 8.5 GB that is ~29.5 GB.
pub fn offload_budget(ram: u64, vram: u64) -> u64 {
    ram / 100 * 65 + vram.saturating_sub(1_000_000_000)
}

/// GPU memory a GGUF model of `weights` bytes needs: weights, ~10% for the KV cache and compute
/// buffers, and 1 GB of headroom.
pub fn gguf_gpu_bytes(weights: u64) -> u64 {
    weights + weights / 10 + 1_000_000_000
}

/// Whether an OpenVINO model of `bytes` fits in `ram`: at most 60% of it, or 65% for a
/// mixture-of-experts model, whose small active size leaves less to hold per token (so
/// Qwen3.6-35B-A3B, 19.4 GB, fits on 32 GB). 0 = unknown, assume yes.
pub fn fits_ram(bytes: u64, ram: u64, moe: bool) -> bool {
    let pct = if moe { 65 } else { 60 };
    ram == 0 || bytes <= ram / 100 * pct
}

/// Names `pull` resolves on Hugging Face: their size in billions of parameters (all weights,
/// embeddings included), whether they are mixture-of-experts (few active parameters, so fast
/// even mostly on the CPU), and whether they only run as GGUF on llama.cpp (no OpenVINO
/// conversion). The newest Qwen generation at each size: Qwen4 (MoE) and Qwen3.8 at the top,
/// Qwen3.5 below that.
const CATALOG: &[(&str, f64, bool, bool)] = &[
    ("Qwen4-35B-A3B", 56.8, true, true),
    ("Qwen3.8-27B", 27.8, false, false),
    ("Qwen3.5-9B", 9.7, false, false),
    ("Qwen3.5-4B", 4.7, false, false),
    ("Qwen3.5-2B", 2.3, false, false),
    ("Qwen3.5-0.8B", 0.9, false, false),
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
    /// Runs on the GPU only in part, the rest of the weights in RAM (an MoE model too big for
    /// the GPU, at a ~3-bit quant).
    pub split: bool,
    pub est_bytes: u64,
    pub moe: bool,
}

/// The catalog models that fit `m`, best first: up to three on the GPU (biggest first), then
/// MoE models split between GPU and RAM, then the biggest that only fit in RAM, then smaller
/// GPU sizes; six in all.
pub fn picks(m: &Machine) -> Vec<Pick> {
    let mut gpu = Vec::new();
    let mut split = Vec::new();
    let mut cpu = Vec::new();
    for &(name, b, moe, gguf_only) in CATALOG {
        let gguf = (b * 1e9 * GGUF_Q4_BYTES_PER_PARAM) as u64;
        let low = (b * 1e9 * GGUF_OFFLOAD_BYTES_PER_PARAM) as u64;
        let ov = (b * 1e9 * ov_int4_bytes_per_param(moe)) as u64;
        let pick = |on_gpu, split, est_bytes| Pick {
            name,
            on_gpu,
            split,
            est_bytes,
            moe,
        };
        match &m.gpu {
            Some((_, vram)) if gguf_gpu_bytes(gguf) <= *vram => gpu.push(pick(true, false, gguf)),
            Some((_, vram)) if moe && gguf_only && low <= offload_budget(m.ram_bytes, *vram) => {
                split.push(pick(true, true, low))
            }
            _ if !gguf_only && fits_ram(ov, m.ram_bytes, moe) => cpu.push(pick(false, false, ov)),
            _ => {}
        }
    }
    // MoE models run well on the CPU, so list them ahead of dense models there.
    cpu.sort_by_key(|p| !p.moe);
    let more_gpu = gpu.split_off(gpu.len().min(3));
    gpu.extend(split);
    gpu.extend(cpu);
    gpu.extend(more_gpu);
    gpu.truncate(6);
    gpu
}

/// The help section: `<bin> pull <name>` lines for the models that fit `m`, which is `place`
/// (e.g. "this PC" or "server 'home'").
pub fn help_text(bin: &str, place: &str, m: &Machine) -> String {
    let picks = picks(m);
    if picks.is_empty() {
        return format!(
            "Recommended models: none of the usual sizes fit {place} ({}); try `{bin} pull Qwen3.5-0.8B`.",
            m.describe()
        );
    }
    let mut s = format!("Recommended models for {place} ({}):\n", m.describe());
    for (i, p) in picks.iter().enumerate() {
        s += &format!(
            "  {bin} pull {:<16} ~{:>4.1} GB  {}{}\n",
            p.name,
            p.est_bytes as f64 / 1e9,
            match (p.on_gpu, p.split) {
                (true, true) => "GPU+RAM (llama.cpp)",
                (true, false) => "GPU (llama.cpp)",
                _ => "CPU (OpenVINO)",
            },
            match (i, p.moe, p.split) {
                (0, _, _) => "  ← best fit",
                (_, true, true) => "  (MoE: fast split across GPU and RAM)",
                (_, true, false) => "  (MoE: fast on CPU)",
                _ => "",
            }
        );
    }
    s += &format!("  A family name such as `{bin} pull Qwen3.5` lists every size that fits.");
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

    fn machine(ram_gb: u64, gpu_gb: Option<u64>) -> Machine {
        Machine {
            ram_bytes: ram_gb * 1_000_000_000,
            gpu: gpu_gb.map(|g| ("GPU".into(), g * 1_000_000_000)),
        }
    }

    #[test]
    fn gpu_machine_prefers_biggest_on_gpu() {
        let p = picks(&machine(32, Some(24)));
        assert_eq!(p[0].name, "Qwen3.8-27B");
        assert!(p[..3].iter().all(|p| p.on_gpu && !p.split));
        // Then Qwen4, split across the GPU and RAM.
        assert_eq!((p[3].name, p[3].split), ("Qwen4-35B-A3B", true));
        assert_eq!(p.len(), 6);
        assert_eq!(names(&machine(128, Some(48)))[0], "Qwen4-35B-A3B");
        assert_eq!(names(&machine(32, Some(16)))[0], "Qwen3.5-9B");
    }

    #[test]
    fn qwen4_splits_across_gpu_and_ram() {
        // This laptop: 34 GB RAM, RTX 5060 8.5 GB.
        let m = Machine {
            ram_bytes: 33_800_000_000,
            gpu: Some(("RTX 5060".into(), 8_550_000_000)),
        };
        let p = picks(&m);
        let q4 = p.iter().find(|p| p.name == "Qwen4-35B-A3B").unwrap();
        assert!(q4.on_gpu && q4.split);
        assert_eq!(p[0].name, "Qwen3.5-9B");
        // Qwen4 has no OpenVINO route: never offered without a llama.cpp GPU.
        assert!(!names(&machine(128, None)).contains(&"Qwen4-35B-A3B"));
        assert!(!names(&machine(16, Some(8))).contains(&"Qwen4-35B-A3B"));
    }

    #[test]
    fn older_laptop_4gb_gpu_24gb_ram() {
        let m = Machine {
            ram_bytes: 24_000_000_000,
            gpu: Some(("GTX 1650".into(), 4_294_967_296)),
        };
        println!("{}", help_text("rustai", "this PC", &m));
        // Qwen4 needs ~29 GB at ~3 bits; GPU + 65% of RAM is ~18.9 GB here.
        assert!(!names(&m).contains(&"Qwen4-35B-A3B"));
        assert_eq!(
            names(&m),
            ["Qwen3.5-4B", "Qwen3.5-2B", "Qwen3.5-0.8B", "Qwen3.5-9B"]
        );
    }

    #[test]
    fn laptop_6gb_gpu_16gb_ram() {
        let m = Machine {
            ram_bytes: 16_000_000_000,
            gpu: Some(("RTX 3060 Laptop".into(), 6_442_450_944)),
        };
        println!("{}", help_text("rustai", "this PC", &m));
        // Qwen3.5-9B needs ~7.6 GB on the GPU; Qwen4 ~29 GB of GPU + RAM (budget ~15.8 GB).
        assert_eq!(
            names(&m),
            ["Qwen3.5-4B", "Qwen3.5-2B", "Qwen3.5-0.8B", "Qwen3.5-9B"]
        );
        assert!(!picks(&m)[3].on_gpu);
    }

    #[test]
    fn cpu_machine_lists_biggest_first() {
        assert_eq!(names(&machine(64, None))[0], "Qwen3.8-27B");
    }

    #[test]
    fn gguf_only_families() {
        assert!(is_gguf_only("Qwen4"));
        assert!(is_gguf_only("qwen4-35b-a3b"));
        assert!(is_gguf_only("Qwen/Qwen4-35B-A3B"));
        assert!(is_gguf_only("unsloth/Qwen4-35B-A3B-GGUF"));
        assert!(!is_gguf_only("Qwen3.8-27B"));
        assert!(!is_gguf_only("Qwen40"));
    }

    #[test]
    fn moe_names() {
        assert!(is_moe_name("Qwen3.6-35B-A3B"));
        assert!(is_moe_name("Qwen/Qwen3-30B-A3B-Instruct-2507"));
        assert!(is_moe_name("OpenVINO/Qwen3-30B-A3B-int4-ov"));
        assert!(is_moe_name("gpt-oss-120b-a5.1b"));
        assert!(!is_moe_name("Qwen3.8-27B"));
        assert!(!is_moe_name("Qwen3.5-9B-AWQ"));
        assert!(!is_moe_name("Qwen2.5-7B-Instruct"));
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
        let small = ["Qwen3.5-9B", "Qwen3.5-4B", "Qwen3.5-2B", "Qwen3.5-0.8B"];
        assert_eq!(names(&machine(16, None)), small);
        assert_eq!(names(&machine(24, None)), small);
        assert_eq!(names(&machine(32, None))[0], "Qwen3.8-27B");
        assert_eq!(names(&machine(16, Some(8))), small);
        assert_eq!(
            names(&machine(6, None)),
            ["Qwen3.5-4B", "Qwen3.5-2B", "Qwen3.5-0.8B"]
        );
    }
}
