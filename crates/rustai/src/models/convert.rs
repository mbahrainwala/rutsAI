//! HF checkpoint -> OpenVINO IR (INT4, symmetric, channel-wise: the NPU-recommended layout),
//! using optimum-cli from the managed venv.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

use crate::device::{Device, ModelKind};
use crate::paths::Paths;

/// Convert for `device`: the NPU gets symmetric channel-wise INT4 (its recommended layout); the CPU
/// and iGPU get optimum's default INT4 (asymmetric, group-wise), which is more accurate there.
pub fn convert(
    paths: &Paths,
    src: &Path,
    out: &Path,
    kind: ModelKind,
    device: Device,
    trust_remote_code: bool,
    p: super::Progress,
) -> Result<()> {
    let cli = paths.venv_optimum_cli();
    if !cli.exists() {
        bail!("the conversion venv is not installed; run `rustai setup` first");
    }
    let mut cmd = Command::new(cli);
    let task = match kind {
        ModelKind::Llm => "text-generation-with-past",
        ModelKind::Vlm => "image-text-to-text",
    };
    cmd.args(["export", "openvino", "-m"]).arg(src).args([
        "--task",
        task,
        "--weight-format",
        "int4",
    ]);
    if device == Device::Npu {
        cmd.args(["--sym", "--ratio", "1.0", "--group-size", "-1"]);
    }
    if trust_remote_code {
        cmd.arg("--trust-remote-code");
    }
    cmd.arg(out)
        // Conversion must never phone home for a different revision of the files we downloaded.
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1");
    let layout = if device == Device::Npu {
        "symmetric channel-wise, for the NPU"
    } else {
        "group-wise"
    };
    p.say(&format!(
        "Converting to OpenVINO INT4 ({layout}) — this runs on the CPU and can take a while…"
    ));
    if p.interactive {
        crate::runtime::run(&mut cmd)?;
    } else {
        run_captured(&mut cmd, p)?;
    }
    let main_model = if kind == ModelKind::Vlm {
        "openvino_language_model.xml"
    } else {
        "openvino_model.xml"
    };
    for f in [
        main_model,
        "openvino_tokenizer.xml",
        "openvino_detokenizer.xml",
    ] {
        if !out.join(f).exists() {
            bail!(
                "conversion finished but {f} is missing in {}",
                out.display()
            );
        }
    }
    Ok(())
}

/// Run the converter with stdout/stderr forwarded line by line to `p`, minus tracer noise and
/// progress-bar redraws.
fn run_captured(cmd: &mut Command, p: super::Progress) -> Result<()> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("running {cmd:?}"))?;
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let pump = |r: Box<dyn Read + Send>, tx: std::sync::mpsc::Sender<String>| {
        std::thread::spawn(move || {
            // Progress bars use '\r'; treat it as a line break and keep the last state only.
            for line in BufReader::new(r).split(b'\n').map_while(Result::ok) {
                let text = String::from_utf8_lossy(&line);
                if let Some(last) = text.split('\r').map(str::trim).rfind(|l| !l.is_empty()) {
                    let _ = tx.send(last.to_string());
                }
            }
        })
    };
    let a = pump(Box::new(child.stdout.take().expect("piped")), tx.clone());
    let b = pump(Box::new(child.stderr.take().expect("piped")), tx);
    let mut tail: Vec<String> = Vec::new();
    for line in rx {
        if is_noise(&line) {
            continue;
        }
        p.say(&format!("    {line}"));
        tail.push(line);
        if tail.len() > 20 {
            tail.remove(0);
        }
    }
    let _ = (a.join(), b.join());
    let status = child.wait()?;
    if !status.success() {
        bail!("conversion failed ({status}):\n{}", tail.join("\n"));
    }
    Ok(())
}

fn is_noise(line: &str) -> bool {
    line.contains("TracerWarning")
        || line.starts_with("if ")
        || line.starts_with("torch.tensor(")
        || line.starts_with("is_causal")
        || line.contains("warnings.warn")
}
