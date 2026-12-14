//! Optionally builds `rustai_spec.dll`, the C++ shim that gives rustAI speculative decoding
//! (the OpenVINO GenAI C API cannot pass a draft model).
//!
//! The shim is built only when both are available:
//! * MSVC (`cl.exe`, found through the `cc` crate's Visual Studio lookup), and
//! * the OpenVINO GenAI SDK: `$OPENVINO_GENAI_DIR`, else the runtime `rustai setup` installs in
//!   `%LOCALAPPDATA%\rustAI\runtime\runtime` (it ships the C++ headers and import libraries).
//!
//! Otherwise nothing happens: rustAI builds as before and runs without speculative decoding.
//! Set `RUSTAI_NO_SPEC_SHIM=1` to skip it explicitly. The DLL is copied next to the binaries
//! (`target/<profile>/`), where rustAI looks for it at runtime.

use std::path::{Path, PathBuf};
use std::process::Command;

const SRC: &str = "shim/rustai_spec.cpp";

fn main() {
    println!("cargo:rerun-if-changed={SRC}");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=OPENVINO_GENAI_DIR");
    println!("cargo:rerun-if-env-changed=RUSTAI_NO_SPEC_SHIM");

    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("windows-msvc") || std::env::var_os("RUSTAI_NO_SPEC_SHIM").is_some() {
        return;
    }
    let Some(sdk) = find_sdk() else {
        println!(
            "cargo:warning=speculative decoding shim not built: OpenVINO GenAI SDK not found \
             (run `rustai setup`, then rebuild; or set OPENVINO_GENAI_DIR)"
        );
        return;
    };
    let Some(cl) = cc::windows_registry::find_tool(&target, "cl.exe") else {
        println!("cargo:warning=speculative decoding shim not built: MSVC cl.exe not found");
        return;
    };

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let dll = out_dir.join("rustai_spec.dll");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let include = sdk.join("include");
    let lib = sdk.join("lib").join("intel64").join("Release");

    let mut cmd: Command = cl.to_command();
    cmd.current_dir(&out_dir)
        .args([
            "/nologo",
            "/LD",
            "/EHsc",
            "/MD",
            "/O2",
            "/std:c++17",
            "/utf-8",
            "/W3",
        ])
        .args(["/DNOMINMAX", "/D_CRT_SECURE_NO_WARNINGS"])
        .arg(format!("/I{}", include.display()))
        .arg(manifest.join(SRC))
        .arg(format!("/Fe:{}", dll.display()))
        .arg(format!("/Fo:{}\\", out_dir.display()))
        .arg("/link")
        .arg(format!("/LIBPATH:{}", lib.display()))
        .args(["openvino_genai.lib", "openvino.lib"]);
    match cmd.output() {
        Ok(o) if o.status.success() && dll.exists() => {}
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout);
            for line in text.lines().filter(|l| l.contains("error")).take(10) {
                println!("cargo:warning=spec shim: {line}");
            }
            println!(
                "cargo:warning=speculative decoding shim failed to compile; continuing without it"
            );
            return;
        }
        Err(e) => {
            println!("cargo:warning=speculative decoding shim not built: running cl.exe: {e}");
            return;
        }
    }

    // OUT_DIR = target/<profile>/build/<pkg>[-<hash>|/<hash>]/out → copy to target/<profile>/
    let profile_dir = out_dir
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent);
    if let Some(profile_dir) = profile_dir {
        let dest = profile_dir.join("rustai_spec.dll");
        if let Err(e) = std::fs::copy(&dll, &dest) {
            // A running rustai.exe keeps the old DLL locked.
            println!(
                "cargo:warning=could not copy rustai_spec.dll to {}: {e}",
                dest.display()
            );
        }
    }
}

fn find_sdk() -> Option<PathBuf> {
    let ok = |p: &Path| {
        p.join("include/openvino/genai/llm_pipeline.hpp").exists()
            && p.join("lib/intel64/Release/openvino_genai.lib").exists()
    };
    if let Some(d) = std::env::var_os("OPENVINO_GENAI_DIR") {
        let d = PathBuf::from(d);
        // Accept the archive root or its `runtime` folder.
        for c in [d.join("runtime"), d] {
            if ok(&c) {
                return Some(c);
            }
        }
    }
    let local = std::env::var_os("LOCALAPPDATA")?;
    let d = PathBuf::from(local)
        .join("rustAI")
        .join("runtime")
        .join("runtime");
    ok(&d).then_some(d)
}
