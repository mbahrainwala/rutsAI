//! Runtime-loaded bindings to the OpenVINO GenAI C API.
//!
//! Signatures are transcribed from the headers shipped in
//! `openvino_genai_windows_2026.5.0.0_x86_64/runtime/include/openvino/{c,genai/c}`.
//! The DLLs are loaded with `libloading`, so building needs no SDK, bindgen or libclang.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;

pub type ov_status_e = i32;
pub const OV_OK: ov_status_e = 0;

pub type ov_genai_streaming_status_e = i32;
pub const OV_GENAI_STREAMING_STATUS_RUNNING: ov_genai_streaming_status_e = 0;
pub const OV_GENAI_STREAMING_STATUS_STOP: ov_genai_streaming_status_e = 1;
pub const OV_GENAI_STREAMING_STATUS_CANCEL: ov_genai_streaming_status_e = 2;

/// Status codes of `json_container` and `chat_history` functions (0 = OK).
pub type ov_genai_aux_status_e = i32;

#[repr(C)]
pub struct ov_core_t {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_llm_pipeline {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_generation_config {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_decoded_results {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_perf_metrics {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_chat_history {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_json_container {
    _p: [u8; 0],
}

#[repr(C)]
pub struct ov_genai_vlm_pipeline {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_genai_vlm_decoded_results {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ov_tensor_t {
    _p: [u8; 0],
}

/// `ov_element_type_e::U8`.
pub const OV_ELEMENT_U8: u32 = 16;

/// Passed by value to `ov_tensor_create_from_host_ptr`.
#[repr(C)]
pub struct ov_shape_t {
    pub rank: i64,
    pub dims: *mut i64,
}

#[repr(C)]
pub struct ov_available_devices_t {
    pub devices: *mut *mut c_char,
    pub size: usize,
}

pub type StreamerFn =
    unsafe extern "C" fn(str: *const c_char, args: *mut c_void) -> ov_genai_streaming_status_e;

#[repr(C)]
pub struct streamer_callback {
    pub callback_func: Option<StreamerFn>,
    pub args: *mut c_void,
}

/// Maximum number of key/value property pairs `llm_pipeline_create` is called with.
/// The C function is variadic; we always pass this many pairs and tell it how many are real.
pub const MAX_PROPERTY_PAIRS: usize = 8;

macro_rules! api {
    ($( $lib:ident :: $name:ident : $ty:ty ;)*) => {
        /// Function table resolved from `openvino_c.dll` and `openvino_genai_c.dll`.
        pub struct Api {
            $( pub $name: $ty, )*
            pub runtime_dir: PathBuf,
            _libs: Vec<Library>,
        }

        impl Api {
            fn resolve(runtime_dir: PathBuf, core: Library, genai: Library) -> Result<Self, String> {
                unsafe {
                    $(
                        let $name: $ty = *api!(@lib $lib, core, genai)
                            .get::<$ty>(concat!(stringify!($name), "\0").as_bytes())
                            .map_err(|e| format!("missing symbol {}: {e}", stringify!($name)))?;
                    )*
                    Ok(Api { $( $name, )* runtime_dir, _libs: vec![genai, core] })
                }
            }
        }
    };
    (@lib core, $c:ident, $g:ident) => { &$c };
    (@lib genai, $c:ident, $g:ident) => { &$g };
}

api! {
    // ---- core (openvino_c.dll)
    core::ov_get_error_info: unsafe extern "C" fn(ov_status_e) -> *const c_char;
    core::ov_get_last_err_msg: unsafe extern "C" fn() -> *const c_char;
    core::ov_free: unsafe extern "C" fn(*const c_char);
    core::ov_core_create: unsafe extern "C" fn(*mut *mut ov_core_t) -> ov_status_e;
    core::ov_core_free: unsafe extern "C" fn(*mut ov_core_t);
    core::ov_core_get_available_devices: unsafe extern "C" fn(*const ov_core_t, *mut ov_available_devices_t) -> ov_status_e;
    core::ov_available_devices_free: unsafe extern "C" fn(*mut ov_available_devices_t);
    core::ov_core_get_property: unsafe extern "C" fn(*const ov_core_t, *const c_char, *const c_char, *mut *mut c_char) -> ov_status_e;

    // ---- generation config
    genai::ov_genai_generation_config_create: unsafe extern "C" fn(*mut *mut ov_genai_generation_config) -> ov_status_e;
    genai::ov_genai_generation_config_free: unsafe extern "C" fn(*mut ov_genai_generation_config);
    genai::ov_genai_generation_config_set_max_new_tokens: unsafe extern "C" fn(*mut ov_genai_generation_config, usize) -> ov_status_e;
    genai::ov_genai_generation_config_set_temperature: unsafe extern "C" fn(*mut ov_genai_generation_config, f32) -> ov_status_e;
    genai::ov_genai_generation_config_set_top_p: unsafe extern "C" fn(*mut ov_genai_generation_config, f32) -> ov_status_e;
    genai::ov_genai_generation_config_set_top_k: unsafe extern "C" fn(*mut ov_genai_generation_config, usize) -> ov_status_e;
    genai::ov_genai_generation_config_set_do_sample: unsafe extern "C" fn(*mut ov_genai_generation_config, bool) -> ov_status_e;
    genai::ov_genai_generation_config_set_repetition_penalty: unsafe extern "C" fn(*mut ov_genai_generation_config, f32) -> ov_status_e;
    genai::ov_genai_generation_config_set_rng_seed: unsafe extern "C" fn(*mut ov_genai_generation_config, usize) -> ov_status_e;
    genai::ov_genai_generation_config_set_stop_strings: unsafe extern "C" fn(*mut ov_genai_generation_config, *const *const c_char, usize) -> ov_status_e;
    genai::ov_genai_generation_config_set_stop_token_ids: unsafe extern "C" fn(*mut ov_genai_generation_config, *const i64, usize) -> ov_status_e;
    genai::ov_genai_llm_pipeline_get_generation_config: unsafe extern "C" fn(*const ov_genai_llm_pipeline, *mut *mut ov_genai_generation_config) -> ov_status_e;

    // ---- pipeline
    genai::ov_genai_llm_pipeline_create: unsafe extern "C" fn(*const c_char, *const c_char, usize, *mut *mut ov_genai_llm_pipeline, ...) -> ov_status_e;
    genai::ov_genai_llm_pipeline_free: unsafe extern "C" fn(*mut ov_genai_llm_pipeline);
    genai::ov_genai_llm_pipeline_generate: unsafe extern "C" fn(*mut ov_genai_llm_pipeline, *const c_char, *const ov_genai_generation_config, *const streamer_callback, *mut *mut ov_genai_decoded_results) -> ov_status_e;
    genai::ov_genai_llm_pipeline_generate_with_history: unsafe extern "C" fn(*mut ov_genai_llm_pipeline, *const ov_genai_chat_history, *const ov_genai_generation_config, *const streamer_callback, *mut *mut ov_genai_decoded_results) -> ov_status_e;

    // ---- results / metrics
    genai::ov_genai_decoded_results_free: unsafe extern "C" fn(*mut ov_genai_decoded_results);
    genai::ov_genai_decoded_results_get_string: unsafe extern "C" fn(*const ov_genai_decoded_results, *mut c_char, *mut usize) -> ov_status_e;
    genai::ov_genai_decoded_results_get_perf_metrics: unsafe extern "C" fn(*const ov_genai_decoded_results, *mut *mut ov_genai_perf_metrics) -> ov_status_e;
    genai::ov_genai_decoded_results_perf_metrics_free: unsafe extern "C" fn(*mut ov_genai_perf_metrics);
    genai::ov_genai_perf_metrics_get_num_generation_tokens: unsafe extern "C" fn(*const ov_genai_perf_metrics, *mut usize) -> ov_status_e;
    genai::ov_genai_perf_metrics_get_num_input_tokens: unsafe extern "C" fn(*const ov_genai_perf_metrics, *mut usize) -> ov_status_e;
    genai::ov_genai_perf_metrics_get_ttft: unsafe extern "C" fn(*const ov_genai_perf_metrics, *mut f32, *mut f32) -> ov_status_e;
    genai::ov_genai_perf_metrics_get_throughput: unsafe extern "C" fn(*const ov_genai_perf_metrics, *mut f32, *mut f32) -> ov_status_e;

    // ---- VLM pipeline (vision-language models; text-only prompts work too)
    genai::ov_genai_vlm_pipeline_create: unsafe extern "C" fn(*const c_char, *const c_char, usize, *mut *mut ov_genai_vlm_pipeline, ...) -> ov_status_e;
    genai::ov_genai_vlm_pipeline_free: unsafe extern "C" fn(*mut ov_genai_vlm_pipeline);
    genai::ov_genai_vlm_pipeline_generate_with_history: unsafe extern "C" fn(*mut ov_genai_vlm_pipeline, *const ov_genai_chat_history, *const *const ov_tensor_t, usize, *const ov_genai_generation_config, *const streamer_callback, *mut *mut ov_genai_vlm_decoded_results) -> ov_status_e;
    genai::ov_genai_vlm_pipeline_get_generation_config: unsafe extern "C" fn(*const ov_genai_vlm_pipeline, *mut *mut ov_genai_generation_config) -> ov_status_e;
    genai::ov_genai_vlm_decoded_results_free: unsafe extern "C" fn(*mut ov_genai_vlm_decoded_results);
    genai::ov_genai_vlm_decoded_results_get_perf_metrics: unsafe extern "C" fn(*const ov_genai_vlm_decoded_results, *mut *mut ov_genai_perf_metrics) -> ov_status_e;
    genai::ov_genai_vlm_decoded_results_perf_metrics_free: unsafe extern "C" fn(*mut ov_genai_perf_metrics);

    // ---- tensors (image input)
    core::ov_tensor_create_from_host_ptr: unsafe extern "C" fn(u32, ov_shape_t, *mut c_void, *mut *mut ov_tensor_t) -> ov_status_e;
    core::ov_tensor_free: unsafe extern "C" fn(*mut ov_tensor_t);

    // ---- chat history / json
    genai::ov_genai_json_container_create_from_json_string: unsafe extern "C" fn(*mut *mut ov_genai_json_container, *const c_char) -> ov_genai_aux_status_e;
    genai::ov_genai_json_container_free: unsafe extern "C" fn(*mut ov_genai_json_container);
    genai::ov_genai_chat_history_create_from_json_container: unsafe extern "C" fn(*mut *mut ov_genai_chat_history, *const ov_genai_json_container) -> ov_genai_aux_status_e;
    genai::ov_genai_chat_history_free: unsafe extern "C" fn(*mut ov_genai_chat_history);
    // Tool (function) definitions, rendered by the model's chat template as `tools`.
    genai::ov_genai_chat_history_set_tools: unsafe extern "C" fn(*mut ov_genai_chat_history, *const ov_genai_json_container) -> ov_genai_aux_status_e;
    // Extra variables for the chat template, such as `enable_thinking`.
    genai::ov_genai_chat_history_set_extra_context: unsafe extern "C" fn(*mut ov_genai_chat_history, *const ov_genai_json_container) -> ov_genai_aux_status_e;
}

/// Directories inside an extracted OpenVINO GenAI archive that hold DLLs.
pub fn dll_dirs(runtime_dir: &Path) -> [PathBuf; 2] {
    [
        runtime_dir.join("bin").join("intel64").join("Release"),
        runtime_dir.join("3rdparty").join("tbb").join("bin"),
    ]
}

impl Api {
    /// Load the runtime from `runtime_dir` (the `runtime` folder of the GenAI archive).
    ///
    /// The DLL directories are prepended to this process's `PATH` so that the
    /// transitive dependencies (openvino.dll, tbb12.dll, plugins) resolve.
    pub fn load(runtime_dir: &Path) -> Result<Self, String> {
        let dirs = dll_dirs(runtime_dir);
        let bin = &dirs[0];
        if !bin.join("openvino_genai_c.dll").exists() {
            return Err(format!(
                "OpenVINO GenAI runtime not found in {} (run `rustai setup`)",
                runtime_dir.display()
            ));
        }
        let old = std::env::var_os("PATH").unwrap_or_default();
        let mut paths: Vec<PathBuf> = dirs.to_vec();
        paths.extend(std::env::split_paths(&old));
        let joined = std::env::join_paths(paths).map_err(|e| e.to_string())?;
        // SAFETY: called before any worker threads touch the environment.
        unsafe { std::env::set_var("PATH", joined) };

        let core = unsafe { Library::new(bin.join("openvino_c.dll")) }
            .map_err(|e| format!("loading openvino_c.dll: {e}"))?;
        let genai = unsafe { Library::new(bin.join("openvino_genai_c.dll")) }
            .map_err(|e| format!("loading openvino_genai_c.dll: {e}"))?;
        Self::resolve(runtime_dir.to_path_buf(), core, genai)
    }

    /// Human-readable message for a failed status, including OpenVINO's last error text.
    pub fn error_message(&self, status: ov_status_e) -> String {
        unsafe {
            let info = cstr((self.ov_get_error_info)(status));
            let last = cstr((self.ov_get_last_err_msg)());
            if last.trim().is_empty() {
                format!("{info} ({status})")
            } else {
                format!("{info} ({status}): {}", last.trim())
            }
        }
    }
}

/// Copy a NUL-terminated C string (may be null) into an owned `String`.
///
/// # Safety
/// `p` must be null or point to a valid NUL-terminated string.
pub unsafe fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }
}

// ---------------------------------------------------------------------------------------------
// Speculative decoding shim (rustai_spec.dll, built by build.rs when MSVC and the SDK exist).

/// ABI version the shim must report (see `RAI_SPEC_ABI` in shim/rustai_spec.cpp).
pub const SPEC_ABI: i32 = 2;

/// `rai_spec_create` flag: use the VLM pipeline (vision-language / decomposed models, MTP heads).
pub const RAI_SPEC_VLM: i32 = 1;
/// `rai_spec_create` flag: disable prefix caching (needed to sample with MTP on hybrid models).
pub const RAI_SPEC_NO_PREFIX_CACHE: i32 = 2;

#[repr(C)]
pub struct rai_image {
    pub rgb: *const u8,
    pub width: usize,
    pub height: usize,
}

/// Streaming callback: return 0 to continue, non-zero to stop.
pub type rai_stream_cb = unsafe extern "C" fn(text: *const c_char, args: *mut c_void) -> i32;

#[repr(C)]
pub struct rai_spec_config {
    pub max_new_tokens: usize,
    pub do_sample: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub has_seed: i32,
    pub seed: usize,
    pub num_assistant_tokens: usize,
    pub stop: *const *const c_char,
    pub n_stop: usize,
    /// Pass `enable_thinking=false` to the chat template.
    pub no_think: i32,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct rai_spec_stats {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub ttft_ms: f32,
    pub tokens_per_sec: f32,
    pub accepted_tokens: usize,
    pub draft_tokens: usize,
    pub stopped: i32,
}

/// Functions of the speculative decoding shim.
pub struct SpecApi {
    pub path: PathBuf,
    _lib: Library,
    pub rai_spec_create: unsafe extern "C" fn(
        main_dir: *const c_char,
        main_device: *const c_char,
        draft_dir: *const c_char,
        draft_device: *const c_char,
        main_props: *const *const c_char,
        n_main: usize,
        draft_props: *const *const c_char,
        n_draft: usize,
        flags: i32,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void,
    pub rai_spec_free: unsafe extern "C" fn(*mut c_void),
    pub rai_spec_generate: unsafe extern "C" fn(
        pipe: *mut c_void,
        messages_json: *const c_char,
        tools_json: *const c_char,
        images: *const rai_image,
        n_images: usize,
        config: *const rai_spec_config,
        cb: Option<rai_stream_cb>,
        cb_args: *mut c_void,
        out: *mut rai_spec_stats,
        err: *mut c_char,
        err_len: usize,
    ) -> i32,
}

impl std::fmt::Debug for SpecApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecApi").field("path", &self.path).finish()
    }
}

impl SpecApi {
    /// Where the shim is expected: `$RUSTAI_SPEC_DLL`, else next to the running executable.
    pub fn default_path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("RUSTAI_SPEC_DLL") {
            return Some(PathBuf::from(p));
        }
        Some(
            std::env::current_exe()
                .ok()?
                .parent()?
                .join("rustai_spec.dll"),
        )
    }

    /// Load the shim. Must be called after [`Api::load`] (which puts the OpenVINO DLLs on `PATH`
    /// and loads them), so the shim's imports of openvino_genai.dll resolve to the same runtime.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!("{} not found", path.display()));
        }
        let lib = unsafe { Library::new(path) }
            .map_err(|e| format!("loading {}: {e}", path.display()))?;
        unsafe {
            let abi: libloading::Symbol<unsafe extern "C" fn() -> i32> = lib
                .get(b"rai_spec_abi\0")
                .map_err(|e| format!("rai_spec_abi: {e}"))?;
            let v = abi();
            if v != SPEC_ABI {
                return Err(format!(
                    "{} has ABI {v}, this rustai needs {SPEC_ABI} (rebuild rustAI)",
                    path.display()
                ));
            }
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", $name))?
                };
            }
            Ok(Self {
                path: path.to_path_buf(),
                rai_spec_create: sym!("rai_spec_create"),
                rai_spec_free: sym!("rai_spec_free"),
                rai_spec_generate: sym!("rai_spec_generate"),
                _lib: lib,
            })
        }
    }
}
