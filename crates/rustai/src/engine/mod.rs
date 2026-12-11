//! Safe wrapper over OpenVINO GenAI's `LLMPipeline` (text models) and `VLMPipeline`
//! (vision-language models), compiled for one device: the NPU, the CPU or the integrated GPU.

pub mod worker;

use std::ffi::{CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

use anyhow::{Result, anyhow, bail};
use openvino_genai_sys::{self as sys, Api, OV_OK};
use serde::{Deserialize, Serialize};

pub use worker::{Engine, Event};

pub use crate::device::{Device, ModelKind};

/// One chat message, in the shape Hugging Face chat templates expect (OpenAI-like).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    /// "system", "user", "assistant" or "tool".
    pub role: String,
    pub content: String,
    /// Assistant turns that call tools.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Tool turns: the call this result answers, and the tool's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    /// The result of `call`, as a `tool` message.
    pub fn tool_result(call: &ToolCall, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: content.into(),
            tool_call_id: Some(call.id.clone()),
            name: Some(call.function.name.clone()),
            ..Default::default()
        }
    }
}

/// A function call made by the model. `arguments` is a JSON object (chat templates iterate it).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

impl ToolCall {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        Self {
            id: id.into(),
            kind: function_type(),
            function: FunctionCall {
                name: name.into(),
                arguments,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
}

impl From<&crate::config::GenerationDefaults> for GenParams {
    fn from(d: &crate::config::GenerationDefaults) -> Self {
        Self {
            max_new_tokens: d.max_new_tokens,
            temperature: d.temperature,
            top_p: d.top_p,
            top_k: d.top_k,
            repetition_penalty: d.repetition_penalty,
            stop: Vec::new(),
            seed: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct GenStats {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub ttft_ms: f32,
    pub tokens_per_sec: f32,
    /// "stop", "length" or "cancelled".
    pub finish_reason: String,
}

/// Pipeline construction options.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// NPU only: static prompt window and reserved answer length.
    pub npu_max_prompt_len: u32,
    pub npu_min_response_len: u32,
    pub npu_generate_hint: String,
    /// Compiled-model cache (NPU blobs, GPU kernels).
    pub cache_dir: std::path::PathBuf,
    /// Inference threads for CPU models.
    pub cpu_threads: u32,
}

/// An RGB8 image for vision-language models.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// `width * height * 3` bytes, row-major RGB.
    pub rgb: Vec<u8>,
}

enum Raw {
    Llm(*mut sys::ov_genai_llm_pipeline),
    Vlm(*mut sys::ov_genai_vlm_pipeline),
}

/// A compiled pipeline. Not `Send`: it lives on the engine worker thread.
pub struct Pipeline<'a> {
    api: &'a Api,
    raw: Raw,
}

type CreateFn<P> =
    unsafe extern "C" fn(*const c_char, *const c_char, usize, *mut *mut P, ...) -> sys::ov_status_e;

/// Call a variadic `*_pipeline_create` with up to MAX_PROPERTY_PAIRS key/value properties.
fn create_raw<P>(
    api: &Api,
    f: CreateFn<P>,
    dir: &Path,
    device: &str,
    props: &[(String, String)],
) -> Result<*mut P> {
    let path = cstring(&dir.to_string_lossy())?;
    let dev = cstring(device)?;
    let owned: Vec<(CString, CString)> = props
        .iter()
        .map(|(k, v)| Ok((cstring(k)?, cstring(v)?)))
        .collect::<Result<_>>()?;
    assert!(owned.len() <= sys::MAX_PROPERTY_PAIRS);
    // Always pass 8 pairs (null-padded) and tell the callee how many argument slots are real.
    let mut a: [*const c_char; 2 * sys::MAX_PROPERTY_PAIRS] =
        [ptr::null(); 2 * sys::MAX_PROPERTY_PAIRS];
    for (i, (k, v)) in owned.iter().enumerate() {
        a[2 * i] = k.as_ptr();
        a[2 * i + 1] = v.as_ptr();
    }
    let mut raw = ptr::null_mut();
    let st = unsafe {
        f(
            path.as_ptr(),
            dev.as_ptr(),
            owned.len() * 2,
            &mut raw,
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            a[6],
            a[7],
            a[8],
            a[9],
            a[10],
            a[11],
            a[12],
            a[13],
            a[14],
            a[15],
        )
    };
    if st != OV_OK || raw.is_null() {
        bail!(
            "loading model on {device} failed: {}",
            api.error_message(st)
        );
    }
    Ok(raw)
}

impl<'a> Pipeline<'a> {
    /// `ov_device` is the OpenVINO device string ("NPU", "CPU", "GPU.0", …) for `device`.
    pub fn create(
        api: &'a Api,
        model_dir: &Path,
        kind: ModelKind,
        device: Device,
        ov_device: &str,
        opts: &EngineOptions,
    ) -> Result<Self> {
        let mut props = vec![(
            "CACHE_DIR".to_string(),
            opts.cache_dir.to_string_lossy().into_owned(),
        )];
        if device == Device::Npu {
            props.push(("MAX_PROMPT_LEN".into(), opts.npu_max_prompt_len.to_string()));
            props.push((
                "MIN_RESPONSE_LEN".into(),
                opts.npu_min_response_len.to_string(),
            ));
            props.push(("GENERATE_HINT".into(), opts.npu_generate_hint.clone()));
        }
        if device == Device::Cpu {
            // Use all but a couple of cores. By default OpenVINO runs latency-bound work on the
            // performance cores only; allow every core type so the thread count is honoured.
            props.push(("INFERENCE_NUM_THREADS".into(), opts.cpu_threads.to_string()));
            props.push(("SCHEDULING_CORE_TYPE".into(), "ANY_CORE".into()));
        }
        let raw = match kind {
            ModelKind::Llm => Raw::Llm(create_raw(
                api,
                api.ov_genai_llm_pipeline_create,
                model_dir,
                ov_device,
                &props,
            )?),
            ModelKind::Vlm => Raw::Vlm(create_raw(
                api,
                api.ov_genai_vlm_pipeline_create,
                model_dir,
                ov_device,
                &props,
            )?),
        };
        Ok(Self { api, raw })
    }

    /// Generate an assistant reply for `messages` using the model's own chat template.
    /// `images` (VLM only) belong to the latest user message. `tools` (a JSON array of
    /// OpenAI-style function definitions) is handed to the template as `tools`.
    /// `on_token` receives decoded text chunks and returns `false` to stop early.
    pub fn generate(
        &mut self,
        messages: &[ChatMessage],
        images: &[Image],
        tools: Option<&serde_json::Value>,
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let api = self.api;
        if !images.is_empty() && matches!(self.raw, Raw::Llm(_)) {
            bail!("this model is text-only and cannot take images");
        }
        let config = self.make_config(params)?;
        let history = ChatHistory::new(api, messages, tools)?;
        let tensors = Tensors::new(api, images)?;

        struct Ctx<'f> {
            f: &'f mut dyn FnMut(&str) -> bool,
            stopped: bool,
        }
        unsafe extern "C" fn trampoline(
            s: *const c_char,
            args: *mut c_void,
        ) -> sys::ov_genai_streaming_status_e {
            let ctx = unsafe { &mut *(args as *mut Ctx) };
            let text = unsafe { sys::cstr(s) };
            let keep = catch_unwind(AssertUnwindSafe(|| (ctx.f)(&text))).unwrap_or(false);
            if keep {
                sys::OV_GENAI_STREAMING_STATUS_RUNNING
            } else {
                ctx.stopped = true;
                sys::OV_GENAI_STREAMING_STATUS_STOP
            }
        }
        let mut ctx = Ctx {
            f: on_token,
            stopped: false,
        };
        let streamer = sys::streamer_callback {
            callback_func: Some(trampoline),
            args: &mut ctx as *mut Ctx as *mut c_void,
        };

        let mut stats = GenStats::default();
        let read_metrics = |m: *mut sys::ov_genai_perf_metrics, stats: &mut GenStats| unsafe {
            let (mut sd, mut tp, mut ttft) = (0f32, 0f32, 0f32);
            (api.ov_genai_perf_metrics_get_num_input_tokens)(m, &mut stats.input_tokens);
            (api.ov_genai_perf_metrics_get_num_generation_tokens)(m, &mut stats.output_tokens);
            (api.ov_genai_perf_metrics_get_ttft)(m, &mut ttft, &mut sd);
            (api.ov_genai_perf_metrics_get_throughput)(m, &mut tp, &mut sd);
            stats.ttft_ms = ttft;
            stats.tokens_per_sec = tp;
        };
        match self.raw {
            Raw::Llm(pipe) => unsafe {
                let mut results = ptr::null_mut();
                let st = (api.ov_genai_llm_pipeline_generate_with_history)(
                    pipe,
                    history.0,
                    config.0,
                    &streamer,
                    &mut results,
                );
                if st != OV_OK {
                    if !results.is_null() {
                        (api.ov_genai_decoded_results_free)(results);
                    }
                    bail!("generation failed: {}", api.error_message(st));
                }
                let mut m = ptr::null_mut();
                if (api.ov_genai_decoded_results_get_perf_metrics)(results, &mut m) == OV_OK
                    && !m.is_null()
                {
                    read_metrics(m, &mut stats);
                    (api.ov_genai_decoded_results_perf_metrics_free)(m);
                }
                (api.ov_genai_decoded_results_free)(results);
            },
            Raw::Vlm(pipe) => unsafe {
                let mut results = ptr::null_mut();
                let st = (api.ov_genai_vlm_pipeline_generate_with_history)(
                    pipe,
                    history.0,
                    tensors.ptrs(),
                    tensors.len(),
                    config.0,
                    &streamer,
                    &mut results,
                );
                if st != OV_OK {
                    if !results.is_null() {
                        (api.ov_genai_vlm_decoded_results_free)(results);
                    }
                    bail!("generation failed: {}", api.error_message(st));
                }
                let mut m = ptr::null_mut();
                if (api.ov_genai_vlm_decoded_results_get_perf_metrics)(results, &mut m) == OV_OK
                    && !m.is_null()
                {
                    read_metrics(m, &mut stats);
                    (api.ov_genai_vlm_decoded_results_perf_metrics_free)(m);
                }
                (api.ov_genai_vlm_decoded_results_free)(results);
            },
        }
        stats.finish_reason = if ctx.stopped {
            "cancelled".into()
        } else if stats.output_tokens >= params.max_new_tokens as usize {
            "length".into()
        } else {
            "stop".into()
        };
        Ok(stats)
    }

    fn make_config(&self, p: &GenParams) -> Result<GenConfig<'a>> {
        let api = self.api;
        let mut raw = ptr::null_mut();
        // Start from the model's generation_config.json (EOS ids etc.), then override.
        let st = unsafe {
            match self.raw {
                Raw::Llm(pipe) => (api.ov_genai_llm_pipeline_get_generation_config)(pipe, &mut raw),
                Raw::Vlm(pipe) => (api.ov_genai_vlm_pipeline_get_generation_config)(pipe, &mut raw),
            }
        };
        if st != OV_OK || raw.is_null() {
            check(
                api,
                unsafe { (api.ov_genai_generation_config_create)(&mut raw) },
                "generation_config_create",
            )?;
        }
        let cfg = GenConfig(raw, api);
        unsafe {
            check(
                api,
                (api.ov_genai_generation_config_set_max_new_tokens)(raw, p.max_new_tokens as usize),
                "max_new_tokens",
            )?;
            let sample = p.temperature > 0.0;
            check(
                api,
                (api.ov_genai_generation_config_set_do_sample)(raw, sample),
                "do_sample",
            )?;
            if sample {
                check(
                    api,
                    (api.ov_genai_generation_config_set_temperature)(raw, p.temperature),
                    "temperature",
                )?;
                check(
                    api,
                    (api.ov_genai_generation_config_set_top_p)(raw, p.top_p.clamp(0.01, 1.0)),
                    "top_p",
                )?;
                check(
                    api,
                    (api.ov_genai_generation_config_set_top_k)(raw, p.top_k as usize),
                    "top_k",
                )?;
            }
            if p.repetition_penalty > 0.0 {
                check(
                    api,
                    (api.ov_genai_generation_config_set_repetition_penalty)(
                        raw,
                        p.repetition_penalty,
                    ),
                    "repetition_penalty",
                )?;
            }
            if let Some(seed) = p.seed {
                check(
                    api,
                    (api.ov_genai_generation_config_set_rng_seed)(raw, seed as usize),
                    "rng_seed",
                )?;
            }
            if !p.stop.is_empty() {
                let owned: Vec<CString> =
                    p.stop.iter().map(|s| cstring(s)).collect::<Result<_>>()?;
                let ptrs: Vec<*const c_char> = owned.iter().map(|s| s.as_ptr()).collect();
                check(
                    api,
                    (api.ov_genai_generation_config_set_stop_strings)(
                        raw,
                        ptrs.as_ptr(),
                        ptrs.len(),
                    ),
                    "stop_strings",
                )?;
            }
        }
        Ok(cfg)
    }
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        unsafe {
            match self.raw {
                Raw::Llm(p) => (self.api.ov_genai_llm_pipeline_free)(p),
                Raw::Vlm(p) => (self.api.ov_genai_vlm_pipeline_free)(p),
            }
        }
    }
}

/// OpenVINO tensors viewing the images' pixel buffers ([1, H, W, 3] u8). Borrows `images`.
struct Tensors<'a> {
    api: &'a Api,
    raw: Vec<*mut sys::ov_tensor_t>,
}

impl<'a> Tensors<'a> {
    fn new(api: &'a Api, images: &'a [Image]) -> Result<Self> {
        let mut t = Self {
            api,
            raw: Vec::new(),
        };
        for img in images {
            if img.rgb.len() != img.width as usize * img.height as usize * 3 {
                bail!(
                    "image buffer size does not match {}x{} RGB",
                    img.width,
                    img.height
                );
            }
            // OpenVINO copies the shape during the call, so `dims` only has to live until then.
            let mut dims = [1, img.height as i64, img.width as i64, 3];
            let shape = sys::ov_shape_t {
                rank: 4,
                dims: dims.as_mut_ptr(),
            };
            let mut tensor = ptr::null_mut();
            // The tensor only views the buffer; `images` outlives `Tensors` by the borrow.
            let st = unsafe {
                (api.ov_tensor_create_from_host_ptr)(
                    sys::OV_ELEMENT_U8,
                    shape,
                    img.rgb.as_ptr() as *mut c_void,
                    &mut tensor,
                )
            };
            check(api, st, "creating image tensor")?;
            t.raw.push(tensor);
        }
        Ok(t)
    }

    fn ptrs(&self) -> *const *const sys::ov_tensor_t {
        if self.raw.is_empty() {
            ptr::null()
        } else {
            self.raw.as_ptr() as *const *const sys::ov_tensor_t
        }
    }

    fn len(&self) -> usize {
        self.raw.len()
    }
}

impl Drop for Tensors<'_> {
    fn drop(&mut self) {
        for &t in &self.raw {
            unsafe { (self.api.ov_tensor_free)(t) }
        }
    }
}

struct GenConfig<'a>(*mut sys::ov_genai_generation_config, &'a Api);
impl Drop for GenConfig<'_> {
    fn drop(&mut self) {
        unsafe { (self.1.ov_genai_generation_config_free)(self.0) }
    }
}

struct ChatHistory<'a>(*mut sys::ov_genai_chat_history, &'a Api);
impl<'a> ChatHistory<'a> {
    fn new(
        api: &'a Api,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<Self> {
        unsafe {
            let container = json_container(api, &serde_json::to_string(messages)?)?;
            let mut hist = ptr::null_mut();
            let st = (api.ov_genai_chat_history_create_from_json_container)(&mut hist, container);
            (api.ov_genai_json_container_free)(container);
            if st != 0 || hist.is_null() {
                bail!("building chat history failed (status {st})");
            }
            let history = Self(hist, api);
            if let Some(tools) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
                let container = json_container(api, &tools.to_string())?;
                let st = (api.ov_genai_chat_history_set_tools)(hist, container);
                (api.ov_genai_json_container_free)(container);
                if st != 0 {
                    bail!("passing tool definitions to the chat template failed (status {st})");
                }
            }
            Ok(history)
        }
    }
}
impl Drop for ChatHistory<'_> {
    fn drop(&mut self) {
        unsafe { (self.1.ov_genai_chat_history_free)(self.0) }
    }
}

/// A new JSON container parsed from `json`; the caller frees it.
unsafe fn json_container(api: &Api, json: &str) -> Result<*mut sys::ov_genai_json_container> {
    let json = cstring(json)?;
    let mut container = ptr::null_mut();
    let st = unsafe {
        (api.ov_genai_json_container_create_from_json_string)(&mut container, json.as_ptr())
    };
    if st != 0 || container.is_null() {
        bail!("building chat history JSON failed (status {st})");
    }
    Ok(container)
}

fn check(api: &Api, st: sys::ov_status_e, what: &str) -> Result<()> {
    if st == OV_OK {
        Ok(())
    } else {
        Err(anyhow!("{what}: {}", api.error_message(st)))
    }
}

fn cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| anyhow!("string contains NUL byte"))
}
