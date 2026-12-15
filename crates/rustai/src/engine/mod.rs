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
    /// Ask a reasoning model to answer without thinking first (models whose chat template reads
    /// `enable_thinking`, such as Qwen3.x, on llama.cpp or OpenVINO). For short, mechanical jobs.
    pub no_think: bool,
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
            no_think: false,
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
    /// Speculative decoding: share of the draft model's proposed tokens the main model accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_acceptance: Option<f32>,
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
    /// The speculative decoding shim, if it was built and loads.
    pub spec: Option<std::sync::Arc<sys::SpecApi>>,
    /// Draft tokens proposed per speculative step.
    pub num_assistant_tokens: usize,
}

/// A device to try for a draft model (see `speculative.draft_devices`).
#[derive(Debug, Clone)]
pub struct DraftDevice {
    /// "dgpu", "igpu", "npu" or "cpu".
    pub label: String,
    /// rustAI device and its OpenVINO name, or why this candidate can't be used here.
    pub resolved: std::result::Result<(Device, String), String>,
}

/// Draft model for speculative decoding, with devices to try in order.
#[derive(Debug, Clone)]
pub struct DraftTarget {
    pub model_id: String,
    pub model_dir: std::path::PathBuf,
    pub devices: Vec<DraftDevice>,
    /// The model's own multi-token-prediction head (draft dir = model dir).
    pub mtp: bool,
    /// Why the devices are in this order (e.g. the NPU measured faster than the iGPU).
    pub order_note: Option<String>,
}

/// Generation speed (tokens/s) of the text model in `model_dir` on `device`: a short warm-up,
/// then a timed greedy run of `tokens` tokens. Used to choose the faster device for a draft.
pub fn bench_tokens_per_sec(
    api: &Api,
    model_dir: &Path,
    device: Device,
    ov_device: &str,
    opts: &EngineOptions,
    tokens: u32,
) -> Result<f32> {
    let mut pipe = Pipeline::create(api, model_dir, ModelKind::Llm, device, ov_device, opts)?;
    let messages = [ChatMessage::new(
        "user",
        "Write a short paragraph about how rivers shape the land around them.",
    )];
    let mut params = GenParams {
        max_new_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 0.0,
        stop: Vec::new(),
        seed: None,
        no_think: false,
    };
    pipe.generate(&messages, &[], None, &params, &mut |_| true)?;
    params.max_new_tokens = tokens;
    let stats = pipe.generate(&messages, &[], None, &params, &mut |_| true)?;
    Ok(stats.tokens_per_sec)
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
    /// A GGUF model served by llama.cpp (NVIDIA/AMD GPUs or the CPU).
    Llama(Box<crate::llama::server::LlamaServer>),
    Llm(*mut sys::ov_genai_llm_pipeline),
    Vlm(*mut sys::ov_genai_vlm_pipeline),
    /// LLM with a draft model, through the C++ shim.
    Spec(*mut c_void, std::sync::Arc<sys::SpecApi>, usize),
}

/// A compiled pipeline. Not `Send`: it lives on the engine worker thread.
pub struct Pipeline<'a> {
    api: &'a Api,
    raw: Raw,
    /// Token ids that end a reply (see [`end_token_ids`]).
    stop_ids: Vec<i64>,
}

/// Every token id that should end a reply: generation_config.json's `eos_token_id` (a number or
/// a list) plus the tokenizer's EOS from openvino_tokenizer.xml. Some exports (e.g. Qwen3.5) put
/// only `<|endoftext|>` in generation_config.json while the chat template ends turns with
/// `<|im_end|>` (the tokenizer's EOS), so without this the model runs past its turn and invents
/// the next one.
pub fn end_token_ids(model_dir: &Path) -> Vec<i64> {
    let mut ids = Vec::new();
    if let Ok(text) = std::fs::read_to_string(model_dir.join("generation_config.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&text)
    {
        match v.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => ids.extend(n.as_i64()),
            Some(serde_json::Value::Array(a)) => ids.extend(a.iter().filter_map(|x| x.as_i64())),
            _ => {}
        }
    }
    if let Ok(xml) = std::fs::read_to_string(model_dir.join("openvino_tokenizer.xml"))
        && let Some(rest) = xml.split("<eos_token_id value=\"").nth(1)
        && let Some(id) = rest.split('"').next().and_then(|s| s.parse::<i64>().ok())
    {
        ids.push(id);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Properties for compiling on `device` (cache dir, and the NPU's static-shape settings).
fn device_props(device: Device, opts: &EngineOptions) -> Vec<(String, String)> {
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
    props
}

/// Flatten key/value properties into owned C strings plus a `k, v, k, v` pointer array.
fn kv_cstrings(props: &[(String, String)]) -> Result<(Vec<CString>, Vec<*const c_char>)> {
    let mut owned = Vec::with_capacity(props.len() * 2);
    for (k, v) in props {
        owned.push(cstring(k)?);
        owned.push(cstring(v)?);
    }
    let ptrs = owned.iter().map(|s| s.as_ptr()).collect();
    Ok((owned, ptrs))
}

/// Read a NUL-terminated error buffer filled by the shim.
fn err_text(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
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
        let props = device_props(device, opts);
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
        Ok(Self {
            api,
            raw,
            stop_ids: end_token_ids(model_dir),
        })
    }

    /// A GGUF model on a running llama-server.
    pub fn from_llama(api: &'a Api, server: crate::llama::server::LlamaServer) -> Self {
        Self {
            api,
            raw: Raw::Llama(Box::new(server)),
            stop_ids: Vec::new(),
        }
    }

    /// A text model with a draft model for speculative decoding (through the C++ shim).
    #[allow(clippy::too_many_arguments)]
    pub fn create_spec(
        api: &'a Api,
        spec: &std::sync::Arc<sys::SpecApi>,
        model_dir: &Path,
        kind: ModelKind,
        device: Device,
        ov_device: &str,
        draft_dir: &Path,
        draft_device: Device,
        draft_ov_device: &str,
        no_prefix_cache: bool,
        opts: &EngineOptions,
    ) -> Result<Self> {
        let main_dir = cstring(&model_dir.to_string_lossy())?;
        let main_dev = cstring(ov_device)?;
        let d_dir = cstring(&draft_dir.to_string_lossy())?;
        let d_dev = cstring(draft_ov_device)?;
        let (_m_owned, m_ptrs) = kv_cstrings(&device_props(device, opts))?;
        let (_d_owned, d_ptrs) = kv_cstrings(&device_props(draft_device, opts))?;
        let mut flags = 0;
        if kind == ModelKind::Vlm {
            flags |= sys::RAI_SPEC_VLM;
        }
        if no_prefix_cache {
            flags |= sys::RAI_SPEC_NO_PREFIX_CACHE;
        }
        let mut err = vec![0u8; 4096];
        let raw = unsafe {
            (spec.rai_spec_create)(
                main_dir.as_ptr(),
                main_dev.as_ptr(),
                d_dir.as_ptr(),
                d_dev.as_ptr(),
                m_ptrs.as_ptr(),
                m_ptrs.len(),
                d_ptrs.as_ptr(),
                d_ptrs.len(),
                flags,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if raw.is_null() {
            bail!(
                "loading with draft model on {draft_ov_device} failed: {}",
                err_text(&err)
            );
        }
        Ok(Self {
            api,
            raw: Raw::Spec(raw, spec.clone(), opts.num_assistant_tokens),
            stop_ids: Vec::new(), // the shim adds the tokenizer's EOS itself
        })
    }

    /// Speculative generation through the shim.
    #[allow(clippy::too_many_arguments)]
    fn generate_spec(
        spec: &sys::SpecApi,
        pipe: *mut c_void,
        num_assistant_tokens: usize,
        messages: &[ChatMessage],
        images: &[Image],
        tools: Option<&serde_json::Value>,
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let msgs = cstring(&serde_json::to_string(messages)?)?;
        let tools = tools
            .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
            .map(|t| cstring(&t.to_string()))
            .transpose()?;
        let stops: Vec<CString> = params
            .stop
            .iter()
            .map(|s| cstring(s))
            .collect::<Result<_>>()?;
        let stop_ptrs: Vec<*const c_char> = stops.iter().map(|s| s.as_ptr()).collect();
        let cfg = sys::rai_spec_config {
            max_new_tokens: params.max_new_tokens as usize,
            do_sample: (params.temperature > 0.0) as i32,
            temperature: params.temperature,
            top_p: params.top_p.clamp(0.01, 1.0),
            top_k: params.top_k as usize,
            repetition_penalty: params.repetition_penalty,
            has_seed: params.seed.is_some() as i32,
            seed: params.seed.unwrap_or(0) as usize,
            num_assistant_tokens,
            stop: if stop_ptrs.is_empty() {
                ptr::null()
            } else {
                stop_ptrs.as_ptr()
            },
            n_stop: stop_ptrs.len(),
            no_think: params.no_think as i32,
        };

        struct Ctx<'f> {
            f: &'f mut dyn FnMut(&str) -> bool,
        }
        unsafe extern "C" fn trampoline(s: *const c_char, args: *mut c_void) -> i32 {
            let ctx = unsafe { &mut *(args as *mut Ctx) };
            let text = unsafe { sys::cstr(s) };
            let keep = catch_unwind(AssertUnwindSafe(|| (ctx.f)(&text))).unwrap_or(false);
            (!keep) as i32
        }
        for img in images {
            if img.rgb.len() != img.width as usize * img.height as usize * 3 {
                bail!(
                    "image buffer size does not match {}x{} RGB",
                    img.width,
                    img.height
                );
            }
        }
        let imgs: Vec<sys::rai_image> = images
            .iter()
            .map(|i| sys::rai_image {
                rgb: i.rgb.as_ptr(),
                width: i.width as usize,
                height: i.height as usize,
            })
            .collect();
        let mut ctx = Ctx { f: on_token };
        let mut out = sys::rai_spec_stats::default();
        let mut err = vec![0u8; 4096];
        let st = unsafe {
            (spec.rai_spec_generate)(
                pipe,
                msgs.as_ptr(),
                tools.as_ref().map_or(ptr::null(), |t| t.as_ptr()),
                if imgs.is_empty() {
                    ptr::null()
                } else {
                    imgs.as_ptr()
                },
                imgs.len(),
                &cfg,
                Some(trampoline),
                &mut ctx as *mut Ctx as *mut c_void,
                &mut out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if st != 0 {
            bail!("generation failed: {}", err_text(&err));
        }
        Ok(GenStats {
            input_tokens: out.input_tokens,
            output_tokens: out.output_tokens,
            ttft_ms: out.ttft_ms,
            tokens_per_sec: out.tokens_per_sec,
            finish_reason: if out.stopped != 0 {
                "cancelled".into()
            } else if out.output_tokens >= params.max_new_tokens as usize {
                "length".into()
            } else {
                "stop".into()
            },
            draft_acceptance: (out.draft_tokens > 0)
                .then(|| out.accepted_tokens as f32 / out.draft_tokens as f32),
        })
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
        if let Raw::Spec(pipe, spec, n) = &self.raw {
            return Self::generate_spec(spec, *pipe, *n, messages, images, tools, params, on_token);
        }
        if let Raw::Llama(server) = &mut self.raw {
            return server.generate(messages, images, tools, params, on_token);
        }
        let config = self.make_config(params)?;
        let history = ChatHistory::new(api, messages, tools, params.no_think)?;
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
            Raw::Spec(..) | Raw::Llama(_) => unreachable!("handled above"),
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
                Raw::Spec(..) | Raw::Llama(_) => sys::OV_OK + 1, // configured elsewhere; never reached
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
            if !self.stop_ids.is_empty() {
                check(
                    api,
                    (api.ov_genai_generation_config_set_stop_token_ids)(
                        raw,
                        self.stop_ids.as_ptr(),
                        self.stop_ids.len(),
                    ),
                    "stop_token_ids",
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
                Raw::Spec(p, ref spec, _) => (spec.rai_spec_free)(p),
                Raw::Llama(_) => {} // dropping the server stops its process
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
        no_think: bool,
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
            if no_think {
                // Qwen3.x templates read this and close the reasoning block in the prompt.
                let container = json_container(api, r#"{"enable_thinking": false}"#)?;
                let st = (api.ov_genai_chat_history_set_extra_context)(hist, container);
                (api.ov_genai_json_container_free)(container);
                if st != 0 {
                    bail!("passing enable_thinking to the chat template failed (status {st})");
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

#[cfg(test)]
mod end_token_tests {
    use super::end_token_ids;

    #[test]
    fn merges_generation_config_and_tokenizer_eos() {
        let dir = std::env::temp_dir().join(format!("rustai-eos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": 248044}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("openvino_tokenizer.xml"),
            "<rt_info><eos_token_id value=\"248046\" /><pad_token_id value=\"248044\" /></rt_info>",
        )
        .unwrap();
        assert_eq!(end_token_ids(&dir), vec![248044, 248046]);
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [1, 248046]}"#,
        )
        .unwrap();
        assert_eq!(end_token_ids(&dir), vec![1, 248046]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
