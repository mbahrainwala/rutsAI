//! What a Hugging Face model is (text LLM, MoE, hybrid/SSM, vision-language) and where it can run.
//! Decided from `config.json` before any weights are downloaded.
//!
//! The lists mirror what the pinned optimum-intel (2.4) can export to OpenVINO.

use serde_json::Value;

use crate::device::{Device, ModelKind};

/// Dense decoder-only text models validated on the NPU's static-shape LLM pipeline.
const NPU_TESTED: &[&str] = &[
    "llama",
    "mistral",
    "ministral3",
    "qwen2",
    "qwen3",
    "phi3",
    "phi",
    "gemma",
    "gemma2",
    "gemma3_text",
    "granite",
    "minicpm",
    "minicpm3",
    "stablelm",
    "chatglm",
    "glm",
    "glm4",
    "internlm2",
    "baichuan",
    "olmo",
    "olmo2",
    "falcon",
    "gpt_neox",
    "gptj",
    "exaone",
    "exaone4",
    "aquila",
    "persimmon",
    "xglm",
    "codegen",
    "bloom",
    "starcoder2",
    "gpt_bigcode",
    "cohere",
    "cohere2",
    "jais",
    "smollm3",
    "arcee",
];

/// Other decoder-only text models optimum-intel exports (dense ones are tried on the NPU).
const TEXT_EXPORTABLE: &[&str] = &[
    "afmoe",
    "arctic",
    "biogpt",
    "bitnet",
    "dbrx",
    "deci",
    "deepseek",
    "deepseek_v2",
    "deepseek_v3",
    "falcon_mamba",
    "gemma3n_text",
    "gemma4_text",
    "gemma4_unified_text",
    "gpt2",
    "gpt_neo",
    "gpt_neox_japanese",
    "gpt_oss",
    "granitemoe",
    "granitemoehybrid",
    "hunyuan_v1_dense",
    "internlm",
    "lfm2",
    "lfm2_moe",
    "lfm3",
    "llama4_text",
    "mamba",
    "mixtral",
    "mpt",
    "nemotron_h",
    "opt",
    "orion",
    "ouro",
    "phimoe",
    "qwen",
    "qwen2_moe",
    "qwen3_5_moe_text",
    "qwen3_5_text",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_vl_text",
    "xverse",
    "zamba2",
];

/// Vision-language models optimum-intel exports (run with OpenVINO's VLMPipeline).
const VLM_EXPORTABLE: &[&str] = &[
    "gemma3",
    "gemma3n",
    "gemma4",
    "gemma4_unified",
    "idefics3",
    "internvl_chat",
    "llava",
    "llava-qwen2",
    "llava_next",
    "minicpmv",
    "minicpmv4_7",
    "minicpmo",
    "mistral3",
    "phi3_v",
    "phi4_multimodal",
    "phi4mm",
    "qwen2_5_vl",
    "qwen2_vl",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_vl",
    "smolvlm",
    "llama4",
    "lfm3_vl",
];

/// State-space / hybrid-attention architectures: not supported by the NPU's static KV-cache pipeline.
const SSM_OR_HYBRID: &[&str] = &[
    "mamba",
    "falcon_mamba",
    "zamba2",
    "nemotron_h",
    "granitemoehybrid",
    "lfm2",
    "lfm2_moe",
    "qwen3_next",
    "jamba",
];

const NOT_CHAT: &[(&str, &str)] = &[
    ("bert", "an encoder model"),
    ("roberta", "an encoder model"),
    ("xlm-roberta", "an encoder model"),
    ("deberta", "an encoder model"),
    ("deberta-v2", "an encoder model"),
    ("t5", "a seq2seq model"),
    ("bart", "a seq2seq model"),
    ("mbart", "a seq2seq model"),
    ("marian", "a translation model"),
    ("pegasus", "a seq2seq model"),
    ("bigbird_pegasus", "a seq2seq model"),
    ("blenderbot", "a seq2seq model"),
    ("blenderbot-small", "a seq2seq model"),
    ("whisper", "a speech model"),
    ("wav2vec2", "a speech model"),
    ("clip", "a vision encoder"),
    ("siglip", "a vision encoder"),
    ("vit", "a vision encoder"),
];

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Dense text model: runs on the NPU (default) or CPU/iGPU.
    Npu,
    /// Runs on CPU/iGPU but not the NPU, with the reason.
    OffNpu(String),
    /// Cannot run in rustAI.
    No(String),
    /// Not on any list; `--force` may still work.
    Unknown(String),
}

#[derive(Debug, Clone)]
pub struct Assessment {
    pub model_type: String,
    pub kind: ModelKind,
    pub moe: bool,
    pub verdict: Verdict,
}

impl Assessment {
    /// Device used when the user does not pick one.
    pub fn default_device(&self) -> Device {
        match self.verdict {
            Verdict::Npu => Device::Npu,
            _ => Device::Cpu,
        }
    }

    pub fn describe(&self) -> String {
        let mut parts = vec![format!("'{}'", self.model_type)];
        if self.kind == ModelKind::Vlm {
            parts.push("vision-language".into());
        }
        if self.moe {
            parts.push("Mixture-of-Experts".into());
        }
        parts.join(", ")
    }
}

/// Text config: VLMs nest the language model's settings under `text_config`.
fn text_config(cfg: &Value) -> &Value {
    cfg.get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(cfg)
}

fn num(v: &Value, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|k| v.get(*k).and_then(Value::as_u64))
}

pub fn assess(cfg: &Value) -> Assessment {
    let mt = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_lowercase();
    let tc = text_config(cfg);
    let text_mt = tc
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or(&mt)
        .to_lowercase();
    let experts = num(
        tc,
        &[
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
        ],
    )
    .unwrap_or(0);
    let moe = experts > 1
        || mt.contains("moe")
        || text_mt.contains("moe")
        || [
            "mixtral",
            "dbrx",
            "arctic",
            "gpt_oss",
            "deepseek_v2",
            "deepseek_v3",
            "phimoe",
            "afmoe",
            "llama4_text",
            "jamba",
        ]
        .contains(&text_mt.as_str());
    let vision = cfg.get("vision_config").is_some_and(|v| v.is_object())
        || VLM_EXPORTABLE.contains(&mt.as_str());
    let kind = if vision {
        ModelKind::Vlm
    } else {
        ModelKind::Llm
    };
    let a = |verdict| Assessment {
        model_type: mt.clone(),
        kind,
        moe,
        verdict,
    };

    if mt.is_empty() {
        return a(Verdict::Unknown("config.json has no model_type".into()));
    }
    if let Some((_, what)) = NOT_CHAT.iter().find(|(t, _)| *t == mt) {
        return a(Verdict::No(format!(
            "model_type '{mt}' is {what}, not a chat model"
        )));
    }
    if vision {
        if VLM_EXPORTABLE.contains(&mt.as_str()) {
            return a(Verdict::OffNpu(
                "vision-language models run on the CPU or iGPU".into(),
            ));
        }
        return a(Verdict::Unknown(format!(
            "vision-language model_type '{mt}' is not on the exportable list"
        )));
    }
    let known = NPU_TESTED.contains(&mt.as_str()) || TEXT_EXPORTABLE.contains(&mt.as_str());
    if !known {
        return a(Verdict::Unknown(format!(
            "model_type '{mt}' is not on rustAI's supported list"
        )));
    }
    if moe {
        return a(Verdict::OffNpu(
            "Mixture-of-Experts models are not supported by the NPU pipeline".into(),
        ));
    }
    if SSM_OR_HYBRID.contains(&mt.as_str()) {
        return a(Verdict::OffNpu(
            "state-space/hybrid-attention models are not supported by the NPU pipeline".into(),
        ));
    }
    a(Verdict::Npu)
}

/// Bytes per parameter of the source checkpoint, from `torch_dtype`/`dtype` or the quantization config.
fn source_bytes_per_param(cfg: &Value) -> f64 {
    let tc = text_config(cfg);
    let quant = cfg
        .get("quantization_config")
        .or_else(|| tc.get("quantization_config"));
    if let Some(q) = quant {
        let method = q.get("quant_method").and_then(Value::as_str).unwrap_or("");
        if method.contains("fp8") {
            return 1.0;
        }
        if let Some(bits) = q.get("bits").and_then(Value::as_u64) {
            return bits as f64 / 8.0;
        }
    }
    let dtype = ["torch_dtype", "dtype"]
        .iter()
        .find_map(|k| cfg.get(*k).or_else(|| tc.get(*k)).and_then(Value::as_str))
        .unwrap_or("bfloat16");
    match dtype {
        "float32" => 4.0,
        "float8_e4m3fn" | "float8_e5m2" => 1.0,
        _ => 2.0,
    }
}

/// Estimated size after INT4 conversion, from the size of the source weight files.
/// INT4 weights with group scales plus INT8 embeddings average ~0.56 bytes/parameter.
pub fn estimate_int4_bytes(cfg: &Value, source_weight_bytes: u64) -> u64 {
    let params = source_weight_bytes as f64 / source_bytes_per_param(cfg);
    (params * 0.56) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dense_text_goes_to_npu() {
        let a = assess(&json!({"model_type": "qwen2"}));
        assert_eq!(a.verdict, Verdict::Npu);
        assert_eq!(a.default_device(), Device::Npu);
        assert_eq!(a.kind, ModelKind::Llm);
    }

    #[test]
    fn moe_goes_off_npu() {
        let a = assess(&json!({"model_type": "qwen3_moe", "num_experts": 128}));
        assert!(a.moe);
        assert!(matches!(a.verdict, Verdict::OffNpu(_)));
        assert_eq!(a.default_device(), Device::Cpu);
        assert!(matches!(
            assess(&json!({"model_type": "mixtral", "num_local_experts": 8})).verdict,
            Verdict::OffNpu(_)
        ));
    }

    #[test]
    fn vlm_detected_from_vision_config() {
        let a = assess(&json!({"model_type": "qwen2_5_vl", "vision_config": {}}));
        assert_eq!(a.kind, ModelKind::Vlm);
        assert!(matches!(a.verdict, Verdict::OffNpu(_)));
    }

    #[test]
    fn moe_vlm_unknown_type() {
        let a = assess(
            &json!({"model_type": "qwen4_moe", "vision_config": {}, "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256}}),
        );
        assert!(a.moe);
        assert_eq!(a.kind, ModelKind::Vlm);
        assert!(matches!(a.verdict, Verdict::Unknown(_)));
    }

    #[test]
    fn refusals() {
        assert!(matches!(
            assess(&json!({"model_type": "bert"})).verdict,
            Verdict::No(_)
        ));
        assert!(matches!(
            assess(&json!({"model_type": "whisper"})).verdict,
            Verdict::No(_)
        ));
        assert!(matches!(assess(&json!({})).verdict, Verdict::Unknown(_)));
    }

    #[test]
    fn size_estimates() {
        // 7B params in bf16 = 14 GB -> ~3.9 GB INT4
        let e = estimate_int4_bytes(&json!({"torch_dtype": "bfloat16"}), 14_000_000_000);
        assert!((3.8e9..4.1e9).contains(&(e as f64)));
        // fp8 checkpoint: 35 GB -> 35B params -> ~19.6 GB
        let e = estimate_int4_bytes(
            &json!({"quantization_config": {"quant_method": "fp8"}}),
            35_000_000_000,
        );
        assert!((19e9..20.5e9).contains(&(e as f64)));
    }
}
