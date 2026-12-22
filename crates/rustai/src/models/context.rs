//! The largest context window a model can use on this machine.
//!
//! The window is the smaller of what the model was trained for (`max_position_embeddings` in
//! `config.json`, or `<arch>.context_length` in a GGUF file) and what the KV cache can grow to in
//! the memory left over once the weights are loaded.

use std::path::Path;

use serde_json::Value;

use super::registry::{ModelEntry, ModelFormat};

/// Never go below this (the old default for CPU models), even when memory looks tight.
pub const MIN_WINDOW: usize = 8192;
/// Default largest automatic window for a GGUF model that is only partly on the GPU
/// (`[gpu] offload_ctx_max`).
pub const PARTIAL_OFFLOAD_MAX_WINDOW: usize = 65536;
/// Used when a model records no trained context length.
const UNKNOWN_NATIVE: usize = 32768;

/// What sizing the window needs to know about a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// Trained context length, in tokens.
    pub native: usize,
    /// KV-cache bytes per token (f16 keys and values over all attention layers).
    pub kv_bytes_per_token: u64,
}

fn kv_bytes(attn_layers: u64, kv_heads: u64, k_dim: u64, v_dim: u64) -> u64 {
    (attn_layers * kv_heads * (k_dim + v_dim) * 2).max(1)
}

/// Read the model's shape from its `config.json` (OpenVINO models, and the sidecar GGUF models
/// get) and, for GGUF models, from the weights' header.
pub fn shape(model: &ModelEntry) -> Shape {
    if model.format == ModelFormat::Gguf
        && let Some(file) = &model.gguf
        && let Ok(m) = super::gguf::read_meta(&model.path.join(file))
        && m.block_count > 0
    {
        return gguf_shape(&m);
    }
    config_shape(&model.path).unwrap_or(Shape {
        native: UNKNOWN_NATIVE,
        kv_bytes_per_token: 0,
    })
}

fn gguf_shape(m: &super::gguf::GgufMeta) -> Shape {
    let heads = m.head_count.max(1);
    let kv_heads = if m.head_count_kv > 0 {
        m.head_count_kv
    } else {
        heads
    };
    let head_dim = if m.embedding_length > 0 {
        m.embedding_length / heads
    } else {
        128
    };
    let k = if m.key_length > 0 {
        m.key_length
    } else {
        head_dim
    };
    let v = if m.value_length > 0 {
        m.value_length
    } else {
        head_dim
    };
    let attn_layers = match m.full_attention_interval {
        n if n > 1 => m.block_count.div_ceil(n),
        _ => m.block_count,
    };
    Shape {
        native: match m.context_length {
            0 => UNKNOWN_NATIVE,
            n => n as usize,
        },
        kv_bytes_per_token: kv_bytes(attn_layers, kv_heads, k, v),
    }
}

fn config_shape(dir: &Path) -> Option<Shape> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let c: Value = serde_json::from_str(&text).ok()?;
    // Vision-language models keep the language model's settings under `text_config`.
    let t = if c["text_config"].is_object() {
        &c["text_config"]
    } else {
        &c
    };
    let num = |k: &str| t[k].as_u64().or_else(|| c[k].as_u64()).unwrap_or(0);
    let native = match num("max_position_embeddings") {
        0 => UNKNOWN_NATIVE,
        n => n as usize,
    };
    let layers = num("num_hidden_layers");
    if layers == 0 {
        return Some(Shape {
            native,
            kv_bytes_per_token: 0,
        });
    }
    let heads = num("num_attention_heads").max(1);
    let kv_heads = match num("num_key_value_heads") {
        0 => heads,
        n => n,
    };
    let head_dim = match num("head_dim") {
        0 => (num("hidden_size") / heads).max(1),
        n => n,
    };
    // Hybrid models (linear attention / SSM layers): only full-attention layers grow with the
    // context.
    let attn_layers = match t["layer_types"].as_array() {
        Some(types) if !types.is_empty() => types
            .iter()
            .filter(|l| {
                !l.as_str()
                    .is_some_and(|s| s.contains("linear") || s.contains("mamba"))
            })
            .count() as u64,
        _ => match num("full_attention_interval") {
            n if n > 1 => layers.div_ceil(n),
            _ => layers,
        },
    };
    Some(Shape {
        native,
        kv_bytes_per_token: kv_bytes(attn_layers.max(1), kv_heads, head_dim, head_dim),
    })
}

/// The largest window (tokens) for a model of `shape` whose KV cache may use `kv_memory` bytes.
/// Rounded down to a multiple of 1024, never below [`MIN_WINDOW`] (unless the model was trained
/// for less) and never past what the model was trained for.
pub fn fit(shape: Shape, kv_memory: u64) -> usize {
    let by_memory = match shape.kv_bytes_per_token {
        0 => shape.native,
        b => (kv_memory / b).min(usize::MAX as u64) as usize,
    };
    let floor = MIN_WINDOW.min(shape.native);
    (by_memory.min(shape.native) / 1024 * 1024).max(floor)
}

/// Memory the KV cache may take in system RAM next to `weights` bytes of weights: what's left
/// after the weights and a reserve for Windows and other programs (a fifth of RAM, at least 4 GB).
pub fn ram_for_kv(total_ram: u64, weights: u64) -> u64 {
    let reserve = (total_ram / 5).max(4_000_000_000);
    total_ram.saturating_sub(weights).saturating_sub(reserve)
}

/// Memory the KV cache may take on a GPU with `total` bytes, `free` of them free before the model
/// loads (Windows, the desktop and other apps hold the rest), next to `weights` bytes of model
/// files: what's left after the weights, llama.cpp's compute buffers and a margin (1 GB). Going
/// past free memory doesn't fail on Windows: the driver moves the overflow to shared system
/// memory, and the model runs at a tenth of its speed (52 → 7 tok/s on an 8 GB card).
pub fn vram_for_kv(total: u64, free: u64, weights: u64) -> u64 {
    free.min(total - total / 20)
        .saturating_sub(weights)
        .saturating_sub(1_000_000_000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_config_counts_only_full_attention() {
        let dir = std::env::temp_dir().join(format!("rustai-ctx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let types: Vec<&str> = (0..64)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let cfg = serde_json::json!({
            "text_config": {
                "num_hidden_layers": 64, "num_key_value_heads": 4, "num_attention_heads": 24,
                "head_dim": 256, "hidden_size": 5120, "max_position_embeddings": 262144,
                "layer_types": types,
            }
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let s = config_shape(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(s.native, 262144);
        // 16 attention layers × 4 KV heads × (256 + 256) × 2 bytes
        assert_eq!(s.kv_bytes_per_token, 16 * 4 * 512 * 2);
    }

    #[test]
    fn fit_respects_native_memory_and_floor() {
        let s = Shape {
            native: 40960,
            kv_bytes_per_token: 100_000,
        };
        assert_eq!(fit(s, 100_000 * 20_000), 19456);
        assert_eq!(fit(s, u64::MAX), 40960);
        assert_eq!(fit(s, 0), MIN_WINDOW);
        let small = Shape {
            native: 2048,
            kv_bytes_per_token: 1,
        };
        assert_eq!(fit(small, 0), 2048);
    }

    #[test]
    fn reserves() {
        assert_eq!(ram_for_kv(32_000_000_000, 16_000_000_000), 9_600_000_000);
        assert_eq!(vram_for_kv(8_000_000_000, 8_000_000_000, 10_000_000_000), 0);
        // An 8 GB card with 7.3 GB free and 5.7 GB of weights: what's free counts, not the size.
        let mib = 1u64 << 20;
        assert_eq!(
            vram_for_kv(8151 * mib, 6990 * mib, 5_700_000_000),
            6990 * mib - 5_700_000_000 - 1_000_000_000
        );
    }
}
