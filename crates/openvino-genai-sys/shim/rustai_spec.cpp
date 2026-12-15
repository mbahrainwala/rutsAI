// rustai_spec.dll: a tiny C ABI over the OpenVINO GenAI C++ LLMPipeline with a draft model
// (speculative decoding). The GenAI C API has no way to pass `draft_model`, so rustAI loads this
// shim at runtime when it exists. Built by openvino-genai-sys/build.rs with MSVC against the
// C++ headers and import libraries shipped in the OpenVINO GenAI runtime archive.
//
// Everything crossing the boundary is plain C: strings, PODs and a callback. No C++ object or
// exception ever leaves this file.

#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>
#include <string>

#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/json_container.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/speculative_decoding/perf_metrics.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"

#define RAI_API extern "C" __declspec(dllexport)

// Bump when the ABI below changes; the Rust side refuses a mismatched shim.
#define RAI_SPEC_ABI 2

// rai_spec_create flags
#define RAI_SPEC_VLM 1               // VLMPipeline (vision-language / decomposed models, MTP heads)
#define RAI_SPEC_NO_PREFIX_CACHE 2   // MTP on linear-attention models samples only without it

typedef int (*rai_stream_cb)(const char* text, void* args);  // 0 = continue, non-zero = stop

typedef struct {
    size_t max_new_tokens;
    int do_sample;
    float temperature;
    float top_p;
    size_t top_k;
    float repetition_penalty;  // <= 0: leave the model default
    int has_seed;
    size_t seed;
    size_t num_assistant_tokens;
    const char* const* stop;
    size_t n_stop;
    int no_think;  // pass enable_thinking=false to the chat template
} rai_spec_config;

typedef struct {
    const unsigned char* rgb;  // width * height * 3 bytes, row-major RGB
    size_t width;
    size_t height;
} rai_image;

typedef struct {
    size_t input_tokens;
    size_t output_tokens;
    float ttft_ms;
    float tokens_per_sec;
    size_t accepted_tokens;  // draft tokens the main model accepted
    size_t draft_tokens;     // draft tokens offered for validation
    int stopped;             // the callback asked to stop
} rai_spec_stats;

namespace {

void set_err(char* err, size_t len, const std::string& msg) {
    if (!err || len == 0) return;
    size_t n = msg.size() < len - 1 ? msg.size() : len - 1;
    std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

ov::AnyMap to_map(const char* const* kv, size_t n) {
    ov::AnyMap m;
    for (size_t i = 0; i + 1 < n; i += 2) {
        m[kv[i]] = std::string(kv[i + 1]);
    }
    return m;
}

struct Handle {
    std::unique_ptr<ov::genai::LLMPipeline> llm;
    std::unique_ptr<ov::genai::VLMPipeline> vlm;
};

}  // namespace

RAI_API int rai_spec_abi() { return RAI_SPEC_ABI; }

// Returns an opaque pipeline or null (with the reason in `err`).
RAI_API void* rai_spec_create(const char* main_dir, const char* main_device, const char* draft_dir,
                              const char* draft_device, const char* const* main_props, size_t n_main,
                              const char* const* draft_props, size_t n_draft, int flags,
                              char* err, size_t err_len) {
    try {
        ov::AnyMap props = to_map(main_props, n_main);
        props.insert(ov::genai::draft_model(std::filesystem::u8path(draft_dir), draft_device,
                                            to_map(draft_props, n_draft)));
        if (flags & RAI_SPEC_NO_PREFIX_CACHE) {
            ov::genai::SchedulerConfig sc;
            sc.enable_prefix_caching = false;
            props.insert(ov::genai::scheduler_config(sc));
        }
        auto h = std::make_unique<Handle>();
        if (flags & RAI_SPEC_VLM) {
            h->vlm = std::make_unique<ov::genai::VLMPipeline>(std::filesystem::u8path(main_dir),
                                                              main_device, props);
        } else {
            h->llm = std::make_unique<ov::genai::LLMPipeline>(std::filesystem::u8path(main_dir),
                                                              main_device, props);
        }
        return h.release();
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "unknown C++ exception while creating the speculative pipeline");
    }
    return nullptr;
}

RAI_API void rai_spec_free(void* pipe) { delete static_cast<Handle*>(pipe); }

// Generate a reply for `messages_json` (OpenAI-style message array) rendered with the model's chat
// template; `tools_json` (may be null) is passed to the template as `tools`. Returns 0 on success.
RAI_API int rai_spec_generate(void* handle, const char* messages_json, const char* tools_json,
                              const rai_image* images, size_t n_images, const rai_spec_config* c,
                              rai_stream_cb cb, void* cb_args, rai_spec_stats* out, char* err,
                              size_t err_len) {
    try {
        auto& h = *static_cast<Handle*>(handle);
        if (h.llm && n_images > 0) throw std::runtime_error("this model is text-only and cannot take images");
        ov::genai::GenerationConfig cfg =
            h.vlm ? h.vlm->get_generation_config() : h.llm->get_generation_config();
        cfg.max_new_tokens = c->max_new_tokens;
        cfg.do_sample = c->do_sample != 0;
        if (cfg.do_sample) {
            cfg.temperature = c->temperature;
            cfg.top_p = c->top_p;
            cfg.top_k = c->top_k;
        }
        if (c->repetition_penalty > 0.0f) cfg.repetition_penalty = c->repetition_penalty;
        if (c->has_seed) cfg.rng_seed = c->seed;
        if (c->n_stop > 0) {
            std::set<std::string> stops;
            for (size_t i = 0; i < c->n_stop; ++i) stops.insert(c->stop[i]);
            cfg.stop_strings = stops;
        }
        // End on the tokenizer's EOS too: some exports (Qwen3.5) list only <|endoftext|> in
        // generation_config.json while turns end with <|im_end|>.
        {
            auto tok = h.vlm ? h.vlm->get_tokenizer() : h.llm->get_tokenizer();
            int64_t eos = tok.get_eos_token_id();
            if (eos >= 0) cfg.stop_token_ids.insert(eos);
            if (cfg.eos_token_id >= 0) cfg.stop_token_ids.insert(cfg.eos_token_id);
        }
        cfg.num_assistant_tokens = c->num_assistant_tokens > 0 ? c->num_assistant_tokens : 5;
        cfg.assistant_confidence_threshold = 0.0f;

        ov::genai::ChatHistory history(ov::genai::JsonContainer::from_json_string(messages_json));
        if (tools_json && *tools_json) {
            history.set_tools(ov::genai::JsonContainer::from_json_string(tools_json));
        }
        if (c->no_think) {
            history.set_extra_context(
                ov::genai::JsonContainer::from_json_string("{\"enable_thinking\": false}"));
        }

        int stopped = 0;
        std::function<ov::genai::StreamingStatus(std::string)> streamer =
            [&](std::string chunk) -> ov::genai::StreamingStatus {
            if (cb && cb(chunk.c_str(), cb_args) != 0) {
                stopped = 1;
                return ov::genai::StreamingStatus::STOP;
            }
            return ov::genai::StreamingStatus::RUNNING;
        };
        ov::genai::PerfMetrics m;
        std::shared_ptr<ov::genai::ExtendedPerfMetrics> ext;
        if (h.vlm) {
            std::vector<ov::Tensor> tensors;
            for (size_t i = 0; i < n_images; ++i) {
                tensors.emplace_back(ov::element::u8, ov::Shape{1, images[i].height, images[i].width, 3},
                                     const_cast<unsigned char*>(images[i].rgb));
            }
            auto res = h.vlm->generate(history, tensors, cfg, streamer);
            m = res.perf_metrics;
            ext = res.extended_perf_metrics;
        } else {
            auto res = h.llm->generate(history, cfg, streamer);
            m = res.perf_metrics;
            ext = res.extended_perf_metrics;
        }

        if (out) {
            std::memset(out, 0, sizeof(*out));
            out->input_tokens = m.get_num_input_tokens();
            out->output_tokens = m.get_num_generated_tokens();
            out->ttft_ms = m.get_ttft().mean;
            out->tokens_per_sec = m.get_throughput().mean;
            out->stopped = stopped;
            if (auto sd = std::dynamic_pointer_cast<ov::genai::SDPerModelsPerfMetrics>(
                    ext)) {
                out->accepted_tokens = sd->get_num_accepted_tokens();
                out->draft_tokens = sd->get_num_draft_tokens();
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
    } catch (...) {
        set_err(err, err_len, "unknown C++ exception during speculative generation");
    }
    return 1;
}
