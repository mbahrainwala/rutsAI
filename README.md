# rustAI

rustAI is a personal AI assistant written in Rust. It runs open-weight Hugging Face language models
locally, through OpenVINO GenAI, on the parts of an Intel Core Ultra chip that share system memory:

- **NPU** (Intel AI Boost): the default, for dense text models up to about 8B parameters
- **CPU**: for Mixture-of-Experts, hybrid-attention and vision-language models, and anything too big
  for the NPU that still fits in RAM
- **Integrated GPU** (Intel Graphics): the same kinds of models, if they fit in about half of RAM

All three use the same DRAM, so weights and the KV cache never cross PCIe. **A discrete GPU (such as
an NVIDIA RTX) is never used.** OpenVINO can see it, but rustAI identifies it and excludes it.

**Features**

- **Terminal chat** with saved conversations and personas (system prompts)
- **OpenAI-compatible API**: `/v1/chat/completions` (streaming and non-streaming) and `/v1/models`
- **Web UI** at `http://127.0.0.1:11500`
- **`rustai pull <hf-repo>`** checks which device a Hugging Face model can run on and whether it fits
  in memory, then downloads it and converts it to INT4 for that device
- **`rai`**, a separate lightweight client. It connects to a rustAI server on this machine or anywhere
  on your network, and can chat, ask questions, manage models remotely and switch between servers.

There are two programs:

| Binary | Runs on | Purpose |
|---|---|---|
| `rustai` | The Windows machine with the NPU | Server (`rustai serve`) plus local admin and chat |
| `rai` | Any machine (Windows, Linux, macOS) | Client for a `rustai serve` instance, local or remote |

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Getting a model](#3-getting-a-model), including [devices](#36-devices-npu-cpu-igpu) and [images](#37-vision-language-models-and-images)
4. [Chatting in the terminal](#4-chatting-in-the-terminal)
5. [Web UI and API server](#5-web-ui-and-api-server), including [remote access and API keys](#54-remote-access-and-api-keys)
   - [5b. The `rai` client (local or remote)](#5b-the-rai-client-local-or-remote)
   - [5c. Built-in tools](#5c-built-in-tools)
   - [5d. Running as a Windows service](#5d-running-as-a-windows-service) ([step by step](#installing-the-service-step-by-step))
6. [Personas](#6-personas)
7. [Managing models](#7-managing-models)
8. [Configuration](#8-configuration)
9. [Data locations and uninstalling](#9-data-locations-and-uninstalling)
10. [Troubleshooting](#10-troubleshooting)
11. [How it works](#11-how-it-works)
12. [Development](#12-development)

---

## 1. Requirements

| Requirement | Notes |
|---|---|
| **Windows 11** on an **Intel Core Ultra** CPU with an NPU | Developed on a Core Ultra 9 275HX (NPU 3720). Lunar Lake and Arrow Lake NPUs work too. |
| **Intel NPU driver** | Device Manager must show **Intel(R) AI Boost** under *Neural processors*. Get the latest driver from Intel or your laptop maker. |
| **Rust 1.88 or newer** | Install from <https://rustup.rs>. Check with `rustc --version`. |
| **Visual Studio Build Tools** (C++ workload) | Rust's MSVC toolchain needs these. rustup offers to install them. |
| **Python 3.10 or newer** on `PATH` | Used **only** to convert models; inference needs no Python. Not needed if you only use pre-converted OpenVINO models. |
| **Disk space** | About 1 GB for the runtime, about 3 GB for the conversion tools, plus about 0.6 GB per 1B model parameters. Conversion temporarily needs room for the original download as well. |
| **CPU** | Minimum: a **64-bit CPU with 4 cores**. rustAI leaves two cores free for your other work, so more cores mean faster CPU models (see `cpu_threads` in [Configuration](#8-configuration)). |
| **RAM** | Minimum **4 GB**, enough for small models (about 0.5–1.5B parameters). 16 GB for 7–9B models; 32 GB recommended for larger models or several apps at once. |

---

## 2. Installation

### 2.1 Build

```powershell
git clone <this repo> rustAI     # or use the existing folder
cd rustAI
.\build.ps1                      # builds debug AND release of both binaries
```

`build.ps1` builds the whole workspace twice, in the debug and release profiles, and lists the results:

```
target\debug\rustai.exe     target\release\rustai.exe
target\debug\rai.exe        target\release\rai.exe
target\debug\rustaiWinservice.exe   target\release\rustaiWinservice.exe
```

| Command | Effect |
|---|---|
| `.\build.ps1` | Debug and release builds |
| `.\build.ps1 -Test` | Unit tests and clippy (warnings count as errors) first, then both builds |
| `.\build.ps1 -Clean` | `cargo clean` first |
| `./build.sh [--test]` | Same, for Linux/macOS (useful for building `rai` there) |

To build a single profile directly, use `cargo build --workspace` or `cargo build --workspace --release`.

To run `rustai` and `rai` from anywhere, either add the release folder to your `PATH`:

```powershell
# current session only
$env:PATH += ";$PWD\target\release"

# permanently (for your user)
[Environment]::SetEnvironmentVariable("PATH", $env:PATH + ";$PWD\target\release", "User")
```

or install them with `cargo install --path crates/rustai` and `cargo install --path crates/rai`, which put
the binaries in `%USERPROFILE%\.cargo\bin`.

### 2.2 Set up the runtime and converter

```powershell
rustai setup
```

This does three things:

1. Downloads the **OpenVINO GenAI 2026.5.1** runtime (about 260 MB) into `%LOCALAPPDATA%\rustAI\runtime`.
2. Creates a private Python venv in `%LOCALAPPDATA%\rustAI\venv`. It installs `optimum-intel`, `nncf`,
   CPU-only `torch` and the matching `openvino-tokenizers`, which takes a few minutes.
3. Runs `rustai doctor`.

Options:

| Flag | Effect |
|---|---|
| `--archive <path.zip>` | Use an `openvino_genai_windows_2026.5.1.0_x86_64.zip` you already downloaded |
| `--skip-venv` | Don't create the Python venv. You can then only pull pre-converted `OpenVINO/*` repos. |

Running `rustai setup` again is safe: finished steps are skipped, and an older runtime is upgraded.

### 2.3 Verify

```powershell
rustai doctor
```

Expected output:

```
rustAI home:     C:\Users\<you>\AppData\Local\rustAI
✓ Runtime:       OpenVINO GenAI 2026.5.1-...
  Devices:       CPU, GPU.0, GPU.1, NPU
✓ NPU:           Intel(R) AI Boost (arch 3720, driver ...)
✓ Converter:     C:\Users\<you>\AppData\Local\rustAI\venv
```

If **NPU** is missing from the device list, see [Troubleshooting](#10-troubleshooting).

---

## 3. Getting a model

```powershell
rustai pull <huggingface-repo-id>
```

`pull` works like this:

1. Reads the repo's `config.json`, before downloading any weights. It classifies the model (dense
   text, Mixture-of-Experts, hybrid or vision-language), picks a device, and checks the estimated
   INT4 size against the device and your RAM (see [3.6](#36-devices-npu-cpu-igpu)).
2. Downloads the files.
3. Converts the model to OpenVINO **INT4**: symmetric channel-wise for the NPU, group-wise for the
   CPU or iGPU. Conversion runs on the CPU and takes about 1–2 minutes per billion parameters.
   Repos already in OpenVINO format skip this step.
4. Registers the model with its device. The first model you pull becomes the default.

### Recommended models

| Model | Command | Notes |
|---|---|---|
| Qwen2.5 1.5B Instruct | `rustai pull Qwen/Qwen2.5-1.5B-Instruct` | Small and fast (~21 tok/s on NPU 3720). Good for testing. |
| Phi-3.5 mini (3.8B) | `rustai pull OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov` | Pre-converted, no conversion step. Good quality for its size. |
| Mistral 7B Instruct v0.3 | `rustai pull OpenVINO/Mistral-7B-Instruct-v0.3-int4-cw-ov` | Pre-converted |
| Qwen3 8B | `rustai pull OpenVINO/Qwen3-8B-int4-cw-ov` | Pre-converted. About the largest model that runs well on this NPU. |
| Llama 3.2 3B Instruct | `rustai pull meta-llama/Llama-3.2-3B-Instruct` | Gated: needs `HF_TOKEN` (see below) |

Pre-converted repos with names ending in **`-int4-cw-ov`** ("channel-wise") are built for the NPU.
Other `OpenVINO/*-int4-ov` repos use group quantization, which may compile slowly or fail on the NPU.
For those, pull the original model so rustAI converts it itself.

### `pull` options

| Flag | Effect |
|---|---|
| `--default` | Make this the default model |
| `--force` | Try even if the architecture isn't on rustAI's tested list |
| `--trust-remote-code` | Allow the repo's own Python modeling code during conversion. Use only for repos you trust. |
| `--keep-source` | Keep the original download (in `sources\`) after conversion |

### Which architectures work

Supported: Llama, Mistral, Qwen2/2.5/3, Phi/Phi-3/Phi-4, Gemma/Gemma2, Granite, MiniCPM, GLM/ChatGLM,
InternLM2, Baichuan, OLMo, Falcon, StableLM, StarCoder2, Cohere, EXAONE and others.
DeepSeek-R1 *distills* use Qwen or Llama architectures, so they work too.

Mixture-of-Experts, hybrid and vision-language models are supported on the CPU or iGPU (see
[3.6](#36-devices-npu-cpu-igpu)).

Refused, with an explanation: speech models, and encoder or seq2seq models (BERT, T5 and similar).

**Size:**

- **NPU:** about 8B parameters at INT4 is the practical ceiling on an NPU 3720.
- **CPU:** whatever fits in about 85% of RAM.
- **iGPU:** about half of RAM.
- **Checks:** `pull` estimates the INT4 size before downloading and refuses a model that won't fit.

### 3.5 Big models: use the pre-converted OpenVINO version

Converting a model loads the **whole original checkpoint into RAM**. A 27B model in bf16 needs about
56 GB, more than this laptop has. When that's the case, `pull` stops *before downloading* and names
a pre-converted INT4 repo if one exists:

```
rai pull Qwen/Qwen3.8-27B
error: converting Qwen/Qwen3.8-27B needs ~56 GB of RAM to load the original 56 GB checkpoint, but this
machine has 34 GB. A pre-converted INT4 version exists — pull that instead:
  rustai pull OpenVINO/Qwen3.8-27B-int4-ov   (or: rai pull OpenVINO/Qwen3.8-27B-int4-ov)
```

#### Example: Qwen3.8-27B

```powershell
rai pull OpenVINO/Qwen3.8-27B-int4-ov --default
rai chat
```

- **What it is:** a dense 27B vision-language model with hybrid attention. It runs on the **CPU**
  (it can't use the NPU, and at 15.9 GB it's too big for the iGPU).
- **Memory:** it needs about 16 GB of **free** RAM. Close other large apps before the first message.
  Loading it takes a minute or two.
- **Speed:** expect roughly **3–5 tokens/sec**, because each token reads about 15 GB of weights from
  memory. Small and Mixture-of-Experts models are much faster.
- **Images:** it accepts images too (see [3.7](#37-vision-language-models-and-images)).

### 3.6 Devices: NPU, CPU, iGPU

`pull` picks a device automatically:

| Model | Default device | Why |
|---|---|---|
| Dense text model, up to ~8B | `npu` | Fast and efficient. Converted to INT4 symmetric channel-wise, the NPU layout. |
| Mixture-of-Experts (Qwen3-MoE, Mixtral, gpt-oss, DeepSeek-V2/V3, …) | `cpu` | The NPU pipeline doesn't support MoE. MoE suits the CPU well, because only the active experts are read for each token. |
| Hybrid/SSM (Mamba, Qwen3-Next, LFM2, …) | `cpu` | Not supported by the NPU pipeline |
| Vision-language (Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.8, Gemma 3/4, InternVL, Phi-4-MM, …) | `cpu` | Runs through OpenVINO's VLM pipeline |
| Dense text model larger than ~8B | `cpu` (use `--device cpu`) | Too big for the NPU |

Override the choice at pull time with `--device npu|cpu|igpu`, or move an installed model later:

```powershell
rustai device qwen3.5-0.8b-int4-ov igpu     # on the server machine
rai device qwen3.5-0.8b-int4-ov igpu        # from anywhere
```

A running server picks up the change on the model's next use. Notes:

- **Too-big checks:** `pull` and `device` refuse combinations that won't work, such as an MoE or
  vision model on the NPU, more than ~6 GB on the NPU, or more than about half of RAM on the iGPU.
  `--force` overrides them.
- **Quantization depends on the device:** models are quantized for the device chosen at pull time.
  Moving a CPU-converted model to the NPU works, but may be slow; re-pull with `--device npu` instead.
- **Checking devices:** `rustai doctor` and `rai status` show the NPU, the iGPU, RAM, and which
  devices are never used.

### 3.7 Vision-language models and images

Vision models answer text-only questions like any other model, and also accept images:

```powershell
rai ask -m qwen3.5-0.8b-int4-ov -i photo.jpg "What is in this picture?"
rustai ask -m qwen3.5-0.8b-int4-ov -i chart.png -i table.png "Compare these two"
```

**Through the OpenAI API**, send `image_url` parts with **base64 `data:` URLs**. The server never
downloads remote URLs.

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
  {"type": "text", "text": "Describe this"}
]}
```

**Limits:**

- **Formats:** PNG, JPEG, WebP, GIF or BMP, up to 20 MB each. Images larger than 1280 px on their
  longest side are scaled down, because larger images produce many more vision tokens and run much
  slower on the CPU.
- **Which images count:** only images in the **latest** user message are used.
- **Web UI and chat:** the web UI and `chat` are text-only for now.
- **Text-only models** reject images with a clear error.

A quick, small model for trying images: `rai pull OpenVINO/Qwen3.5-0.8B-int4-ov`.

### Gated models (Llama, Gemma, …)

1. Open the model page on huggingface.co while logged in and accept the license.
2. Create a token at <https://huggingface.co/settings/tokens> (read access is enough).
3. Set it before pulling:

```powershell
$env:HF_TOKEN = "hf_..."
rustai pull meta-llama/Llama-3.2-3B-Instruct
```

The token is sent only to huggingface.co.

---

## 4. Chatting in the terminal

```powershell
rustai chat                          # new conversation with the default model and persona
rustai chat -m qwen3-8b-int4-cw-ov   # pick a model
rustai chat -p coder                 # pick a persona
rustai chat -r 71b55597              # resume a saved conversation (id or prefix from /history)
```

The **first time** you load a model, the NPU compiles it, which takes about 1 minute for small
models and several minutes for 8B ones. The compiled result is cached, so later loads take seconds.

Answers stream as they are generated. After each answer a stats line shows prompt and generated
token counts, tokens per second, and time to the first token.

### In-chat commands

| Command | Action |
|---|---|
| `/help` | List commands |
| `/new` | Start a new conversation (same model and persona) |
| `/history` | List the 20 most recent conversations |
| `/resume <id>` | Switch to a saved conversation |
| `/persona` | List personas (`*` marks the current one) |
| `/persona <name>` | Switch this conversation's persona |
| `/model` | List installed models |
| `/model <id>` | Switch this conversation's model (the new model loads on your next message) |
| `/regen` | Regenerate the last answer |
| `/exit` | Quit (Ctrl-D also works) |
| **Ctrl-C** | Stop the answer being generated; the partial answer is kept |

Every conversation is saved automatically.

### One-shot questions

```powershell
rustai ask "Explain the borrow checker in two sentences"
rustai ask -p concise -m phi-3.5-mini-instruct-int4-cw-ov "What is 17 * 23?"
```

`ask` doesn't save anything.

---

## 5. Web UI and API server

```powershell
rustai serve                    # http://127.0.0.1:11500
rustai serve --port 8080
rustai serve --host 0.0.0.0     # reachable from other machines (set an API key first, see 5.4)
```

Stop it with Ctrl-C. The server loads the model on the first request, and only one generation runs
at a time; other requests queue.

### 5.1 Web UI

Open **http://127.0.0.1:11500** in a browser.

- **Left sidebar:** conversations. **+ New chat** starts one. Hover a chat and click its 🗑 to
  delete it. **Delete all chats** at the bottom removes every saved chat.
- **Header:** edit the title, and choose the model and persona for the current conversation. 🗑 deletes it.
- **Deleting asks twice:** the first click turns the button red ("Delete?"); click again within 4
  seconds to delete. Deleted chats can't be recovered, in the web UI, `rai` or `rustai chat`.
- **Composer:** **Enter** sends, **Shift+Enter** adds a new line. **Stop** cancels an answer; the
  partial reply is saved. **↻** regenerates the last answer.
- **Status line:** model loading progress, tokens/sec and time to first token.

Conversations are shared with the terminal: anything started in `rustai chat` appears in the web UI
too, and the reverse.

### 5.2 OpenAI-compatible API

Base URL: `http://127.0.0.1:11500/v1`. Any API key is accepted and ignored.

**List models**

```bash
curl http://127.0.0.1:11500/v1/models
```

**Chat completion**

```bash
curl http://127.0.0.1:11500/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen2.5-1.5b-instruct",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ]
}'
```

**Streaming:** add `"stream": true`. You receive Server-Sent Events with `chat.completion.chunk`
objects, ending in `data: [DONE]`. The last chunk carries `usage`.

**Supported request fields:**

- `model`: optional; uses the default model if omitted
- `messages`: roles `system`, `developer`, `user`, `assistant`; text content or an array of text parts
- `stream`
- `max_tokens` / `max_completion_tokens`
- `temperature` (0 means greedy)
- `top_p`, `top_k`
- `stop` (string or array)
- `seed`
- `frequency_penalty` (mapped to a repetition penalty)

The API is stateless: it doesn't save conversations and doesn't apply a persona. Send your own
system message.

**Python (official `openai` package)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11500/v1", api_key="unused")
stream = client.chat.completions.create(
    model="qwen2.5-1.5b-instruct",
    messages=[{"role": "user", "content": "Write a haiku about Rust."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

**Other tools:** any app that accepts a custom OpenAI endpoint works. Examples include VS Code
extensions such as Continue, Open WebUI and LibreChat. Set the base URL to
`http://127.0.0.1:11500/v1` and the model to an id from `rustai list`.

### 5.3 Web UI REST API

The bundled UI uses these routes. You can script against them too.

| Method and path | Purpose |
|---|---|
| `GET /api/state` | Installed models, personas, defaults |
| `GET /api/conversations` | List conversations |
| `POST /api/conversations` `{model?, persona?}` | Create a conversation |
| `GET /api/conversations/{id}` | Conversation plus messages |
| `PATCH /api/conversations/{id}` `{title?, model?, persona?}` | Update |
| `DELETE /api/conversations/{id}` | Delete |
| `POST /api/conversations/{id}/messages` `{content}` or `{regenerate: true}` | Send a message. Returns an SSE stream of `{"type":"status"\|"token"\|"done"\|"error"}` events. The reply is saved automatically. |
| `GET /api/personas` | List personas |
| `PUT /api/personas/{name}` `{system_prompt}` | Create or update a persona |
| `DELETE /api/personas/{name}` | Delete a persona |

### 5.4 Remote access and API keys

By default the server listens on `127.0.0.1` only. To use it from other machines:

1. **Create an API key** on the server machine:

   ```powershell
   rustai api-key             # prints the key, creating one if none exists (saved in config.toml)
   rustai api-key --rotate    # replace it
   rustai api-key --clear     # remove it (open access again)
   ```

   Once a key is set, every `/v1/*` and `/api/*` request must send `Authorization: Bearer <key>`
   (or `X-API-Key: <key>`). The environment variable `RUSTAI_API_KEY` overrides the config file.

2. **Listen on the network.** Set `host = "0.0.0.0"` under `[server]` in `config.toml`, or run
   `rustai serve --host 0.0.0.0`. If you bind to a non-local address without a key, the server
   prints a warning.

3. **Allow the port through Windows Firewall.** Run this once, as Administrator:

   ```powershell
   New-NetFirewallRule -DisplayName "rustAI" -Direction Inbound -Protocol TCP -LocalPort 11500 -Action Allow -Profile Private
   ```

4. **Connect** from another machine with `rai server add home <server-ip> --key <key>`
   (see [5b](#5b-the-rai-client-local-or-remote)). Other OpenAI clients use the key as their API key.

**Notes:**

- **The web UI asks for the key** the first time it gets a 401 and remembers it in that browser.
- **Traffic is plain HTTP.** For use over the internet, put the server behind a VPN (such as Tailscale
  or WireGuard) or behind a TLS reverse proxy (such as Caddy or nginx). `rai` accepts `https://` URLs.

---

## 5b. The `rai` client (local or remote)

`rai` is a small, separate program that talks to a running `rustai serve` over HTTP. It has no
OpenVINO or NPU dependency, so it builds and runs on any OS. Conversations, personas and models all
live on the server, so a chat started from your laptop shows up in the server's web UI too.

### Connecting to servers

`rai` keeps named **server profiles**. With no profile it uses `http://127.0.0.1:11500`.

```powershell
rai server add home 192.168.1.20 --key rai_xxxxxxxx    # host, host:port or full URL; port defaults to 11500
rai server add work https://ai.example.com --key ... --model qwen3-8b-int4-cw-ov --persona coder
rai server list                                        # * marks the current profile
rai server use work                                    # switch the current profile
rai server show                                        # resolved server + config file path
rai server rm work
```

`server add` checks the connection right away and makes the new profile current (unless you pass
`--no-use`). A profile can also pin a `--model` and `--persona` to use on that server.

To pick a server for a single command:

```powershell
rai -s home status                 # profile name
rai -s 10.0.0.7:11500 models       # or an address
$env:RAI_SERVER = "home"           # or the environment (RAI_API_KEY overrides the key)
```

The client config lives in `%APPDATA%\rustAI\rai.toml` on Windows, `~/.config/rustai/rai.toml` on
Linux, and `~/Library/Application Support/rustAI/rai.toml` on macOS. `RAI_CONFIG` overrides the path.

### Commands

| Command | What it does |
|---|---|
| `rai status` | Server version, runtime, NPU, default and loaded model, converter |
| `rai models` | Models on the server (`*` marks the default, `●` the model loaded on the NPU) |
| `rai pull <repo> [--device npu\|cpu\|igpu] [--force] [--trust-remote-code] [--keep-source] [--default]` | Download and convert a model **on the server**, streaming its progress to you. Only one pull runs at a time, and it keeps going if you disconnect. |
| `rai device <id> <npu\|cpu\|igpu> [--force]` | Move a model to another device on the server |
| `rai rm <id>` | Unload (if needed) and delete a model on the server |
| `rai default <id>` | Set the server's default model |
| `rai chat [-m model] [-p persona] [-r id]` | Interactive chat, saved on the server. Same `/commands` as `rustai chat`, plus `/status`. Ctrl-C stops an answer. |
| `rai ask "question" [-m] [-p] [-t temp] [--max-tokens N] [-i image]… [-f file]… [--no-tools]` | One-shot answer, not saved. `-i` attaches images (vision models); `-f` attaches documents for the tools to read (PDF, Word, Excel, PowerPoint, text, images); `--no-tools` answers without tools. Tool calls are shown as dim `⚙ name(args)` / `✓` lines. |
| `rai history [-n 20]` | List saved conversations |
| `rai show <id>` | Print a conversation (an id prefix works) |
| `rai delete <id>` | Delete a conversation |
| `rai persona list` / `set <name> <prompt…>` / `rm <name>` | Manage personas on the server |

`rai ask` reads from stdin when input is piped, so it works in pipelines:

```powershell
Get-Content error.log | rai ask -p coder "What is causing this error?"
git diff | rai ask "Write a commit message for this change"
```

```powershell
rai ask -f .\invoice.pdf "What is the total and the due date?"
rai ask -f .\budget.xlsx "Which category grew most?"
```

---

## 5c. Built-in tools

rustAI gives its models about 170 tools so they can hand off work they are bad at: exact maths,
looking things up, and reading or writing files. They were ported from the earlier Java MCP server.
The tools run inside the server; nothing extra needs installing.

| Group | Examples |
|---|---|
| Maths and science | `calculate`, equation solvers, calculus, statistics, probability, geometry, physics, chemistry (`molar_mass`…), biology, astronomy, aerospace |
| Everyday | dates and time zones, `convert_units`, finance (loans, NPV, tax…), health (BMI…), colours, number bases, hashing, UUIDs, passwords |
| Data and text | regex, JSON/YAML/CSV, text diff and statistics, HTML→Markdown, SQL formatting, Excel formulas, token counting, chunking, test data |
| Web (needs `network`) | `web_search`, `fetch_webpage`, `web_research`, `wikipedia_lookup`, `define_word`, `http_request`, stock quotes and portfolio analysis |
| Files and documents | `list_directory`, `read_text_file`, `pdf_to_text`, `pdf_metadata`, `doc_to_text` (.docx .doc .odt .pptx .rtf), `doc_create`, `doc_edit`, `excel_to_text`, `excel_create`, `excel_edit`, `image_to_text` |

**How it works.** Sending all 170 definitions with every message would cost tens of thousands of
prompt tokens, so each message gets the few most relevant tools (`max_tools`), chosen by keyword
relevance. The model can ask for others with `find_tools`. A turn can run several tool rounds
(`max_rounds`) before the final answer. The web UI, `rai` and `rustai chat` show each call and its
result.

**PDFs and scans.** `pdf_to_text` uses PDFium, downloaded once (about 5 MB) into the data folder on
first use. Pages without a text layer (scans, photographed documents) are rendered and run through
OCR: on Windows the built-in Windows OCR engine (no download), on macOS/Linux the `tesseract` command
(`brew install tesseract` / `sudo apt install tesseract-ocr`).

**Choosing a model.** Tool use needs a model that is good at function calling.
`OpenVINO/Qwen3.5-9B-int4-ov` (6.3 GB, CPU) is tested and uses the tools reliably, and other
Qwen3-family and 7B+ instruct models do well too. Very small models (about 1–2B, e.g.
Qwen2.5-1.5B) usually ignore the tools and answer from memory, often wrongly.

**Reasoning.** Models that think before answering (Qwen3.5, Qwen3.8…) show their reasoning
separately from the answer: dimmed in `rustai chat` and `rai`, and folded under "Reasoning" in
the web UI. API clients get it as a `<think>…</think>` block at the start of the content.

**Security.** Tools work under the server's policy, not the model's wishes:

- File tools read only inside `read_dirs` (default: your Documents, Downloads and Desktop) plus files
  attached to the request. Secrets (`.ssh`, `.env`, key files…) and rustAI's own data are always
  refused.
- Files are created or edited only inside `write_dir` (default: `Documents\rustAI`). To edit a file
  elsewhere, the tool saves the edited copy there.
- Requests from other machines can't touch the server's files unless `remote_file_access = true`;
  they can still attach files.
- Web tools can't reach localhost or private network addresses (checked after DNS and on every
  redirect) unless `allow_private_network = true`. Set `network = false` to turn internet access off.
- `rai ask --no-tools`, or `"tool_choice": "none"` in the OpenAI API, turns tools off for one request.
  `enabled = false` turns them off for the whole server.

---

## 5d. Running as a Windows service

`rustaiWinservice.exe` runs the server (`rustai serve`) as a Windows service. It starts at boot,
before anyone signs in, and is restarted automatically if it crashes.

### Installing the service, step by step

**1. Build and set up rustAI as yourself** (normal terminal), if you haven't already:

```powershell
.\build.ps1                              # builds rustai.exe, rai.exe and rustaiWinservice.exe
.\target\release\rustai.exe setup
.\target\release\rustai.exe pull OpenVINO/Qwen3.5-9B-int4-ov   # or any model; see section 3
.\target\release\rustai.exe serve      # optional: check it works, then press Ctrl-C
```

**2. Copy the programs to a permanent folder.** The service runs them from where they were
installed. Don't install from `target\release`: while the service runs, its files are locked and the
next build would fail. In an **administrator** PowerShell (right-click *Windows PowerShell* →
*Run as administrator*), from the rustAI folder:

```powershell
New-Item -ItemType Directory -Force "C:\Program Files\rustAI" | Out-Null
Copy-Item .\target\release\rustai.exe, .\target\release\rustaiWinservice.exe "C:\Program Files\rustAI\"
cd "C:\Program Files\rustAI"
```

`rustai.exe` and `rustaiWinservice.exe` must be in the same folder (or pass `--rustai <path>`).

**3. Install and start the service** in the same administrator terminal:

```powershell
.\rustaiWinservice.exe install --home "$env:LOCALAPPDATA\rustAI"
```

`$env:LOCALAPPDATA` expands to *your* folder, so the service uses your models, settings and chats.
Add `--models D:\AI\models` if you use `RUSTAI_MODELS`. Add `--port`/`--host` to override
`config.toml`. All options are listed below. It prints where everything is, then:
`Service is running.`

**4. Check it works:**

```powershell
.\rustaiWinservice.exe status           # should say: Running
Get-Service rustaiWinservice             # or look for "rustAI server" in services.msc
Start-Process http://127.0.0.1:11500     # the web UI (use your port if you changed it)
Get-Content "$env:LOCALAPPDATA\rustAI\logs\service.log" -Tail 20
```

The first chat after a start loads the model, which can take a while; later ones are fast.

**5. (Optional) Reach it from other computers:** install with `--host 0.0.0.0`, set an API key
(`rustai api-key`, see [5.4](#54-remote-access-and-api-keys)), restart the service, and allow the
port through the firewall:

```powershell
New-NetFirewallRule -DisplayName "rustAI" -Direction Inbound -Protocol TCP -LocalPort 11500 -Action Allow -Profile Private
```

**Updating to a new build:**

```powershell
.\build.ps1                                                   # normal terminal, in the rustAI folder
# then, in an administrator terminal:
cd "C:\Program Files\rustAI"
.\rustaiWinservice.exe stop
Copy-Item D:\path\to\rustAI\target\release\rustai.exe, D:\path\to\rustAI\target\release\rustaiWinservice.exe .
.\rustaiWinservice.exe start
```

Settings changed in `config.toml` take effect after `rustaiWinservice stop` / `start`.

**Removing it:** `.\rustaiWinservice.exe uninstall` (administrator) stops and removes the service.
Your models, settings and chats stay. Then delete `C:\Program Files\rustAI` if you like.

### Service commands

All of these need an administrator terminal except `status`:

```powershell
rustaiWinservice install [options]       # register it (starts at boot) and start it now
rustaiWinservice status                  # Running / Stopped, command line, account, log file
rustaiWinservice stop
rustaiWinservice start
rustaiWinservice uninstall               # stop and remove; models, settings and chats stay
```

You can also start, stop or disable it in *Services* (`services.msc`) as **rustAI server**.

`install` options:

| Option | Default | Meaning |
|---|---|---|
| `--port N` / `--host H` | `[server]` in `config.toml` | Where the server listens. Use `--host 0.0.0.0` (and an API key) for other machines. |
| `--home DIR` | `RUSTAI_HOME`, else your `%LOCALAPPDATA%\rustAI` | Data folder: settings, chats, runtime |
| `--models DIR` | `RUSTAI_MODELS` if set, else `<home>\models` | Models folder |
| `--rustai PATH` | `rustai.exe` next to `rustaiWinservice.exe` | Server program |
| `--account .\me --password …` | LocalSystem | Windows account the service runs as |
| `--no-start` | | Register only |
| `--name NAME` | `rustaiWinservice` | Service name, to install several (e.g. on different ports) |

The folders are fixed when you install. By default the service uses the data folder of the person
who installed it, so it sees the same models, settings and chats as `rustai chat`.

**Logs.** The server's output goes to `<home>\logs\service.log`. It rolls over to
`service.old.log` at 10 MB.

**Things that differ when running as a service:**

- Under the default **LocalSystem** account, "your Documents/Downloads/Desktop" means the system
  account's folders. Set `read_dirs` and `write_dir` under `[tools]` in `config.toml` so the file
  tools use your folders, or install with `--account` to run as you.
- `HF_TOKEN` from your user environment isn't visible to the service. Pull gated models as yourself
  with `rustai pull` (or `rai pull` with a machine-wide `HF_TOKEN`).
- Stopping the service ends any answer in progress. Saved chats are not affected.
- Only one program can use a port. Stop the service before running `rustai serve` by hand on the
  same port, or give one of them another port.

On macOS/Linux, run `rustai serve` under launchd or systemd instead.

---

## 6. Personas

A persona is a named system prompt. Three come built in:

| Name | Behaviour |
|---|---|
| `assistant` (default) | Helpful, concise general assistant |
| `coder` | Expert software engineer; complete, idiomatic code |
| `concise` | Shortest accurate answer |

```powershell
rustai persona list
rustai persona set tutor "You are a patient tutor. Explain step by step and check understanding."
rustai persona rm tutor
```

Set the default persona for new conversations in `config.toml` (`default_persona`).

Some models, such as Gemma, have no system role. For those, rustAI automatically puts the persona
text at the start of the first user message instead.

---

## 7. Managing models

```powershell
rustai list                       # * marks the default; shows size, device (npu/cpu/igpu) and kind (text/moe/vision)
rustai default phi-3.5-mini-instruct-int4-cw-ov
rustai device qwen3.5-0.8b-int4-ov igpu   # move a model to another device
rustai rm qwen2.5-1.5b-instruct   # deletes the model's files
```

`rustai pull` accepts `--device npu|cpu|igpu`, and `rustai ask` accepts `-i <image>` (repeatable)
for vision models.

Model ids are the repo name in lowercase. For example, `Qwen/Qwen2.5-7B-Instruct` becomes
`qwen2.5-7b-instruct`. You can also use the full repo id wherever an id is expected.

---

## 8. Configuration

The settings file is `%LOCALAPPDATA%\rustAI\config.toml`, created with these defaults on first run:

```toml
default_model = "qwen2.5-1.5b-instruct"   # set by `rustai pull` / `rustai default`
default_persona = "assistant"

[npu]
max_prompt_len = 4096       # largest prompt (tokens) the NPU accepts; conversation history is trimmed to fit
min_response_len = 512      # tokens reserved for the answer
generate_hint = "BEST_PERF" # or "FAST_COMPILE" (faster first load, slower generation)

[cpu_igpu]
max_prompt_len = 8192       # conversation-history budget for CPU/iGPU models (no static window; bigger = more KV-cache RAM)
cpu_threads = 0             # CPU inference threads; 0 = all logical cores but two (left free for you)

[generation]
max_new_tokens = 1024
temperature = 0.7           # 0 = greedy / deterministic
top_p = 0.9
top_k = 40
repetition_penalty = 1.05

[server]
host = "127.0.0.1"          # "0.0.0.0" to accept connections from other machines
port = 11500
api_key = "rai_..."         # optional; set with `rustai api-key`. Required by /v1 and /api when present.

[tools]                     # see "5c. Built-in tools"
enabled = true
max_tools = 6               # tool definitions sent per message (~60–150 prompt tokens each)
max_rounds = 8              # tool rounds per answer
max_result_chars = 6000     # longer tool output is cut before the model sees it
network = true              # web search, fetch, Wikipedia, stocks, HTTP
allow_private_network = false
# read_dirs = ["C:/Users/me/Documents", "D:/Projects"]   # default: Documents, Downloads, Desktop
# write_dir = "C:/Users/me/Documents/rustAI"              # where created/edited files go
remote_file_access = false  # let requests from other machines read/write this machine's files
openai_api = true           # use built-in tools for /v1 requests that don't send their own `tools`
```

**Notes:**

- The NPU compiles models for a fixed prompt size. Changing anything under **`[npu]`** triggers a
  one-time recompile on the next load.
- A larger `max_prompt_len` lets the model remember more conversation, at the cost of NPU memory and
  compile time.
- When a conversation outgrows `max_prompt_len`, the oldest messages are left out of the prompt.
  They are not deleted, and rustAI tells you how many were left out.

**Environment variables**

| Variable | Purpose |
|---|---|
| `RUSTAI_HOME` | Use a different data folder instead of `%LOCALAPPDATA%\rustAI` |
| `RUSTAI_MODELS` | Keep models in another folder (e.g. a bigger drive) instead of `<home>\models` |
| `HF_TOKEN` | Hugging Face token for gated or private repos |
| `RUST_LOG` | Logging level, e.g. `RUST_LOG=info` or `RUST_LOG=rustai=debug` |
| `RUSTAI_API_KEY` | Server API key; overrides `[server] api_key` |
| `RAI_SERVER` / `RAI_API_KEY` / `RAI_CONFIG` | `rai` client: server profile or URL, API key, config file path |

---

## 9. Data locations and uninstalling

Everything lives in `%LOCALAPPDATA%\rustAI`, or in `RUSTAI_HOME` if you set it:

| Path | Contents |
|---|---|
| `runtime\` | OpenVINO GenAI runtime |
| `venv\` | Python conversion tools |
| `models\<id>\` | Converted models (or `RUSTAI_MODELS\<id>\` if set) |
| `models.json` | Model registry |
| `sources\` | Original downloads, kept only with `--keep-source` |
| `npu-cache\` | Compiled NPU blobs; safe to delete, they are rebuilt on the next load |
| `rustai.db` | Conversations, messages, personas (SQLite) |
| `config.toml` | Settings |

**Moving models to another drive.** Set `RUSTAI_MODELS` once (for your user, and pass
`--models` when installing the service):

```powershell
[Environment]::SetEnvironmentVariable("RUSTAI_MODELS", "D:\AI\models", "User")
```

New downloads go to that folder. Models already installed keep working where they are. To move them,
stop rustAI and move each `models\<id>` folder into the new folder; rustAI finds them there by id.
`rustai doctor` shows the models folder in use. `models.json`, settings and chats stay in the data
folder.

The `rai` client stores only its server profiles, in `rai.toml` (see [5b](#5b-the-rai-client-local-or-remote)).

**To uninstall**, run `rustaiWinservice uninstall` if you installed the service, then delete the
`%LOCALAPPDATA%\rustAI` folder (and your `RUSTAI_MODELS` folder, if set) and the `rustAI` source folder. If you
used `cargo install`, also run `cargo uninstall rustai`. Nothing else is changed on the system.

**Backing up** `rustai.db` keeps all your conversations and personas.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `pull`: "converting … needs ~N GB of RAM" | The original checkpoint is too big to convert here. Pull the suggested `OpenVINO/*-int4-ov` repo instead. |
| `pull`: "needs ~N GB of memory but CPU/IGPU … can use ~M GB" | The model won't fit. Pick a smaller model, or use `--device cpu` instead of `igpu`. |
| A big CPU model is very slow, or the whole PC is | It's paging to disk: not enough *free* RAM. Close other apps, or use a smaller model. |
| "model … is text-only; pick a vision-language model" | Only vision models (`rai models` shows `vision`) accept images. |
| The model answers maths or file questions without calling tools | Small models (about 1–2B) rarely use tools. Use a Qwen3-family or 7B+ model. Start the server with `RUST_LOG=rustai=debug` to see which tools were offered. |
| `pdf_to_text`: "could not install PDFium" | It's downloaded on first use, so the server needs internet access once (`[tools] network = true`). Or place `pdfium.dll` in `<data>\pdfium\8179\`. |
| OCR: "no recognizer for your display languages" | Windows → Settings → Time & language → Language → your language → Options → add *Optical character recognition*. |
| Build: "An Application Control policy has blocked this file" (os error 4551) | Windows Smart App Control blocks freshly built programs. Turn it off in Windows Security → App & browser control, or build on another machine. |
| `doctor` shows no **NPU** | Install or update the Intel NPU driver. Check Device Manager → *Neural processors* → *Intel(R) AI Boost*, then reboot. |
| `OpenVINO GenAI runtime not found` | Run `rustai setup`. |
| `doctor` says the runtime isn't the expected version | Run `rustai setup` to upgrade. Runtime 2026.5.0 was about 20x slower on this NPU than 2026.5.1. |
| Very slow generation (~1 tok/s) | Same as above: make sure the runtime is 2026.5.1. Also check the laptop is plugged in and not in battery-saver mode. |
| First message takes minutes | That's the one-time NPU compile. Later loads use `npu-cache\`. For a faster first load, set `generate_hint = "FAST_COMPILE"`. |
| `cannot run on the NPU: ... Mixture-of-Experts / vision-language` | The model type isn't supported on the NPU. Choose a dense text model. |
| `model_type 'x' is not on rustAI's tested list` | Try `rustai pull <repo> --force`. If conversion or loading fails, the model isn't supported. |
| `... is gated or private` | Accept the license on huggingface.co and set `HF_TOKEN`. |
| Conversion asks for custom code | Re-run with `--trust-remote-code`, only for repos you trust. |
| `the message is too long for the NPU prompt window` | Shorten the message, or raise `npu.max_prompt_len` (this triggers a recompile). |
| `loading model on NPU failed` | The model may be too big for the NPU, or not INT4 channel-wise. Try a smaller model or a `*-int4-cw-ov` repo. Deleting `npu-cache\` forces a clean recompile. |
| `rustai.exe`: "Permission denied" / "An Application Control policy has blocked this file" | Windows Smart App Control sometimes blocks freshly built, unsigned executables. Rebuild (`cargo build --release`). If it keeps happening, review the Smart App Control setting in Windows Security. |
| `rai`: "cannot reach the rustAI server" | Make sure `rustai serve` is running on that machine, listening on `0.0.0.0` (not `127.0.0.1`) for remote use, and that the firewall allows the port. |
| `rai`: "missing or invalid API key" | Run `rustai api-key` on the server, then `rai server add <name> <host> --key <key>`. |
| `rai pull`: "another model pull is already running" | Only one pull runs at a time on a server. Wait for it to finish. |
| Port 11500 already in use | `rustai serve --port <other>`, or change `[server] port`. |
| Need more detail | Run with `$env:RUST_LOG = "debug"`. |

To check which device is working, open **Task Manager → Performance** while a reply is being
generated. Depending on the model's device, the **NPU**, **CPU** or **GPU 0 (Intel Graphics)** graph
should be active. The NVIDIA GPU should stay idle.

---

## 11. How it works

```
crates/
  rai/                  Standalone HTTP client (profiles, chat, ask, remote model management)
  openvino-genai-sys/   Bindings to openvino_genai_c.dll and openvino_c.dll, loaded at runtime
                        with libloading (no OpenVINO SDK or libclang needed to build)
  rustai/
    src/main.rs         CLI (clap) and terminal chat (rustyline)
    src/app.rs          Shared state: config, registry, store, engine
    src/device.rs       npu/cpu/igpu, and mapping them to OpenVINO devices (discrete GPUs excluded)
    src/images.rs       Image decoding and downscaling for vision models
    src/engine/         LLM/VLM pipeline wrapper, plus one worker thread that owns it; requests queue up
    src/models/         HF download, architecture classification and memory-fit checks, optimum-cli
                        conversion, models.json
    src/chat/           SQLite store (conversations, personas); prompt-window fitting
    src/server/         axum: OpenAI API, web-UI API (SSE), status and model admin, API-key auth,
                        embedded static files
    src/runtime.rs      setup / doctor, runtime download, conversion venv
    web/                Web UI (plain HTML/CSS/JS, compiled into the binary)
```

- **Devices.** Each model has a device (`npu`, `cpu` or `igpu`) that it always runs on; there is no
  silent fallback. `igpu` is resolved by OpenVINO's `DEVICE_TYPE` = integrated, so a discrete GPU
  can't be selected.
- **Pipelines.** Text models use `LLMPipeline`. Vision-language models use `VLMPipeline`, with images
  passed as `[1, H, W, 3]` u8 tensors.
- **Pipeline.** OpenVINO GenAI's `LLMPipeline` handles the NPU's fixed-shape compilation and the KV
  cache on the device. The compiled model is cached via `CACHE_DIR`.
- **Chat templates.** Each model's own chat template is applied inside OpenVINO
  (`generate_with_history`), so every model family is formatted correctly.
- **Tokenization** runs as two tiny OpenVINO models on the CPU, in the same shared memory. It costs
  very little.
- **Conversion** (`optimum-cli export openvino --weight-format int4 --sym --ratio 1.0 --group-size -1`)
  is the only step that uses Python. It runs in the private venv, offline, against the files that
  were just downloaded.

---

## 12. Development

```powershell
.\build.ps1 -Test                          # tests + clippy + debug and release builds
cargo test --workspace                     # unit tests only (no NPU needed)
cargo run -p rustai -- doctor              # run the server binary without installing
cargo run -p rai -- -s 127.0.0.1 status    # run the client
```

- `RUSTAI_HOME` points a dev build at a separate data folder, so it doesn't touch your real
  conversations.
- To change the runtime version, edit `OV_VERSION`, `OV_VERSION_TXT_PREFIX`, `OV_ARCHIVE_URL` and the
  pinned pip packages in `crates/rustai/src/runtime.rs`, then run `rustai setup`.
- Changes to `web/` are compiled into the binary, so rebuild after editing them.
