# rustAI

rustAI is a personal AI assistant written in Rust. It runs open-weight Hugging Face language models
locally. On Intel machines it uses OpenVINO GenAI on the parts of an Intel Core Ultra chip that share
system memory:

- **NPU** (Intel AI Boost): the default, for dense text models up to about 8B parameters
- **CPU**: for Mixture-of-Experts, hybrid-attention and vision-language models, and anything too big
  for the NPU that still fits in RAM
- **Integrated GPU** (Intel Graphics): the same kinds of models, if they fit in about half of RAM

All three use the same DRAM, so weights and the KV cache never cross PCIe.

**NVIDIA and AMD GPUs** are used through **llama.cpp** instead, picked automatically:
- **CUDA** on NVIDIA cards
- **ROCm** on AMD cards that ROCm supports on Windows
- **Vulkan** on other AMD cards

Models that fit in the card's memory are pulled in GGUF format and run there. Others still run on
OpenVINO. See [3.9](#39-nvidia-and-amd-gpus-llamacpp).

**Features**

- **Terminal chat** with saved conversations and personas (system prompts)
- **OpenAI-compatible API**: `/v1/chat/completions` (streaming and non-streaming) and `/v1/models`
- **Web UI** at `http://127.0.0.1:11500`
- **`rustai pull <hf-repo>`** checks which device a Hugging Face model can run on and whether it fits
  in memory, then downloads it and converts it to INT4 for that device
- **`rai`**, a separate lightweight client. It connects to a rustAI server on this machine or anywhere
  on your network, and can chat, ask questions, manage models remotely and switch between servers.
- **NVIDIA/AMD GPU support** through llama.cpp (CUDA, ROCm or Vulkan), chosen automatically
- **Speculative decoding** for models of 9B parameters and up: a small draft model (or the model's own
  multi-token-prediction head) proposes tokens that the big model checks in one pass, typically
  doubling generation speed. A matching draft is found and downloaded automatically.
- **Coding agent** (`rustai code` / `rai code`): a Claude Code-style assistant that works on long
  tasks in a folder. It reads and edits files, runs commands, keeps a todo list and asks before
  changing anything.

There are two programs:

| Binary | Runs on | Purpose |
|---|---|---|
| `rustai` | The Windows machine with the NPU | Server (`rustai serve`) plus local admin and chat |
| `rai` | Any machine (Windows, Linux, macOS) | Client for a `rustai serve` instance, local or remote |

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation), including [redistributing as a zip](#24-redistributing-rustai-as-a-zip)
3. [Getting a model](#3-getting-a-model), including [devices](#36-devices-npu-cpu-igpu), [images](#37-vision-language-models-and-images), [speculative decoding](#38-speculative-decoding-for-big-models) and [NVIDIA/AMD GPUs](#39-nvidia-and-amd-gpus-llamacpp)
4. [Chatting in the terminal](#4-chatting-in-the-terminal)
5. [Web UI and API server](#5-web-ui-and-api-server), including [remote access and API keys](#54-remote-access-and-api-keys)
   - [5b. The `rai` client (local or remote)](#5b-the-rai-client-local-or-remote)
   - [5c. Built-in tools](#5c-built-in-tools)
   - [5d. Running as a Windows service](#5d-running-as-a-windows-service) ([step by step](#installing-the-service-step-by-step))
   - [5e. Coding agent](#5e-coding-agent-rustai-code--rai-code)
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
| **NVIDIA or AMD GPU** (optional) | Just the normal graphics driver. rustAI downloads the matching llama.cpp build (CUDA, ROCm or Vulkan) itself. |
| **Windows 11** on an **Intel Core Ultra** CPU with an NPU | Developed on a Core Ultra 9 275HX (NPU 3720). Lunar Lake and Arrow Lake NPUs work too. |
| **Intel NPU driver** | Device Manager must show **Intel(R) AI Boost** under *Neural processors*. Get the latest driver from Intel or your laptop maker. |
| **Rust 1.88 or newer** | Install from <https://rustup.rs>. Check with `rustc --version`. |
| **Visual Studio Build Tools** (C++ workload) | Rust's MSVC toolchain needs these. rustup offers to install them. The same C++ compiler also builds the optional speculative-decoding library (see [3.8](#38-speculative-decoding-for-big-models)). |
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

If the OpenVINO GenAI runtime is installed (`rustai setup`, below) when you build, the build also
compiles **`rustai_spec.dll`**, a small C++ library needed for
[speculative decoding](#38-speculative-decoding-for-big-models), and places it next to `rustai.exe`.
On a first build, run `rustai setup` and then build again to get it. Without it, everything else
works normally, but without speculative decoding. The build prints a `warning:` explaining why
the library was skipped.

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

This does six things:

1. **Checks GPU and NPU drivers.** It looks for Intel, NVIDIA and AMD display adapters and NPUs that
   Windows lists with a problem, without a driver, or on the "Microsoft Basic Display Adapter"
   fallback. It also flags an NVIDIA driver too old for CUDA 12. For each vendor that needs a driver,
   `setup` asks before installing that vendor's driver tool with **winget**:
   - **Intel** (NPU, Intel graphics): Intel Driver & Support Assistant (`Intel.IntelDriverAndSupportAssistant`)
   - **NVIDIA**: the NVIDIA App (`XP8CLZL93F5Z4P`, from the Microsoft Store catalog)
   - **AMD**: no winget package, so `setup` prints AMD's driver page

   The tool then installs the actual drivers. Open it and accept the drivers it offers, then run
   `rustai doctor`. Without winget, or when `setup` isn't run in a terminal, it only prints the
   command or download page. `--no-drivers` skips this step.
2. Installs or updates the **Microsoft Visual C++ runtime** (x64, 14.52 or newer) if it's missing or
   older. OpenVINO, llama.cpp and `rustai_spec.dll` can't load without it. rustAI downloads
   Microsoft's installer from `aka.ms/vc14`, checks that Microsoft signed it, and runs it silently.
   Windows asks once for administrator rights. rustAI's own `.exe` files have the C runtime built
   in, so they start without it.
3. Downloads the **OpenVINO GenAI 2026.5.1** runtime (about 260 MB) into `%LOCALAPPDATA%\rustAI\runtime`.
4. Creates a private Python venv in `%LOCALAPPDATA%\rustAI\venv`. It installs `optimum-intel`, `nncf`,
   CPU-only `torch` and the matching `openvino-tokenizers`, which takes a few minutes.
5. On a PC with an NVIDIA or AMD GPU, downloads the matching **llama.cpp** build (CUDA with its CUDA
   runtime, ROCm or Vulkan). No CUDA toolkit is needed.
6. Runs `rustai doctor`, which also reports missing drivers.

Options:

| Flag | Effect |
|---|---|
| `--archive <path.zip>` | Use an `openvino_genai_windows_2026.5.1.0_x86_64.zip` you already downloaded |
| `--skip-venv` | Don't create the Python venv. You can then only pull pre-converted `OpenVINO/*` repos. |
| `--no-drivers` | Don't check GPU/NPU drivers or offer to install driver tools |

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

### 2.4 Redistributing rustAI as a zip

To give rustAI to someone without having them build it, zip these files from `target\release\`
after a release build (`.\build.ps1`) that includes `rustai_spec.dll`:

| File | Needed? | What it is |
|---|---|---|
| `rustai.exe` | **Required** | Server, CLI, web UI, coding agent. The web UI and tool reference data are built into it. |
| `rustai_spec.dll` | **Required for speculative decoding** on OpenVINO models | Must sit in the same folder as `rustai.exe` (or set `RUSTAI_SPEC_DLL`). Without it, everything else works, but there's no speculative decoding on the NPU/CPU/iGPU. GGUF models on NVIDIA/AMD GPUs don't need it. |
| `rai.exe` | Optional | The lightweight client for local or remote servers ([5b](#5b-the-rai-client-local-or-remote)) |
| `rustaiWinservice.exe` | Optional | Runs the server as a Windows service ([5d](#5d-running-as-a-windows-service)) |
| `README.md` | Recommended | These instructions |

Example:

```powershell
$files = 'rustai.exe', 'rustai_spec.dll', 'rai.exe', 'rustaiWinservice.exe' |
    ForEach-Object { "target\release\$_" }
Compress-Archive -Path ($files + 'README.md') -DestinationPath rustAI-windows-x64.zip -Force
```

**Leave out** everything else in `target\release\`: `*.pdb`, `*.d`, `*.rlib`, `deps\`, `build\`,
`incremental\` and `.fingerprint\` are build leftovers. Also leave out `%LOCALAPPDATA%\rustAI`:
it holds your models, chats, settings and API key.

**Don't put these in the zip.** Each machine fetches them itself:

| What | How it arrives |
|---|---|
| OpenVINO GenAI runtime (~260 MB) | `rustai setup` downloads it (or `--archive <zip>` uses one you supply) |
| llama.cpp (`llama-server`, CUDA/ROCm/Vulkan build) | `rustai setup` or the first GGUF load downloads the build that matches the machine's GPU |
| Python conversion venv | `rustai setup` creates it. It needs Python 3.10+ installed. Skip it with `--skip-venv` if only pre-converted `OpenVINO/*` and GGUF models will be used. |
| Models, drafts | `rustai pull …`. Missing speculative decoding drafts are fetched automatically at startup. |
| PDFium | Downloaded on first PDF use |

**On the receiving machine:**

1. Unzip to a folder such as `C:\rustAI` (not `Program Files` if the service will be installed by
   another user), and optionally add it to `PATH`.
2. Run `rustai setup`. It installs the Visual C++ runtime if needed (one administrator prompt), the
   OpenVINO runtime and, on NVIDIA/AMD PCs, llama.cpp. Then run `rustai doctor`. The `.exe` files
   start without the Visual C++ runtime, because the build links the C runtime in
   (`.cargo/config.toml`, `+crt-static`).
3. Pull a model and start chatting (section 3), e.g. `rustai pull Qwen3`.

`rustai_spec.dll` is compiled against OpenVINO GenAI 2026.5.1, the version `rustai setup`
installs. Rebuild it whenever the pinned runtime version changes.

---

## 3. Getting a model

```powershell
rustai pull Qwen3                 # a model name: rustAI picks the size and format for this PC
rustai pull Qwen4                 # Qwen4-35B-A3B: GGUF, split across GPU and RAM if needed
rustai pull Qwen3.8-27B           # a name with a size
rustai pull <huggingface-repo-id> # an exact repo, e.g. Qwen/Qwen3-8B
```

**By name.** Given a name without a publisher, rustAI looks up the family's official sizes on
Hugging Face. `Qwen3` doesn't match Qwen3.5, Qwen3-Coder, Qwen3-VL or other people's re-uploads.
For each size it works out where it would run:

- **On the NVIDIA/AMD GPU, as GGUF**, if it fits (weights + 10% + 1 GB)
- **Split between the GPU and RAM, as GGUF**, for mixture-of-experts models that only run on
  llama.cpp (Qwen4), if a ~3-bit quant fits in GPU memory (less 1 GB) plus 65% of RAM. rustAI
  then pulls the best quant that fits rather than Q4_K_M: on an 8.5 GB RTX 5060 with 34 GB RAM,
  Qwen4-35B-A3B gets `UD-IQ3_XXS` (28.7 GB) instead of `UD-Q4_K_M` (35.2 GB), and runs at
  ~32 tok/s. Without an NVIDIA/AMD GPU, Qwen4 isn't offered: OpenVINO can't convert it.
- **Otherwise on the CPU**, as OpenVINO's pre-converted INT4 when one exists (no conversion), if it
  fits in 60% of RAM (65% for mixture-of-experts models). Bigger sizes aren't offered.

It recommends the biggest size that fits the GPU, otherwise the biggest overall, and lets you pick
(Enter takes the recommendation). `--device` limits the choice to one device. The web UI and API
take the recommendation. On an RTX 5060 Laptop GPU (8 GB) with 34 GB RAM, for example:

```
Sizes that run on this machine:
   1. Qwen/Qwen3-0.6B                     0.8B  ~  0.5 GB  GPU (GGUF, llama.cpp)
   ...
  *4. Qwen/Qwen3-8B                       8.2B  ~  5.1 GB  GPU (GGUF, llama.cpp)
   5. Qwen/Qwen3-14B                     14.8B  ~  8.6 GB  CPU (OpenVINO/Qwen3-14B-int4-ov)
   6. Qwen/Qwen3-30B-A3B                 30.5B  ~ 17.7 GB  CPU (OpenVINO/Qwen3-30B-A3B-int4-ov)
   7. Qwen/Qwen3-32B                     32.8B  ~ 19.0 GB  CPU (converted to OpenVINO INT4 here)
Pick one [Enter = 4]:
```

`rustai pull Qwen3.8` offers `Qwen/Qwen3.8-27B` on the CPU (`OpenVINO/Qwen3.8-27B-int4-ov`). It's
too big for an 8 GB card.

`pull` with a repo id works like this:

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
| `--quant <tag>` | GGUF only: pull this quantization (e.g. `UD-IQ3_XXS`) instead of Q4_K_M. `UD-` may be left out. |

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

### 3.8 Speculative decoding for big models

Big models generate slowly, because every token reads all of the weights. With speculative decoding,
a small, fast **draft** proposes several tokens (5 by default) and the big model checks them all in
one pass, keeping the ones it agrees with. The output is the same as without a draft, just faster.

**It's automatic.** For any model of **9B parameters or more**, rustAI finds a draft when you pull
the model, or when `serve` / `chat` start and find a big model without one:

| Big model | Draft used | Download |
|---|---|---|
| Qwen3.5 / Qwen3.6 / Qwen3.8 exports with an `openvino_mtp_model.xml` | Its own built-in **multi-token-prediction (MTP)** head | None |
| Qwen3 (8B–32B) | `OpenVINO/Qwen3-0.6B-int4-ov` (or 1.7B) | ~0.4–1 GB |
| Qwen2.5 | `OpenVINO/Qwen2.5-0.5B-Instruct-int4-ov` (or 1.5B) | ~0.3–1 GB |
| Llama 3.x | `OpenVINO/Llama-3.2-1B-Instruct-int4-ov` | ~0.7 GB |
| Others | Searches the `OpenVINO/` organization on Hugging Face for a smaller model of the same family (at most 2B and a quarter of the big model's size) with the same tokenizer | varies |

If no compatible draft is found, the model simply runs without one. The size is read from the model
name (for example `-14B`) or estimated from its config.

**Draft device order.** The draft runs on the first device that works, in this order:

1. **Discrete GPU (dGPU)**: an Intel Arc card is used. NVIDIA and AMD cards are detected and
   reported, but skipped, because OpenVINO can't drive them.
2. **iGPU**
3. **NPU**: only for drafts in the NPU's channel-wise INT4 format (`*-int4-cw-ov`). Group-wise
   INT4 takes too long to compile on the NPU, and the INT8 exports tested failed on it.
4. **CPU**

**The NPU goes ahead of the iGPU when it's faster.** This only applies when both can run the draft:
- **Measured speeds come first.** `rustai draft <model>` measures the draft on each device
  automatically when both could host it, and `--bench` measures again whenever you like.
- **Without measurements, peak compute decides.** rustAI compares the FP16 throughput OpenVINO
  reports for each device (`DEVICE_GOPS`).
- **A device that failed its benchmark counts as 0 tok/s**, so it's tried last.

On load, rustAI reports each step. For example, with a channel-wise INT4 draft that measured faster
on the NPU:

```
Draft on DGPU: skipped (no discrete GPU found)
NPU tried before iGPU: measured 31.0 vs 24.5 tok/s for my-draft-int4-cw-ov
Speculative decoding: trying draft my-draft-int4-cw-ov on NPU (NPU)…
Speculative decoding on: qwen3-14b-int4-ov → draft my-draft-int4-cw-ov on NPU
```

`rustai draft --bench` prints a table like this one:

```
Measuring draft 'qwen3-0.6b-int8-ov' on each device:
  DGPU  skipped (no discrete GPU found)
  IGPU  29.6 tok/s
  NPU   failed: generation failed: unknown exception (-17)
  CPU   26.0 tok/s
```

MTP heads run only on the CPU or iGPU, on the **same device as the big model**. If no device
works, the model loads without speculative decoding. Answers end with
`· draft accepted N%`, the share of proposed tokens the big model kept.

**Managing drafts:**

```powershell
rustai draft qwen3-14b-int4-ov                              # find (and pull) a draft now
rustai draft qwen3-14b-int4-ov --repo OpenVINO/Qwen3-1.7B-int4-ov   # use a specific draft
rustai draft qwen3-14b-int4-ov --off                        # run without speculative decoding
rustai draft qwen3-14b-int4-ov --bench                      # measure the draft on each device
rustai list                                                 # shows "└ speculative draft: …"
```

Settings are under [`[speculative]`](#8-configuration). Measured on a Core Ultra 7 165U (32 GB):

| Model | Without draft | With draft |
|---|---|---|
| Qwen3-14B INT4 on CPU, Qwen3-0.6B draft on iGPU | ~2 tok/s | 4.3 tok/s (~60% accepted) |
| Qwen3.5-9B INT4 on iGPU, its MTP head | 6.6 tok/s | 11.6–13.2 tok/s (~80% accepted) |

> A separate small Qwen3.5 model (e.g. 0.8B) **can't** be the draft for a Qwen3.5 model: OpenVINO
> treats any Qwen3.5 draft as an MTP head and fails. Use the built-in MTP head instead.

### 3.9 NVIDIA and AMD GPUs (llama.cpp)

OpenVINO only drives Intel hardware. When rustAI finds an NVIDIA or AMD graphics card, it runs
models on it through [llama.cpp](https://github.com/ggml-org/llama.cpp) instead. Nothing needs to
be set up by hand.

**Which backend.** rustAI reads the installed graphics cards from Windows (name and memory) and
picks one:

| GPU found | Backend | Downloaded build |
|---|---|---|
| NVIDIA (driver supports CUDA 13) | **CUDA** | llama.cpp CUDA 13.5 + CUDA runtime (~660 MB) |
| NVIDIA (older driver, CUDA 12) | **CUDA** | llama.cpp CUDA 12.4 + CUDA runtime (~770 MB) |
| AMD with ROCm support on Windows: RX 6800/6900/6950, RX 7000, RX 9000, Radeon PRO W6800/W7000/W9000, Strix Halo | **ROCm** (HIP) | llama.cpp ROCm 10.0 (~315 MB) |
| Other AMD cards | **Vulkan** | llama.cpp Vulkan (~40 MB) |
| Intel only | **OpenVINO** | (unchanged) |

- **Download:** the llama.cpp build (`b13584`, pinned) is downloaded by `rustai setup`,
  or on the first GPU pull. Every file is checked against its SHA-256 before it is unpacked.
- **Fallback:** if the CUDA or ROCm build can't see the card (old driver, unsupported chip), rustAI
  switches to the Vulkan build. If Vulkan sees no GPU either, models stay on OpenVINO.
- **Override:** set the backend in [`[gpu]`](#8-configuration).

**Pulling.** On a machine with such a GPU, `rustai pull <repo>` first looks for a **GGUF** version
of the model:
1. **The repo itself**, if it already holds GGUF files.
2. **`<org>/<name>-GGUF`** from the model's own organization.
3. **The best-known publishers**: unsloth, bartowski, lmstudio-community, ggml-org.

It picks **Q4_K_M** when available (Q8_0 for small drafts) and checks the card's memory:

| Model | Result |
|---|---|
| Fits in GPU memory (weights + ~10% + 1 GB for the context) | GGUF, runs on the GPU (device `dgpu`) |
| Too big, mixture-of-experts, `--device dgpu` or a `-GGUF` repo | GGUF split between GPU and RAM, at the best quant that fits both |
| Too big | The normal OpenVINO pull, on the CPU/iGPU |
| No GGUF version found | The normal OpenVINO pull |

Options:

```powershell
rustai pull Qwen/Qwen3-14B                      # GGUF on the GPU if it fits, else OpenVINO
rustai pull Qwen/Qwen3-14B --device dgpu        # GGUF on the GPU (error if it doesn't fit)
rustai pull Qwen/Qwen3-32B --device dgpu --force   # GGUF, partly on the CPU when it doesn't fit
rustai pull Qwen/Qwen3-14B --device cpu         # OpenVINO on the CPU, ignoring the GPU
rustai pull unsloth/Qwen3-14B-GGUF              # a specific GGUF repo
rustai pull unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --device dgpu --force   # pick the quant
rustai device qwen3-14b-gguf cpu                # run a GGUF model with llama.cpp on the CPU
```

GGUF models are listed with `text·gguf` (or `vision·gguf`) in `rustai list`. They work everywhere
other models do: chat, the API, the web UI, tools and the coding agent. Vision GGUF models
download their `mmproj` projector too.

**How it runs.** Loading a GGUF model starts llama.cpp's `llama-server` on a private localhost
port:
- **GPU memory:** a model that fits (weights + ~10% + 1 GB) is loaded entirely on the GPU
  (`-ngl all`). llama.cpp's own `-ngl auto` keeps ~2 GiB free and so left a 9B model partly on the CPU
  on an 8 GB card, at about a third of the speed. A model that doesn't fit (`--force`) uses `-ngl auto`.
- **Vision projector:** it runs on the GPU only when the card has room to spare, and otherwise on the
  CPU. Only reading images is slower then. On an 8 GB card, putting it on the GPU too pushed
  generation from 55 down to 40 tok/s.
- **Context window:** automatic by default (`[gpu] ctx_size = 0`): as long as the model was trained for and the GPU's memory holds after the weights. A model that is only partly on the GPU (`--force`) is sized by the RAM left after the weights on the CPU, and capped at `[gpu] offload_ctx_max` (65536; 0 = no cap): llama.cpp keeps much of the cache on the GPU, where a bigger window pushes weights off it. Qwen4-35B-A3B on an RTX 5060 ran at 34 tok/s with 64K and 20 tok/s with 313K. Set `ctx_size` to fix the window for every GGUF model on the GPU instead.
- **Behaviour:** chat templates, tool calls and `<think>` reasoning behave as they do with OpenVINO.
- **Log:** the server's output goes to `<data>\logs\llama-<model>.log`.
- **Unloading:** switching models, or unloading one, stops the server.

**Speculative decoding** for GGUF models depends on where the main model runs:

| Main model runs on | Draft |
|---|---|
| **The dGPU** (it fits) | **None.** The GPU is faster without one, so no draft is downloaded or used, and the load messages say why. |
| **The CPU** | **On the discrete GPU**, if the draft (weights + 10% + 0.7 GB) fits in the VRAM that was free when rustAI first looked at the GPU. That free memory already excludes what Windows and other apps hold. Otherwise **none**: no iGPU, NPU or CPU fallback. |

Measured on an RTX 5060 Laptop GPU: Qwen3-4B Q4_K_M ran at 98 tok/s alone on the GPU. With a
Qwen3-0.6B Q8_0 draft it ran at 50 tok/s with the draft on the GPU, 32 on the CPU and 16 on the Intel
iGPU, with 44–45% of draft tokens accepted. A model already on the GPU gains nothing from a draft.
A model on the CPU is slow enough that a draft on the GPU can help.

A GGUF model on the CPU (`--device cpu`, or a GGUF repo too big for the card) of 9B+ gets a GGUF draft
automatically (e.g. `Qwen/Qwen3-0.6B-GGUF` for Qwen3). This includes vision GGUF models: the draft is
downloaded without its vision projector, because it only proposes text. Drafts are checked against
the main model's architecture and vocabulary, and a candidate that doesn't match is removed again.
At startup (`rustai chat`, `rustai serve`), such a model with no usable draft gets one in the
background, used from the next load on. Moving a GGUF model from the GPU to the CPU with
`rustai device <model> cpu` makes it eligible. If the server won't start with the draft, the model
loads without it. `rustai draft <model> --off` turns the draft off for one model, and
`num_assistant_tokens` sets how many tokens the draft guesses ahead.

**No draft for hybrid (recurrent) models** such as Qwen3.5, Mamba/SSM, RWKV or LFM2. rustAI spots them
by their `<arch>.ssm.*` / `.wkv.*` / `.shortconv.*` GGUF keys. llama.cpp has to roll back their
recurrent state on every rejected draft token, which costs more than the draft saves. Measured on an
RTX 5060 Laptop GPU with Qwen3.5-9B Q4_K_M: 55 tok/s alone, 31–35 tok/s with a Qwen3.5-0.8B draft,
even when every draft token was accepted. These models load without their draft, and the load
messages say why.

`rustai doctor` lists the GPUs found and the devices llama.cpp sees.

**Tested** (llama.cpp `b12977`, Vulkan, Intel Core Ultra 7 165U iGPU, `[gpu] backend = "vulkan"`):
- GPU detection, the backend choice and `rustai doctor` output.
- Downloading the llama.cpp build, checking its SHA-256 and unpacking it.
- llama.cpp seeing the iGPU (`Vulkan0`, 18 GB).
- Finding `Qwen/Qwen3-4B-GGUF` (Q4_K_M) for `rustai pull Qwen/Qwen3-4B`.
- Directly against `llama-server`, with Qwen3-1.7B Q4_K_M and a Qwen3-0.6B Q8_0 draft: streaming, tool calls returned as structured `tool_calls`, and draft statistics (62% of draft tokens accepted).
- End to end on an NVIDIA GeForce RTX 5060 Laptop GPU (8.5 GB, CUDA): `rustai pull Qwen/Qwen3.5-9B
  --device dgpu` (→ `unsloth/Qwen3.5-9B-GGUF` Q4_K_M + vision projector), `rustai draft` picking
  `unsloth/Qwen3.5-0.8B-GGUF` Q8_0, and `rustai ask` on the GPU (~50% of draft tokens accepted, but
  slower than no draft, so hybrid models now skip it). With every layer on the GPU and the vision
  projector on the CPU: 42 tok/s over 1,024 tokens, the same as llama-server run by hand, up from 19.
- Qwen3.8-27B on the same laptop (Core Ultra 9 275HX, 34 GB RAM). The 17.7 GB GGUF is too big for
  the 8 GB card, so it runs on the CPU. llama.cpp gave 4.3 tok/s alone and 4.5–4.7 tok/s with a
  draft on the GPU: `bartowski/Qwen3.5-0.8B-Qwen3.8-27B-Draft-GGUF` (trained for it), generic
  Qwen3.5-0.8B, or the model's own MTP head (`--spec-type draft-mtp`). Splitting the model across
  GPU and CPU gave 3.5 tok/s alone and 5.2 with MTP. **OpenVINO's `OpenVINO/Qwen3.8-27B-int4-ov`
  on the CPU with its built-in MTP head was fastest, at 6.0 tok/s (55% of draft tokens accepted).**
  `rustai pull Qwen3.8` therefore picks the OpenVINO version.

> **CUDA tested on one NVIDIA laptop GPU (above); ROCm not yet tested on real AMD hardware.** The ROCm
> path uses the same code, with a different llama.cpp build and device name (`ROCm0`). Please report
> any problems.

---

## 4. Chatting in the terminal

```powershell
rustai chat                          # new conversation with the default model and persona
rustai chat -m qwen3-8b-int4-cw-ov   # pick a model
rustai chat -p coder                 # pick a persona
rustai chat -r 71b55597              # resume a saved conversation (id or prefix from /history)
rustai chat --ctx 128k               # pick the context window (see below)
```

### Context window

When `rustai chat` or interactive `rustai code` loads a model, it offers the context sizes that
model can use **on this machine**: 8K, 16K, 32K, 64K, 128K, 256K and 512K, but only those up to
the size the model was trained for *and* that the free GPU memory or RAM holds right now.
Sizes that won't fit aren't shown, and Enter keeps the automatic size (`*`):

```
Context window for qwen4-35b-a3b-gguf (bigger holds more, but uses more memory):
   1. 8K
   2. 16K
   3. 32K
  *4. 64K
   5. 128K
   6. 256K
Pick one [Enter = 64K]:
```

- **`--ctx <size>`** on `chat`, `ask`, `code` and `serve` (also `rai chat`, `rai ask`, `rai code`)
  skips the menu. Sizes: `8k` … `512k`, or a number of tokens.
- **A size that isn't possible** falls back to the next lower one, with a note, e.g.
  `note: qwen4-35b-a3b-gguf: a 512K context window isn't available here (up to 256K); using 256K`.
- **`/ctx`** in a chat shows the current size and what's available; `/ctx 32k` changes it (a
  loaded llama.cpp model restarts with it on the next message).
- **Other machines:** the sizes are worked out where the model runs. Through `rai`, the server
  reports what its own hardware supports (`GET`/`PUT /api/models/{id}/context`).
- **Free memory counts:** a game or another app holding GPU memory shrinks the list. With a game
  using 6 of 8 GB on the RTX 5060, Qwen4 was limited to 8K.
- **NPU:** its prompt window is compiled into the model (`npu.max_prompt_len`), so there's no menu.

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
- `reasoning_effort`: `"none"` answers without the model's reasoning step (faster on thinking models)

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
| `GET /api/models/{id}/context` | Context sizes the model can use on this server: `{options, current, default, max}` |
| `PUT /api/models/{id}/context` `{size}` | Use a context size (`65536` or `"64k"`); falls back to the next lower supported one. Returns `{context_window, note}` |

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

### 5.5 Claude Code and other MCP clients

`rustai mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server on stdin/stdout.
It gives Claude Code (or any MCP client) a `local_llm` tool, so it can hand light tasks to a local
model instead of spending API tokens on them:

```powershell
claude mcp add --scope user rustai-local -- C:\rustAi\rustai.exe mcp --model qwen4-35b-a3b-gguf
```

- **Files stay local:** the tool takes file *paths*. rustAI reads them and sends them to the local
  model, so only the answer goes back into Claude's context. It reads text files, PDFs (OCR for
  scanned pages), Word/PowerPoint/RTF, spreadsheets and images (OCR) with rustAI's own document
  tools, up to ~180,000 characters per call. Files Claude names may be read wherever they are,
  but the secrets filter (`.env`, keys and similar) still applies.
- **One model for every client:** it forwards to `rustai serve` on the configured port, and starts
  one in the background if none answers (log: `<data>\logs\serve-mcp.log`). The server keeps
  the model loaded until you stop it.
- **No thinking by default:** calls send `reasoning_effort: "none"`. Pass `think: true` for harder
  problems. The OpenAI API accepts `reasoning_effort: "none"` from any client.
- **Use a copy that isn't rebuilt:** the client keeps `rustai mcp` running, which locks the exe,
  so don't point it at `target\release` of a checkout you build in.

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
| `rai code [-p task] [-m model] [-C dir] [-y] [--max-steps N]` | [Coding agent](#5e-coding-agent-rustai-code--rai-code) in a folder **on your machine**, using the server's model |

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

- File tools read only inside `read_dirs` (default: your Documents, Downloads and Desktop), the
  **project folder rustAI was started in and all its subfolders** (`read_cwd = true`), and files
  attached to the request. Relative paths such as `src/main.rs` are resolved inside that project
  folder. The project folder is skipped when it's too broad: a drive root, your home folder itself,
  or the Windows folder (a service's `System32`). Secrets (`.ssh`, `.env`, key files…) and rustAI's
  own data are always refused.
- Files are created or edited only inside `write_dir`: by default the **folder rustAI was started in**,
  with sub-folders created as needed (`docs/notes.md`). When that folder is too broad (see above),
  `Documents\rustAI` is used instead. To edit a file elsewhere, the tool saves the edited copy there.
- `run_command` lets the model compile, run and test code in the project folder (the same folder
  files are written to): `javac`/`java`, `mvn`, `gradle`, `python`, `pytest`, `node`/`npm`, `cargo`,
  `go`, `gcc`/`clang`, `make`, `dotnet` and other common tools, if they are installed. One program
  per call, started without a shell (no `&&`, pipes or redirection), only programs on the
  `commands` allowlist, stopped after `command_timeout_secs`. Programs it runs (a script the model
  wrote, a build) can do anything your account can, so turn it off with `run_commands = false` if
  you don't want that. Requests from other machines can't run programs unless
  `remote_file_access = true`.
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

## 5e. Coding agent (`rustai code` / `rai code`)

A Claude Code-style agent for longer tasks in a folder: fixing a bug, adding a feature, refactoring,
writing tests. The model plans with a todo list, reads and searches the code, edits files, runs
commands (builds, tests, git) and keeps going until the task is done.

```powershell
cd C:\src\my-project
rustai code                                   # interactive, with the default model
rustai code -m qwen3.5-9b-int4-ov             # pick a model
rustai code -p "The tests fail. Run 'npm test', find the bug and fix it."   # one task, then exit
rai code -s office-pc -C D:\work\app          # same agent, the model runs on a rustAI server
```

| Option | Effect |
|---|---|
| `-p, --prompt <task>` | Run this task and exit (otherwise interactive) |
| `-m, --model <id>` | Model to use (default: the default model) |
| `-C, --dir <folder>` | Workspace folder (default: the current folder) |
| `-y, --yes` | Approve edits and shell commands without asking |
| `--max-steps <N>` | Most model turns per task (default 40) |
| `-s`, `--api-key` | `rai code` only: server profile/URL and API key |

**`rai code` runs the tools on your machine.** The server only generates text. File edits and
commands happen in your local folder, so the server never needs access to your files.

**Tools the agent has**

| Tool | What it does |
|---|---|
| `read_file` | Read a file (or a range of lines) with line numbers |
| `list_dir`, `glob`, `grep` | Explore the folder tree and search file contents (skips `.git`, `target`, `node_modules`, …) |
| `edit_file` | Replace an exact, unique piece of text in a file |
| `write_file` | Create or overwrite a file |
| `run_shell` | Run a command (PowerShell on Windows, `sh` elsewhere) in the workspace, with a 120 s timeout |
| `todo_write` | Keep the task list shown in the terminal |

**Safety.**
- All paths are confined to the workspace folder and its subfolders.
- Before each edit, the agent shows a diff and asks `[y]es / [a]lways / [n]o`. It asks the same
  before each command.
- `--yes`, or `/auto on` in a session, approves everything.
- Ctrl-C stops the current step and returns to the prompt.

**Project instructions.** If the workspace has a `RUSTAI.md`, `AGENTS.md`, `CLAUDE.md` or
`.rustai/instructions.md`, the agent reads it into its instructions (build commands, conventions…).

**Session commands**

| Command | Effect |
|---|---|
| `/clear` | Start over |
| `/compact` | Summarize the conversation so far to free up context |
| `/context` | How much of the prompt window is used |
| `/todos` | Show the task list |
| `/auto [on\|off]` | Approve edits and commands without asking |
| `/think [on\|off]` | Show or hide the model's reasoning (hidden as `✻ Thinking…` by default) |
| `/help`, `/exit` | |

End a line with `\` to continue a long message on the next line. When the conversation nears the
model's prompt window, older turns are summarized automatically.

**Which model?** Multi-step coding needs a capable model. **Qwen3.5-9B** (iGPU, with its MTP draft)
finished a find-run-fix-verify task in tests, through both `rustai code` and `rai code`. Larger
models such as Qwen3-14B (CPU, with a 0.6B draft) should do at least as well, but more slowly.
1–2B models can call single tools but rarely finish multi-step tasks. CPU and iGPU models suit this
best, because the NPU's 4096-token prompt window fills up quickly with code.

---

## 6. Personas

A persona is a named system prompt. Three come built in:

| Name | Behaviour |
|---|---|
| `assistant` (default) | Helpful, concise general assistant; hands requests to an agent (below) |
| `coder` | Expert software engineer; complete, idiomatic code |
| `concise` | Shortest accurate answer |

**Agents** are built-in personas with a job and the tools for it: their tools are offered on
every message, on top of the ones picked for the request.

| Agent | Does | Tools it always has |
|---|---|---|
| `accountant` | Goes through tax documents (slips, statements, receipts, spreadsheets) and sums them, citing each source | `extract_documents` (reads a folder one document at a time, skips duplicate copies, adds up totals per person and box), find/read files, calculate, Excel and Word output |
| `financial-planner` | Budgets, savings, debt, retirement and big purchases, with stated assumptions; reviews a list of the stocks you own and gives recommendations and pitfalls | finance calculators, portfolio review |
| `stock-analyst` | Stocks, ETFs and portfolios from live data, bull and bear case | quotes, analysis, history, portfolio tools, web search |
| `researcher` | Answers from web sources, with citations | web research, fetch, Wikipedia, Word output |
| `data-analyst` | Explores spreadsheets and CSV files with computed statistics | CSV/Excel analysis, statistics, charts |
| `writer` | Drafts, edits and proofreads letters, reports, resumes | Word documents, text analysis, dictionary |
| `tutor` | Step-by-step help with math and science | calculator, equation solvers, units, constants |

**Portfolio review.** Give the financial planner your holdings the way you'd write them down, one
per line, or point it at a brokerage export (CSV or XLSX):

```
rustai ask "Here are my stocks, what do you recommend and what are the pitfalls?
AAPL 10 @ 150 TFSA
TD.TO 200 @ 95 taxable
XEQT.TO 300 @ 25 RRSP"
```

`portfolio_suggest` prices them live, converts everything to one currency (CAD when any holding or
account is Canadian), and checks for pitfalls: single-stock concentration, home bias, US dividends
in a TFSA/RESP/FHSA (lost withholding tax), losses inside sheltered accounts, tax-loss harvesting
(with the superficial-loss or wash-sale rule), large taxable gains, fund fees, overlapping funds and
missing bonds. The planner turns that into a summary, prioritized recommendations and the pitfalls,
each with what to do about it. Informational only, not financial advice.

Pick one with `rustai chat -p accountant` (or the persona menu in the web UI). Under the default
`assistant` persona, rustAI picks an agent for each message from its words ("go through my tax
slips" → accountant, "is NVDA overvalued" → stock-analyst) and says so; a follow-up such as "and
for 2023?" keeps the agent. Set `tools.auto_agent = false` to turn that off. An agent's prompt is
stored like any persona, so `rustai persona set accountant "…"` changes it.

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
rustai draft qwen3-14b-int4-ov    # find/pull a speculative-decoding draft (--repo <repo>, --off, --bench)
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
max_prompt_len = 0          # conversation-history budget for CPU/iGPU models; 0 = automatic (the model's trained context, capped by free RAM for the KV cache)
cpu_threads = 0             # CPU inference threads; 0 = all logical cores but two (left free for you)

[generation]
max_new_tokens = 1024
temperature = 0.7           # 0 = greedy / deterministic
top_p = 0.9
top_k = 40
repetition_penalty = 1.05
auto_compact = true         # summarize the oldest turns when a conversation outgrows the prompt window (false: drop them)
max_think_tokens = 2048     # stop reasoning that runs longer and ask for a direct answer (0 = no limit); repeating output is always stopped

[server]
host = "127.0.0.1"          # "0.0.0.0" to accept connections from other machines
port = 11500
api_key = "rai_..."         # optional; set with `rustai api-key`. Required by /v1 and /api when present.

[tools]                     # see "5c. Built-in tools"
enabled = true
max_tools = 6               # tool definitions sent per message (~60–150 prompt tokens each)
max_rounds = 100            # tool rounds per answer (coding tasks need many)
max_result_chars = 16000    # longer tool output is cut before the model sees it
auto_agent = true           # under the assistant persona, pick an agent per message
network = true              # web search, fetch, Wikipedia, stocks, HTTP
allow_private_network = false
# read_dirs = ["C:/Users/me/Documents", "D:/Projects"]   # default: Documents, Downloads, Desktop
read_cwd = true             # also read the folder rustAI is started in, and its subfolders
# write_dir = "C:/Users/me/Documents/rustAI"              # where created/edited files go (default: the folder rustAI runs in)
remote_file_access = false  # let requests from other machines read/write this machine's files
run_commands = true         # let the model compile, run and test code in the project folder (run_command)
# commands = ["python", "pytest", "javac", "java", "mvn"]  # allowed programs (default: common build tools and interpreters)
command_timeout_secs = 300  # stop a program after this long
openai_api = true           # use built-in tools for /v1 requests that don't send their own `tools`

[gpu]                       # see "3.9 NVIDIA and AMD GPUs"
backend = "auto"            # auto | openvino | cuda | rocm | vulkan
ctx_size = 0                # context for GGUF models on a discrete GPU; 0 = automatic (trained context, capped by GPU memory)
offload_ctx_max = 65536     # cap on the automatic context of GGUF models only partly on the GPU; 0 = no cap
# llama_server = "C:/llama/llama-server.exe"   # use your own llama.cpp instead of the downloaded one

[speculative]               # see "3.8 Speculative decoding"
enabled = true              # use (and auto-fetch) draft models for big models
min_params_b = 9.0          # size threshold, in billions of parameters
num_assistant_tokens = 5    # tokens the draft proposes per step
draft_devices = ["dgpu", "igpu", "npu", "cpu"]  # draft device order (the NPU moves ahead of the iGPU
                                                # when faster); remove entries to skip them
```

**Notes:**

- The NPU compiles models for a fixed prompt size. Changing anything under **`[npu]`** triggers a
  one-time recompile on the next load.
- A larger `max_prompt_len` lets the model remember more conversation, at the cost of NPU memory and
  compile time.
- When a conversation outgrows the window, the oldest messages are summarized by the model
  (`[generation] auto_compact`, on by default) and the summary takes their place. They are not
  deleted from the saved conversation. In `rustai code`, long tasks are compacted mid-task too,
  keeping the request being worked on.

**Environment variables**

| Variable | Purpose |
|---|---|
| `RUSTAI_HOME` | Use a different data folder instead of `%LOCALAPPDATA%\rustAI` |
| `RUSTAI_MODELS` | Keep models in another folder (e.g. a bigger drive) instead of `<home>\models` |
| `HF_TOKEN` | Hugging Face token for gated or private repos |
| `RUST_LOG` | Logging level, e.g. `RUST_LOG=info` or `RUST_LOG=rustai=debug` |
| `RUSTAI_API_KEY` | Server API key; overrides `[server] api_key` |
| `RAI_SERVER` / `RAI_API_KEY` / `RAI_CONFIG` | `rai` client: server profile or URL, API key, config file path |
| `RUSTAI_SPEC_DLL` | Path to `rustai_spec.dll` (default: next to `rustai.exe`) |
| `OPENVINO_GENAI_DIR` | Build time: OpenVINO GenAI SDK used to compile `rustai_spec.dll` (default: the runtime from `rustai setup`) |
| `RUSTAI_NO_SPEC_SHIM` | Build time: set to skip building `rustai_spec.dll` |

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
| No "Speculative decoding" lines at all when a big model loads | `rustai_spec.dll` is missing next to `rustai.exe` (`RUST_LOG=info` logs "speculative decoding unavailable"). The library wasn't built. Run `rustai setup`, rebuild, and check the build's `warning:` lines (it needs the MSVC C++ compiler). |
| A big model never shows "Speculative decoding on" | Check `rustai list` for a draft, and run `rustai draft <id>` to look for one. Below `min_params_b`, or with `--off`, no draft is used. |
| `rustai code` / `rai code` stops without calling tools, or runs out of tokens | Use a bigger model (Qwen3.5-9B or Qwen3-14B work well; 1–2B models rarely finish multi-step tasks). Run with `RUST_LOG=rustai::tools::agent=debug` to see the model's raw output. |
| "is a GGUF model, which runs on llama.cpp, but no NVIDIA/AMD GPU backend works here" | GGUF models need llama.cpp. Check `rustai doctor`, update the graphics driver, or set `[gpu] backend = "vulkan"`. |
| A GGUF model fails to load | See `<data>\logs\llama-<model>.log` for llama.cpp's own error (out of memory, unsupported architecture…). |
| NVIDIA: CUDA build sees no GPU | Update the NVIDIA driver. rustAI falls back to Vulkan meanwhile, and `rustai doctor` shows which backend is in use. |
| Need more detail | Run with `$env:RUST_LOG = "debug"`. |

To check which device is working, open **Task Manager → Performance** while a reply is being
generated. Depending on the model's device, the **NPU**, **CPU** or **GPU 0 (Intel Graphics)** graph
should be active. The NVIDIA GPU should stay idle.

---

## 11. How it works

```
crates/
  rai/                  Standalone HTTP client (profiles, chat, ask, code, remote model management)
  agent/                Coding agent shared by `rustai code` and `rai code`: tool loop, workspace
                        tools, permissions, todos, context compaction, terminal UI
  openvino-genai-sys/   Bindings to openvino_genai_c.dll and openvino_c.dll, loaded at runtime
                        with libloading (no OpenVINO SDK or libclang needed to build)
    shim/               rustai_spec.dll: a small C++ wrapper with a C interface over the GenAI C++
                        API, for speculative decoding (the C API can't take a draft model)
  rustai/
    src/main.rs         CLI (clap) and terminal chat
    src/app.rs          Shared state: config, registry, store, engine
    src/device.rs       npu/cpu/igpu/dgpu, and mapping them to OpenVINO devices
    src/gpu.rs          NVIDIA/AMD/Intel GPU detection and the automatic backend choice
    src/llama/          llama.cpp backend: pinned, checksummed downloads, device listing, and one
                        llama-server process per loaded GGUF model (OpenAI streaming over localhost)
    src/images.rs       Image decoding and downscaling for vision models
    src/engine/         LLM/VLM pipeline wrapper, plus one worker thread that owns it; requests queue up
    src/models/         HF download, architecture classification and memory-fit checks, optimum-cli
                        conversion, models.json; draft.rs finds speculative-decoding drafts;
                        gguf.rs finds GGUF repos/quantizations and reads GGUF metadata
    src/code.rs         `rustai code`: runs the agent on the local engine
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
