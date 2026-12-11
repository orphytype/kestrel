<div align="center">

<br />

<img src="assets/kestrel-icon.svg" width="76" height="76" alt="kestrel" />

<h1>kestrel</h1>

<p><strong><code>Qwen4-35B-A3B</code> at 94 tok/s on 12 GB Intel Arc.</strong><br />
<sub>Native Zig · Level Zero + XMX · Windows x64</sub></p>

<p>
  <a href="https://github.com/orphytype/kestrel/releases/latest"><img src="https://img.shields.io/github/v/release/orphytype/kestrel?style=for-the-badge&color=EA6666&labelColor=0C0C0E&label=release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Intel%20Arc-8–16%20GB-EA966C?style=for-the-badge&logo=intel&logoColor=white&labelColor=0C0C0E" alt="Intel Arc 8-16 GB" />
  <img src="https://img.shields.io/badge/Zig-0.17.1-C95959?style=for-the-badge&logo=zig&logoColor=white&labelColor=0C0C0E" alt="Zig 0.17.1" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3A3539?style=for-the-badge&labelColor=0C0C0E" alt="MIT License" /></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#gpus">GPUs</a> &nbsp;·&nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

<br />

<img src="assets/benchmark.png" alt="kestrel v0.4.0 benchmark on Intel Arc B580 (12 GB)" width="100%" />

<p><sub>Arc B580 12 GB &nbsp;·&nbsp; Ryzen 5 5600 &nbsp;·&nbsp; 32 GB RAM &nbsp;·&nbsp; SealKV-K4V4 &nbsp;·&nbsp; 192K ctx &nbsp;·&nbsp; <code>--mtp</code> &nbsp;·&nbsp; <a href="BENCHMARKS.md">full table</a></sub></p>

</div>

<br />

Native Windows inference engine for **8–16 GB Intel Arc** GPUs — direct Level Zero + AOT XMX kernels, hybrid L1 VRAM / pinned L2 RAM caching, SealKV compression, GPU vision, and OpenAI + Anthropic APIs on `:8080`.

> [!NOTE]
> On a **24–32 GB Arc Pro**? Try [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) first.

<br />

## Quick Start

**1. Download your build from [Releases](https://github.com/orphytype/kestrel/releases/latest):**

| Release | GPUs |
| :--- | :--- |
| `kestrel-v0.4.0-win-x64-bmg_g21.zip` | Arc B570, B580, Pro B50 |
| `kestrel-v0.4.0-win-x64-acm_g10.zip` | Arc A580, A750, A770 |
| `kestrel-v0.4.0-win-x64-bmg_g31.zip` | Arc Pro B65, B70 |

**2. Pull weights and start:**

```powershell
.\kestrel.exe pull
.\kestrel.exe serve --mtp
```

<br />

## GPUs

| VRAM | GPUs | Auto Context / KV | RAM |
| :--- | :--- | :--- | :--- |
| **8 GB** | Arc A580, A750 | `64K` · `SealKV-K4V2` | 16–32 GB |
| **10 GB** | Arc B570 | `128K` · `SealKV-K4V4` | 32 GB |
| **12 GB** | **Arc B580** *(tested)* | `192K` · `SealKV-K4V4` | 32 GB |
| **16 GB** | Arc A770, Pro B50 | `192K` · `SealKV-K4V4` | 32 GB |

<sub>Requires Windows 10/11 x64, AVX2 CPU, and up-to-date Intel Arc drivers.</sub>

<br />

<details>
<summary><strong>Commands &amp; Flags</strong></summary>

<br />

```powershell
.\kestrel.exe pull                                  # Download Ora 3.5bpw weights -> .\models\
.\kestrel.exe serve --mtp                           # OpenAI + Anthropic server on :8080
.\kestrel.exe run --mtp --thinking --prompt "..."   # Stream a single prompt in terminal
.\kestrel.exe bench --mtp --full                    # 16K / 32K / 64K / 128K benchmark
.\kestrel.exe verify                                # GPU/CPU math parity check
.\kestrel.exe probe                                 # List Intel Level Zero GPUs
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mtp` / `--mtp-k <1..7>` | off (`3`) | Embedded MTP (`blk.40`) speculative decoding |
| `--ctx <tokens>` | auto | Context window (`64K` / `128K` / `192K`) |
| `--kv <k4v4\|k4v2\|k2v2>` | auto | SealKV compression mode |
| `--port <port>` | `8080` | HTTP listen port |
| `--gpu <index>` | auto | GPU index from `kestrel probe` |
| `--l2-ram-gb <GiB>` | auto | Cap pinned L2 RAM expert pool |
| `--vram-cap-mb <MiB>` | `0` | Override WDDM VRAM budget |
| `--lora <path>[:scale]` | none | Merge GGUF/PEFT LoRA in VRAM |
| `--pi-lora` | off | [AtomicChat Pi-LoRA](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA) |
| `--think-budget <tokens>` | `0` | Close `</think>` at token cap |
| `--cjk-guard <auto\|on\|off>` | `auto` | Guard against unintended CJK output |
| `--temp` / `--think-temp` | `0.6` / `0.9` | Sampling overrides |
| `--profile` | off | Per-op prefill/decode timings |

</details>

<details>
<summary><strong>Build from Source</strong></summary>

<br />

Requires **Zig 0.17.1** and Intel **`ocloc`**:

```powershell
zig build -Doptimize=ReleaseFast `
  "-Docloc=C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin\ocloc.exe"
```

Target other GPUs with `-Darch=acm_g10` or `-Darch=bmg_g31`.

</details>

<br />

<div align="center">

<sub>
<a href="https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF">Ora Computing</a> · <a href="https://arxiv.org/abs/2612.02036">SealKV</a> · <a href="https://github.com/nxtlvlyt/b-line">b-line</a> · <a href="https://x.com/raspy135/status/2129447779777015836">@raspy135</a> · <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA">AtomicChat</a> · Qwen Team
<br /><br />
<a href="LICENSE">MIT</a> &nbsp;·&nbsp; <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp; <a href="docs/ARCHITECTURE.md">Architecture</a> &nbsp;·&nbsp; <a href="CONTRIBUTING.md">Contributing</a>
</sub>

</div>
