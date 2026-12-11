# Architecture

Native Windows inference engine in Zig for **Qwen4-35B-A3B** on **Intel Arc** (Level Zero / Xe2 & Alchemist) + **AVX2** CPUs.

## Core Pipeline

1. **AOT Level Zero:** Loads `ze_loader.dll` directly; embeds OpenCL C 3.0 kernels compiled ahead of time via `ocloc`.
2. **Direct I/O + Pinned L2:** Reads weights with `FILE_FLAG_NO_BUFFERING` into L1 VRAM + exclusive pinned `zeMemAllocHost` L2 RAM with zero-copy PCIe DMA.
3. **Hybrid MoE:** Prefill streams cold experts over a GPU-only event pipeline; decode and MTP verify run cold misses on AVX2 threads in parallel with GPU hits.
4. **SealKV (`arXiv:2612.02036`):** 2–4 bit CPTC trellis KV compression (`k4v4` / `k4v2` / `k2v2`) + tiled XMX FP16 FlashAttention-2.

## Modules

### `src/`

| File | Role |
| :--- | :--- |
| `main.zig`, `ui.zig` | CLI, downloads, terminal UI |
| `engine.zig`, `prefill.zig` | Weight loader, VRAM/RAM guards, macro prefill, decode |
| `speculative.zig`, `mtp.zig`, `dflash.zig` | Embedded MTP (`blk.40`) and DFlash2 speculative decoding |
| `context_pool.zig` | 6-slot LRU RAM KV/GDN pool with pinned system+tools prefixes |
| `sealkv.zig`, `expert_cache.zig` | SealKV codec and L1 VRAM expert cache |
| `gpu.zig`, `ze_driver.zig` | Level Zero FFI and kernel dispatch |
| `cpu_moe.zig`, `quant_cpu.zig` | AVX2 worker pool for cold MoE misses |
| `direct_io.zig`, `pack.zig`, `gguf.zig` | Direct I/O, pinned L2 pool, `.kestrel` repacker |
| `server.zig`, `anthropic.zig`, `chat.zig`, `stream_parser.zig`, `generate.zig` | OpenAI + Anthropic SSE servers, Qwen4 template, sampling |
| `vision.zig` | `768×768` GPU ViT encoder + CPU fallback |
| `bench.zig`, `profiler.zig` | Hardware benchmark and `--profile` timers |

### `kernels/`

`dp4a.cl` includes `common.cl`, `decode_ops.cl`, `decode_fused.cl`, `prefill_ops.cl`, `xmx_q4.cl`, `xmx_dense_moe.cl`, `hybrid_route.cl`, `sealkv.cl`, `vision.cl`, `qsa_flash.cl`, `dflash.cl`.

## Memory Hierarchy

```text
L1: Intel Arc VRAM (~75% WDDM cap)  — dense weights, GDN, SealKV, hot MoE experts
        ▲  zero-copy PCIe DMA
L2: Pinned RAM (zeMemAllocHost)     — remaining MoE experts, 6-slot KV pool, PLE cache
        ▲  Windows Direct I/O (4K)
SSD: .kestrel pack + PLE shard      — 0% reads during inference when L1+L2 = 100%
```
