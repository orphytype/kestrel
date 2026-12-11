# Benchmarks

`Qwen4-35B-A3B-Ora-3.5bpw` · `SealKV-K4V4` · `ctx=196608` · `--mtp` · 4,096 decode tokens per tier.

```powershell
.\kestrel.exe bench --mtp --full
```

## Results

| GPU | CPU | RAM | In-Memory | Prefill | Decode | L1 VRAM Hit | Version |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1225.9 tok/s | 94.2 tok/s | 85.5% | v0.4.0 (SealKV-K4V4, 16K+4096, `--mtp`) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1011.5 tok/s | 88.3 tok/s | 90.7% | v0.4.0 (SealKV-K4V4, 32K+4096, `--mtp`) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 722.9 tok/s | 46.0 tok/s | 79.4% | v0.4.0 (SealKV-K4V4, 64K+4096, `--mtp`) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 457.6 tok/s | 30.1 tok/s | 84.6% | v0.4.0 (SealKV-K4V4, 128K+4096, `--mtp`) |

Share your run via [benchmark issue](https://github.com/orphytype/kestrel/issues/new?template=benchmark.yml) (`kestrel bench` prints a ready-to-paste title and body).
