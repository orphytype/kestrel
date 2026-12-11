# Contributing

PRs, kernel optimizations, and benchmarks on other Intel Arc GPUs are welcome.

## Workflow

```powershell
# Build
zig build -Doptimize=ReleaseFast "-Docloc=<path-to-ocloc.exe>"

# Verify GPU/CPU parity (cosine > 0.999, exact top-1)
.\zig-out\bin\kestrel.exe verify

# Unit tests
zig build test "-Docloc=<path-to-ocloc.exe>"
```

For performance PRs, profile with `--profile` and include before/after numbers. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map.

## Open Areas

- **Linux:** POSIX `pread`/`io_uring` + `libze_loader.so` (`direct_io.zig`, `ze_driver.zig`).
- **Alchemist (`acm_g10`):** Kernel tile tuning on Arc A580/A750/A770.
- **AVX-512:** Faster cold L2 MoE misses in `src/quant_cpu.zig`.
