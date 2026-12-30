# hnsw (Blood)

[![BloodPkg](https://bloodpkg.org/badge/superintelligenceco/hnsw.svg)](https://bloodpkg.org/pkg/superintelligenceco/hnsw/)

High-performance, SIMD-accelerated pure-**Blood** **HNSW** (Hierarchical Navigable Small World) Approximate Nearest Neighbor vector index — built for embeddings, RAG, semantic search, and vector databases with zero external dependencies.

## Why `hnsw`?

- **4x-unrolled 128-bit SIMD FMA kernels (`std.simd.f32x4.fma`) + hardware SQ8 (`std.simd.i8x16.sdot`)** — **116 ns** for a 768D `f32` dot product, **119 ns** for 768D squared L2, and **17.3 ns** for 768D `i8` SQ8 dot product (~44 billion MACs/sec on a single ARM core).
- **Flat contiguous arena architecture** — zero nested `Vec`s, zero pointer chasing during graph traversal (`vectors`, `l0_links`, `upper_links` stored flat).
- **Zero-allocation query hot path** — `Index.search_with` reuses a generation-stamped `SearchWorkspace` (O(1) reset between queries, no `memset`), verified with `@budget(max_heap_allocs: 0)` in tests.
- **High recall via Malkov & Yashunin (2018) Algorithm 4** — heuristic neighbor selection with pruned-edge recovery, tested at **>= 97% recall@10** across `L2`, `Cosine`, and `InnerProduct`.
- **Multi-core batch search** — `Index.search_batch` fans out queries lock-free across all CPU cores via `std.tasks.par_map_dynamic`.
- **Zero-capability pure core + deterministic `MemFs` persistence** — building, searching, and `to_bytes`/`from_bytes` need **zero OS capabilities**; `save`/`load` use `std.sys.Fs` and are tested on `std.sys.MemFs()`.
- **Zero external dependencies**, `0` `blood lint` findings, property-tested with `std.Tape`.

## Benchmarks

Measured on Linux `aarch64` (4-core ARM, Blood `v0.0.19 -O3` via `blood bench --samples 15`, NumPy/Python `3.9.25`, Bun `1.4.2`):

| Operation | `hnsw` (Blood `-O3` SIMD) | NumPy (C/BLAS) | Bun 1.4.2 JS | Python 3.9 |
| --- | ---: | ---: | ---: | ---: |
| 768D `sdot_i8` (SQ8 `i8x16.sdot`) | **17.3 ns** (57.7M/s) | — | — | — |
| 768D `dot_f32` (4x `f32x4.fma`) | **116.2 ns** (8.6M/s) | 1,189 ns (**10.2x slower**) | 913 ns (**7.9x slower**) | 109,552 ns (**943x slower**) |
| 768D `l2_sq_f32` (4x `f32x4.fma`) | **118.9 ns** (8.4M/s) | — | 1,149 ns (**9.7x slower**) | — |
| 5k × 128D exact k=10 search | **237.6 µs** (4,209 QPS) | 6,477 µs (**27x slower**) | 1,011 µs (**4.3x slower**) | — |
| 5k × 128D **HNSW** k=10 (`ef=64`, 0 alloc) | **51.8 µs** (**19,300 QPS / 1 core**) | 6,477 µs (**125x slower**) | 1,011 µs (**19.5x slower**) | — |

Reproduce locally:

```sh
blood check && blood lint && blood test && blood bench --samples 15
```

## Installation

```sh
# Pure zero-capability mode (build, search, batch search, to_bytes/from_bytes):
blood pkg add github:superintelligenceco/hnsw@v0.1.0

# With filesystem save/load (`Index.save` / `Index.load`):
blood pkg add github:superintelligenceco/hnsw@v0.1.0 --caps=Fs
```

## Quick Start

```blood
namespace app

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError, hnsw.HnswError } {
    let cfg = hnsw.Config.default(4u64, hnsw.Metric.Cosine)
    let idx = hnsw.Index.with_capacity(cfg, 3u64)?

    let v0: [f32; 4] = [1.0f32, 0.0f32, 0.0f32, 0.0f32]
    let v1: [f32; 4] = [0.9f32, 0.1f32, 0.0f32, 0.0f32]
    let v2: [f32; 4] = [0.0f32, 0.0f32, 1.0f32, 0.0f32]
    idx.insert(101u64, v0)?
    idx.insert(102u64, v1)?
    idx.insert(103u64, v2)?

    // Zero-allocation query loop using a reusable SearchWorkspace
    let ws = idx.workspace(64u64)
    let out: Vec<hnsw.Neighbor> = Vec.with_capacity(2u64)
    idx.search_with(v0, 2u64, 64u64, mut ws, mut out)?

    std.sys.Stdio.write_out("top1=${out[0].id} dist=${out[0].distance} top2=${out[1].id}\n")?
}
```

## API Overview

| Type / Function | Description |
| --- | --- |
| `hnsw.Metric` | `Metric.L2`, `Metric.Cosine`, `Metric.InnerProduct` |
| `hnsw.Config` | `dim`, `metric`, `m`, `ef_construction`, `seed` (`Config.default`) |
| `hnsw.Index` | `new`, `with_capacity`, `insert`, `insert_with`, `insert_batch`, `delete`, `contains`, `stats` |
| `Index.search`, `Index.search_with` | Approximate k-NN search (`search_with` is zero-alloc with `SearchWorkspace`) |
| `Index.search_batch` | Multi-core parallel batch k-NN search via `std.tasks.par_map_dynamic` |
| `Index.exact_search` | SIMD exact linear-scan k-NN |
| `Index.to_bytes`, `Index.from_bytes` | Compact little-endian binary serialization (zero OS caps) |
| `Index.save`, `Index.load` | Disk / `MemFs` persistence (`needs { std.sys.Fs }`) |
| `dot_f32`, `l2_sq_f32`, `cosine_dist_f32`, `l2_norm_f32`, `normalize_into` | Standalone 4x `f32x4.fma` SIMD distance kernels |
| `sdot_i8`, `quantize_sq8`, `sq8_dot_approx` | Hardware `i8x16.sdot` SQ8 quantization & dot kernels |

## License

MIT
