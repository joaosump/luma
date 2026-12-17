# Benchmarks

Standalone programs that measure the hardware limits the engine's design depends on. Each file's header comment
describes it.

| File | Measures | Build and run |
|---|---|---|
| `m1f_exact_bench.cu` | the EXL3 dense decode GEMV (`m1f_gemv_12`) against a frozen copy of the unpipelined kernel: every output bit at every production shape and split, and both kernels' times with L2 scrubbed | header comment (`nvcc -std=c++17 -O3 -arch=sm_86 m1f_exact_bench.cu`, on an otherwise idle GPU) |
| `membw.c` | RAM read bandwidth, AVX2 streaming loads on 1-20 threads | `gcc -O3 -mavx2 -fopenmp membw.c -o membw && ./membw [GB]` (buffer size, default 8) |
| `pcie.cu` | host-to-device bandwidth per GPU (pinned, 64 MB and 10 MB transfers, one and both GPUs at once), empty-kernel and CUDA-graph launch latency | `nvcc -O3 -arch=sm_86 pcie.cu -o pcie && ./pcie` |
| `qdot.c` | CPU expert matvec throughput (weight bytes streamed per second) for candidate low-bit formats: q2, q2s, tq1, q8, AVX2 + AVX-VNNI | `gcc -O3 -march=native -fopenmp qdot.c -o qdot && ./qdot` |
| `router_topk_exact.cu` | the router's top-k one thread per expert (`router_topk_par`, `router_publish_par`) against the one-warp kernels: every pick, weight and exchange byte over random and edge rows (ties, ±0, -inf, NaN, bonus vectors), and their launch times | header comment (`nvcc -std=c++17 -O3 --prec-div=true --prec-sqrt=true -arch=sm_86 router_topk_exact.cu`, on an otherwise idle GPU) |

Adjust `-arch` to the GPU. The engine's own CPU kernels have a benchmark too: `cpubench` (see
[development](../docs/development.md#command-line-tools)).
