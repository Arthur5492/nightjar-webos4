## en
- Major streaming speedup: up to 2.2x faster FEC packet recovery (55% lower latency in release benchmarks), zero-copy Android video chunk delivery, lock-free JNI, off-thread ADPF hints, and batched multi-touch.

## desktop
- **Major FEC & streaming hot-path speedup.** Runtime AVX-512 and AVX2+GFNI SIMD FEC recovery cuts recovery time by up to 55% in release benchmarks (12.0 -> 5.4 us at 100/5 shards, 2.22x faster; 43.2 -> 22.3 us at 100/20, 1.94x faster) alongside zero-copy early video chunk batches and lock-free frame-queue batching.
- **Faster PyroWave & GPU decode pipeline.** Dead-store elimination speeds PyroWave CPU entropy decode by 17% in release benchmarks (4.59 -> 3.81 ms/MB), paired with persistent SDL GPU transfer buffers, prebuilt render states, and reused Vulkan/D3D12VA decode scratch memory.
- **Leaner Android streaming path.** Lock-free JNI readiness checks, a dedicated off-thread ADPF hints worker, unified native audio drift handling, zero-allocation Vulkan frame cleanup, and batched multi-touch keep high-refresh handhelds and phones responsive.
