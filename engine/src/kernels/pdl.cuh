// Programmatic dependent launch (gpu.rs sets the launch attribute on sm_90+): the first statement of every
// kernel. It waits until the stream's previous grids have completed and their writes are visible, then lets the next
// kernel's blocks be scheduled, so a launch overlaps the kernel before it instead of starting after its completion.
// No-op on sm_86 and for launches without the attribute.
#pragma once
__device__ __forceinline__ void pdl_entry() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
