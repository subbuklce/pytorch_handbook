import torch
import time

# Ensure we are using the M1 GPU (MPS)
if not torch.backends.mps.is_available():
    raise RuntimeError("MPS backend is not available. Ensure you are running on an Apple Silicon Mac.")

device = torch.device("mps")
print(f"Using Device: {device} (Apple Silicon GPU)")

# 1. Setup Matrix Parameters (Comfortable for 8GB RAM, heavy for GPU)
matrix_size = 5000
num_loops = 50

print(f"\nAllocating two {matrix_size}x{matrix_size} matrices on GPU...")
# Allocates roughly 100MB per tensor
t1 = torch.randn(matrix_size, matrix_size, dtype=torch.float32, device=device)
t2 = torch.randn(matrix_size, matrix_size, dtype=torch.float32, device=device)

print("\n--- PREPARATION STEP ---")
print("Open 'Activity Monitor' -> Click the 'CPU' or 'Memory' tab -> Press Cmd+4 to open the GPU History graph.")
print("Starting the GPU workload in 5 seconds...")
time.sleep(5)

print("\n🚀 Running GPU matrix multiplication loop...")
start_time = time.perf_counter()

for i in range(num_loops):
    # Perform the matrix multiplication on the M1 GPU
    result = torch.matmul(t1, t2)
    
    # CRITICAL FOR MAC GPU BENCHMARKING:
    # Because GPU operations are asynchronous, we must force Python to wait 
    # for the M1 GPU hardware to actually finish computing the matrix before looping.
    torch.mps.synchronize()
    
    if (i + 1) % 10 == 0:
        print(f"Completed {i + 1}/{num_loops} matrix multiplications...")

end_time = time.perf_counter()
total_duration = end_time - start_time

print("-" * 40)
print(f"Successfully calculated {num_loops} multiplications!")
print(f"Total time elapsed: {total_duration:.2f} seconds")
print(f"Average time per multiplication: {total_duration / num_loops:.4f} seconds")