import torch
import psutil
import platform

print("="*10 + " SYSTEM RAM & CPU " + "="*10)
# System RAM
vm = psutil.virtual_memory()
total_ram = round(vm.total / (1024**3), 2)
available_ram = round(vm.available / (1024**3), 2)
print(f"Total System RAM : {total_ram} GB")
print(f"Available RAM    : {available_ram} GB")

# CPU details
print(f"Processor        : {platform.processor()}")
print(f"CPU Cores        : {psutil.cpu_count(logical=False)} Physical, {psutil.cpu_count(logical=True)} Logical")

print("\n" + "="*10 + " PYTORCH & GPU INFO " + "="*10)
print(f"PyTorch Version  : {torch.__version__}")
gpu_available = torch.backends.mps.is_available()
print(f"GPU Available    : {gpu_available}")

if gpu_available:
    gpu_name = torch.backends.mps.get_name()
    gpu_cores = torch.backends.mps.get_core_count()
    gpu_memory_gb = round(torch.mps.recommended_max_memory() / (1024**3), 2)
    gpu_allocated_gb = round(torch.mps.current_allocated_memory() / (1024**3), 4)

    print(f"GPU Name         : {gpu_name}")
    print(f"GPU Cores        : {gpu_cores}")
    print(f"GPU Memory (max) : {gpu_memory_gb} GB")
    print(f"GPU Allocated    : {gpu_allocated_gb} GB")
    print(f"GPU Vendor       : Apple")
    print(f"macOS Version    : {platform.mac_ver()[0]}")
    print(f"MPS Built        : {torch.backends.mps.is_built()}")
else:
    print("\n[!] No GPU detected.")
    print("[!] MPS not available. Ensure macOS 12.3+ and an Apple Silicon Mac with arm64 PyTorch.")
