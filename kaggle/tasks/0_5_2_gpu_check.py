"""Task 0.5.2: are the GPUs there, and does fp16 work?"""
import shutil
import subprocess
import urllib.request

import torch

print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
                     capture_output=True, text=True).stdout)
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | compute capability {p.major}.{p.minor}")
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    print("fp16 matmul ok:", bool(torch.isfinite(x @ x).all()))
print("disk free in /kaggle/working:", round(shutil.disk_usage("/kaggle/working").free / 2**30, 1), "GiB")
try:
    urllib.request.urlopen("https://huggingface.co", timeout=10)
    print("internet: on")
except Exception as e:  # noqa: BLE001
    print("internet: OFF (turn it on in Settings)", type(e).__name__)
