"""Task 0.5.3: same dataset as the laptop (run data-002)? Which versions? Do the tests pass?"""
import hashlib
import importlib.metadata as md
import subprocess
import sys

# content hashes of run data-002 with LF line endings (Windows writes CRLF, Linux LF)
DATA_002 = {"questions.jsonl": "dc1e83f6120e", "splits.json": "122924f1ffe2"}

subprocess.run([sys.executable, "-m", "thinkbound.data", "--config", "configs/default.yaml"], check=True)
for f, want in DATA_002.items():
    got = hashlib.sha1(open(f"runs/dev/{f}", "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:12]
    print(f, got, "MATCHES data-002" if got == want else f"DIFFERENT (data-002 has {want})")

print("git", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
      "| python", sys.version.split()[0])
for m in ["vllm", "torch", "transformers", "triton", "math-verify", "datasets", "thinkbound"]:
    try:
        v = md.version(m)
    except md.PackageNotFoundError:
        v = "MISSING"
    print(f"  {m:13s} {v}")
r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], capture_output=True, text=True)
print("tests:", r.stderr.strip().splitlines()[-1])
