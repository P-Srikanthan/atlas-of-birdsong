import os
import subprocess

for line in open("/content/.env"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

cmd = [
    "python3",
    "-u",
    "/content/07_extract_v4_logit_window.py",
    "--manifest",
    "/content/manifest_v4_smoke50.parquet",
    "--out-dir",
    "/content/out_v4_smoke50",
    "--shard-size",
    "500",
    "--workers",
    "12",
    "--batch-size",
    "64",
    "--hf-repo",
    "Prahalad2208/atlas-of-birdsong-data",
    "--hf-prefix",
    "v4_smoke50",
    "--compare-v3-window",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for out_line in proc.stdout:
    print(out_line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"v4 smoke50 extraction failed with exit code {rc}")
