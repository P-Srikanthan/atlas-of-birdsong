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
    "/content/01_extract_embeddings.py",
    "--data-dir",
    "/content",
    "--out-dir",
    "/content/out_retry",
    "--shard-size",
    "400",
    "--max-clips-per-species",
    "3",
    "--audio-workers",
    "8",
    "--skip-text",
    "--skip-photo",
    "--hf-repo",
    "Prahalad2208/atlas-of-birdsong-data",
    "--hf-prefix",
    "v1_retry",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for out_line in proc.stdout:
    print(out_line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Retry extraction failed with exit code {rc}")
