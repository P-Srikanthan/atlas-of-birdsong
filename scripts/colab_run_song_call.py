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
    "/content/05_extract_song_call.py",
    "--manifest",
    "/content/manifest_songs_calls.parquet",
    "--out-dir",
    "/content/out_sc_full",
    "--shard-size",
    "500",
    "--workers",
    "10",
    "--hf-repo",
    "Prahalad2208/atlas-of-birdsong-data",
    "--hf-prefix",
    "v2_song_call_full",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for out_line in proc.stdout:
    print(out_line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Song/call extraction failed with exit code {rc}")
