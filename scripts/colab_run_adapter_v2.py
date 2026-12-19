import os
import subprocess
from huggingface_hub import hf_hub_download

for line in open("/content/.env"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

sp_path = hf_hub_download(
    repo_id="Prahalad2208/atlas-of-birdsong-data",
    filename="v2/v2_species.parquet",
    repo_type="dataset",
    token=os.environ["HF_TOKEN"],
)
cl_path = hf_hub_download(
    repo_id="Prahalad2208/atlas-of-birdsong-data",
    filename="v2/v2_clips.parquet",
    repo_type="dataset",
    token=os.environ["HF_TOKEN"],
)

cmd = [
    "python3",
    "-u",
    "/content/04_train_adapter_v2.py",
    "--species-parquet",
    sp_path,
    "--clips-parquet",
    cl_path,
    "--out-dir",
    "/content/adapter_v2",
    "--epochs",
    "45",
    "--batch-size",
    "256",
    "--hf-repo",
    "Prahalad2208/atlas-of-birdsong-data",
    "--hf-prefix",
    "v2",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for out_line in proc.stdout:
    print(out_line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"v2 adapter training failed with exit code {rc}")
