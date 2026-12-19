import os
import subprocess
from huggingface_hub import hf_hub_download

for line in open("/content/.env"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

tok = os.environ["HF_TOKEN"]
repo = "Prahalad2208/atlas-of-birdsong-data"
sp_path = hf_hub_download(repo_id=repo, filename="v4_clean/dataset/v4_species.parquet", repo_type="dataset", token=tok)
cl_path = hf_hub_download(repo_id=repo, filename="v4_clean/dataset/v4_clips.parquet", repo_type="dataset", token=tok)
print(f"[colab] Downloaded v4 dataset from HF Hub: {sp_path}, {cl_path}", flush=True)

cmd = [
    "python3",
    "-u",
    "/content/04_train_adapter_v4.py",
    "--species-parquet",
    sp_path,
    "--clips-parquet",
    cl_path,
    "--out-dir",
    "/content/adapter_v4",
    "--epochs",
    "55",
    "--batch-size",
    "256",
    "--lr",
    "6e-4",
    "--hf-repo",
    repo,
    "--hf-prefix",
    "v4_clean",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for out_line in proc.stdout:
    print(out_line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"v4 adapter training failed with exit code {rc}")
