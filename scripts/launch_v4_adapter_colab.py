"""Upload v4 adapter dataset to HF Hub, train v4 Contrastive Adapter on Colab T4, and always stop the VM."""

from __future__ import annotations

import subprocess
from pathlib import Path
from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str]) -> None:
    print(f"[v4-adapt-orch] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def main() -> None:
    tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
    api = HfApi(token=tok)
    repo = "Prahalad2208/atlas-of-birdsong-data"
    for fn in ["v4_species.parquet", "v4_clips.parquet"]:
        p = ROOT / "data" / fn
        print(f"[v4-adapt-orch] Uploading {fn} ({p.stat().st_size / 1e6:.1f} MB) to HF Hub...", flush=True)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"v4_clean/dataset/{fn}",
            repo_id=repo,
            repo_type="dataset",
        )

    session = "v4-adapter"
    created = False
    try:
        run_cmd(["colab.exe", "new", "--gpu", "T4", "-s", session])
        created = True
        for local_rel, remote in [
            (".env", "/content/.env"),
            ("scripts/04_train_adapter_v4.py", "/content/04_train_adapter_v4.py"),
            ("scripts/colab_run_adapter_v4.py", "/content/colab_run_adapter_v4.py"),
        ]:
            run_cmd(["colab.exe", "upload", "-s", session, local_rel, remote])
        run_cmd(["colab.exe", "install", "-s", session, "huggingface_hub", "transformers"])
        run_cmd(["colab.exe", "exec", "-s", session, "-f", "scripts/colab_run_adapter_v4.py", "--timeout", "0"])
    finally:
        if created:
            print(f"[v4-adapt-orch] Stopping {session}...", flush=True)
            subprocess.run(["colab.exe", "stop", "-s", session], check=False)


if __name__ == "__main__":
    main()
