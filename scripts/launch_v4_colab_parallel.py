"""Orchestrate 3 parallel Colab L4 GPUs for v4 Perch 2.0 target-logit extraction.

Pre-provisions all N L4 GPUs, uploads scripts & installs packages immediately (even while
harvest_v4_clean.py is finishing its final species), then waits for manifest_v4_clean.parquet,
splits shards evenly across all GPUs, runs in parallel, and ALWAYS stops every GPU on exit.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def run_cmd(cmd: list[str], tag: str) -> None:
    print(f"[{tag}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        if "cuda_timer.cc" in line:
            continue
        print(f"[{tag}] {line}", end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"[{tag}] Command failed (rc={rc}): {' '.join(cmd)}")


def provision_gpu(session: str, gpu: str) -> str:
    run_cmd(["colab.exe", "new", "--gpu", gpu, "-s", session], session)
    for local_rel, remote in [
        (".env", "/content/.env"),
        ("scripts/07_extract_v4_logit_window.py", "/content/07_extract_v4_logit_window.py"),
        ("scripts/colab_run_v4_full.py", "/content/colab_run_v4_full.py"),
    ]:
        run_cmd(["colab.exe", "upload", "-s", session, local_rel, remote], session)
    run_cmd(["colab.exe", "install", "-s", session, "httpx", "kagglehub", "huggingface_hub"], session)
    return session


def run_shards_on_gpu(session: str, shard_start: int, shard_end: int) -> str:
    try:
        run_cmd(
            ["colab.exe", "upload", "-s", session, "data/manifest_v4_clean.parquet", "/content/manifest_v4_clean.parquet"],
            session,
        )
        run_cmd(
            [
                "colab.exe", "exec", "-s", session,
                "-f", "scripts/colab_run_v4_full.py",
                "--timeout", "0",
                "--env", f"SHARD_START={shard_start}",
                "--env", f"SHARD_END={shard_end}",
            ],
            session,
        )
        return f"{session}: OK [{shard_start}, {shard_end})"
    finally:
        print(f"[{session}] Stopping GPU session...", flush=True)
        subprocess.run(["colab.exe", "stop", "-s", session], check=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--gpu", type=str, default="L4")
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--reuse-session", type=str, default="")
    args = parser.parse_args()

    provisioned: list[str] = []

    try:
        if args.reuse_session:
            s = args.reuse_session
            print(f"[orch] Reusing existing GPU session {s} (restarting kernel & uploading updated scripts)...", flush=True)
            subprocess.run(["colab.exe", "restart-kernel", "-s", s], check=False)
            for local_rel, remote in [
                ("scripts/07_extract_v4_logit_window.py", "/content/07_extract_v4_logit_window.py"),
                ("scripts/colab_run_v4_full.py", "/content/colab_run_v4_full.py"),
            ]:
                run_cmd(["colab.exe", "upload", "-s", s, local_rel, remote], s)
            provisioned = [s]
        else:
            sessions = [f"v4-gpu{i+1}" for i in range(args.num_gpus)]
            print(f"[orch] Pre-provisioning {len(sessions)}x {args.gpu} GPUs in parallel...", flush=True)
            with ThreadPoolExecutor(max_workers=len(sessions)) as ex:
                futs = {ex.submit(provision_gpu, s, args.gpu): s for s in sessions}
                for fut in as_completed(futs):
                    s = futs[fut]
                    try:
                        provisioned.append(fut.result())
                        print(f"[orch] Provisioned & ready: {s}", flush=True)
                    except Exception as e:
                        print(f"[orch] Failed to provision {s}: {e}", flush=True)

        if not provisioned:
            raise RuntimeError("No Colab GPUs could be provisioned.")

        provisioned.sort()
        manifest_path = DATA_DIR / "manifest_v4_clean.parquet"
        while not manifest_path.exists():
            print("[orch] Waiting for data/manifest_v4_clean.parquet from harvest_v4_clean.py...", flush=True)
            time.sleep(10)
        # Small pause to ensure parquet write is flushed
        time.sleep(2)

        n_clips = len(pd.read_parquet(manifest_path, columns=["xc_id"]))
        num_shards = math.ceil(n_clips / args.shard_size)
        chunk = math.ceil(num_shards / len(provisioned))

        plan = []
        for i, sess in enumerate(provisioned):
            s0 = i * chunk
            s1 = min(num_shards, (i + 1) * chunk)
            if s0 < s1:
                plan.append((sess, s0, s1))
            else:
                subprocess.run(["colab.exe", "stop", "-s", sess], check=False)

        print(f"[orch] {n_clips:,} clips -> {num_shards} shards across {len(plan)}x {args.gpu}: {plan}", flush=True)

        errors = []
        with ThreadPoolExecutor(max_workers=len(plan)) as ex:
            futs = {ex.submit(run_shards_on_gpu, *p): p[0] for p in plan}
            for fut in as_completed(futs):
                sess = futs[fut]
                try:
                    res = fut.result()
                    print(f"[orch] DONE -> {res}", flush=True)
                except Exception as e:
                    print(f"[orch] ERROR in {sess}: {e}", flush=True)
                    errors.append((sess, str(e)))

        if errors:
            print(f"[orch] Finished with {len(errors)} worker error(s): {errors}", flush=True)
            sys.exit(1)
        print("[orch] All GPU workers completed and stopped cleanly!", flush=True)
    except Exception:
        for s in provisioned:
            subprocess.run(["colab.exe", "stop", "-s", s], check=False)
        raise


if __name__ == "__main__":
    main()
