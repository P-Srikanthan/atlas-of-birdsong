"""Download v2 adapter web assets from Hugging Face Hub into web/public/data/."""

from pathlib import Path
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
out = ROOT / "web" / "public" / "data"
out.mkdir(parents=True, exist_ok=True)

files = [
    "v2/adapter/adapter_web.json",
    "v2/adapter/aligned_audio_256_fp16.bin",
    "v2/adapter/text_embeddings_fp16.bin",
]
for rf in files:
    local = Path(
        hf_hub_download(
            repo_id="Prahalad2208/atlas-of-birdsong-data",
            filename=rf,
            repo_type="dataset",
            token=tok,
        )
    )
    target = out / Path(rf).name
    target.write_bytes(local.read_bytes())
    print(f"[sync] {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
