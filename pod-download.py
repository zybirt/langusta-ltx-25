"""Populate the Pod's own persistent HF cache before invoking shared prep."""
import os
import re
from pathlib import Path
from huggingface_hub import snapshot_download

repo = os.environ["HF_MODEL_REPO"]
revision = os.environ["HF_MODEL_REVISION"]
if not re.fullmatch(r"[0-9a-f]{40}", revision):
    raise SystemExit("HF_MODEL_REVISION must be a full commit SHA")
if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
    raise SystemExit("Invalid HF_MODEL_REPO")
cache = Path(os.environ["HF_HUB_CACHE"])
snapshot = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
manifest = Path("/opt/serverless/models-manifest.txt")
required = [Path(row.split("\t")[0]) / row.split("\t")[1]
            for row in manifest.read_text().splitlines()
            if row.strip() and not row.startswith("#")]
def complete():
    return all((snapshot / path).is_file() and (snapshot / path).stat().st_size > 0
               for path in required)
if not complete():
    print(f"[pod-cache] downloading pinned models {repo}@{revision}", flush=True)
    snapshot_download(repo_id=repo, revision=revision, cache_dir=str(cache),
                      token=os.environ.get("HF_TOKEN") or None,
                      allow_patterns=["*.safetensors", "*.onnx", "*.trt"])
if not complete():
    raise SystemExit("Required model files missing after download")
print(f"[pod-cache] ready: {snapshot}", flush=True)
