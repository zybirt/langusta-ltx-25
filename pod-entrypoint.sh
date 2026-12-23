#!/bin/bash
set -euo pipefail
: "${POD_API_TOKEN:?Set a strong POD_API_TOKEN in the Pod environment}"
if [ "${#POD_API_TOKEN}" -lt 32 ]; then
    echo "POD_API_TOKEN must have at least 32 characters" >&2
    exit 1
fi
# Do not silently download 47 GB onto an ephemeral container disk.
if ! mountpoint -q /runpod-volume; then
    echo "Mount a persistent Volume Disk at /runpod-volume (recommend 80 GB)." >&2
    exit 1
fi
export MODEL_SOURCE=hf_cache VOLUME_AUTOPOPULATE=false
export HF_HOME=/runpod-volume/huggingface-cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
# Uses the pinned HF repo, not the legacy manifest URLs.
python3 -u /opt/serverless/pod-download.py
exec /opt/serverless/pod-prep.sh
