# Langusta LTX 2.5 — Pod candidate

Independent branch `feature/pod`. Based on the immutable HF-cache image
`hf-cache-sha-d30615b7a09dfa8d75dc1dbd6a6ed633b502fb12`.
The original Serverless branch/image/endpoint are not changed.

## Deploy a test Pod (RTX PRO 6000 96 GB)

- Image: `ghcr.io/zybirt/langusta-ltx-25:pod-test`.
  Prefer the immutable `pod-sha-<commit>` after the first build.
- Container Disk: 30 GB (ephemeral ComfyUI workspace).
- **Volume Disk: 80 GB; mount path `/runpod-volume`**. Do not select the
  old regional Network Volume. Local Volume Disk survives Stop, not Terminate.
- Expose HTTP port 8000, not ComfyUI port 8188. Use the RunPod HTTPS proxy.
  Leave Docker start command empty (image entrypoint handles boot).
- Environment: `POD_API_TOKEN` (random secret, at least 32 characters),
  `HF_TOKEN` (read token for private model repo).
- Defaults: `HF_MODEL_REPO=zybirt/langusta-models`,
  `HF_MODEL_REVISION=d066e5a5334fea4ed49e890668d80b41f5fc3f03`,
  `COMFYUI_EXTRA_ARGS=--disable-mmap`,
  `FORGEHUB_ENDPOINT_NAME=LTX 2.5` (inherited handler default),
  `S3_OUTPUT_PREFIX=pod-outputs`.
- Never expose the API token or HF token in logs, source control, or client-side
  browser code. Use only a trusted backend; raw graphs and input URLs are
  intentional privileged capabilities. This candidate is not a public multi-tenant API.

First start downloads models into the Pod's own local persistent HF cache;
subsequent starts reuse the pinned snapshot if all manifest files exist.
This is NOT native RunPod Serverless Model Caching. GPU time is billed
during the Pod's model download. Stop releases the GPU; the next start
may lack GPU capacity. The cache is not shared with Serverless.

## API smoke test

Let BASE be the HTTPS proxy URL (e.g. https://POD_ID-8000.proxy.runpod.net).
Use the Pod token, not a RunPod API key. Routes also accept
`/v2/langusta-pod/run`, etc. This is a lightweight compatible subset,
not an implementation of RunPod's complete API.

    curl -H "Authorization: Bearer $POD_API_TOKEN" "$BASE/health"
    curl -H "Authorization: Bearer $POD_API_TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"input":{"action":"health"}}' "$BASE/runsync"

Wait until comfyui is ready, then send the same `{"input":{...}}` generation
payload used with Serverless:

    curl -H "Authorization: Bearer $POD_API_TOKEN" \
      -H "Content-Type: application/json" \
      --data-binary @job.json "$BASE/run"
    curl -H "Authorization: Bearer $POD_API_TOKEN" "$BASE/status/JOB_ID"

`/runsync` waits up to 55 seconds; poll the returned ID if still running.
`/run` is preferred for generation. One job at a time; uses the existing
handler and returns its outputs/texts with status and timing. Existing
`s3Config` is passed through. Do not delete the old S3 volume until its
input/output dependencies are migrated. Queue/results are ephemeral and
lost on restart; results expire after an hour or earlier when the 64-job
capacity is reached. Download them promptly. No cancel route, autoscaling,
automatic idle stop, or durable queue in this test version. If generation
times out, restart the Pod before submitting further jobs.
Monitor container disk usage (ComfyUI media and job results use local disk).
Do not use the test Pod for unattended production. Run the exact same
workload on both endpoints for a meaningful cost comparison.
