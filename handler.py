"""RunPod serverless handler for the LTX 2.5 ComfyUI stack.

Boots ComfyUI once per worker, then each job picks a workflow template by name,
patches its widgets (prompt / vl_preset / duration / size), uploads any input
media, queues the prompt, and returns the produced media as base64.

Job input:
  {
    "workflow": "LTX25-Loop-ABCBA.json",           # synced from ForgeHub at boot
    "prompt":   "...",                             # caller-authored prompt text
    "seconds":  5,                                 # 5 | 10 | 20
    "images":   ["https://... or base64"],         # optional, fills LoadImage nodes in id order
    "audio_url": "https://langusta.app/...wav",    # optional Director lipsync
    "audio_file": "dialogue.wav",                 # alternative to audio_url, under audio directory
    "lipsync": true, "auto_duration": true, "audio_start": 0.25, "audio_end_padding": 0.25,
    "first_frame": "https://...", "last_frame": "https://...", "loop": true,  # optional Director guides
    "enhance":  false,                             # optional, enhancement disabled
    "image_size": "1344x768",                      # optional explicit size
    "upscale": true, "rife": true,                 # post chain toggles
    "upscale_model": "2xLexicaRRDBNet",            # optional overrides
    "upscale_target": "2K"
  }

The I2VA-T2VA template serves both modes: images present → I2V,
no images → text-only with the image re-injections dropped (T2V). The "Switch to Text to Video?" boolean carries the mode on canvas.
"""

import asyncio
import base64
import glob
import io
import math
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import urllib.error
import urllib.parse
import uuid
from pathlib import Path

import runpod

COMFY_DIR = os.environ.get("COMFYUI_DIR", "/workspace/runpod-slim/ComfyUI")
COMFY_URL = "http://127.0.0.1:8188"
WORKFLOWS_DIR = Path(os.environ.get("WORKFLOWS_DIR", "/opt/workflows"))
JOB_TIMEOUT_S = int(os.environ.get("JOB_TIMEOUT_S", "1800"))

# Workflows boot-synced from the ForgeHub repo override the baked copies, so a
# workflow edit lands at the next cold boot without rebuilding the image.
FH_REPO = os.environ.get("FORGEHUB_REPO", "huchukato/ForgeHub")
FH_BRANCH = os.environ.get("FORGEHUB_BRANCH", "main")
FH_ENDPOINT = os.environ.get("FORGEHUB_ENDPOINT_NAME", "LTX 2.5")
WF_SYNC_DIR = Path(os.environ.get("WF_SYNC_DIR", "/tmp/forgehub-workflows"))
WF_SYNC_MANIFEST = WF_SYNC_DIR / ".manifest"

# Output delivery: base64 inline under these limits, S3 offload above them.
# RunPod's job-done callback drops results over ~20MB, so keep headroom.
INLINE_MAX = int(os.environ.get("OUTPUT_INLINE_MAX_MB", "10")) * 1024 * 1024
INLINE_BUDGET = int(os.environ.get("OUTPUT_INLINE_BUDGET_MB", "15")) * 1024 * 1024
S3_PREFIX = os.environ.get("S3_OUTPUT_PREFIX", "outputs")

# serverless-entrypoint.sh materializes ComfyUI and populates the volume in a
# background subshell so this worker registers immediately; ComfyUI boot waits
# for the prep-done marker it drops. Set COMFY_PREP_TIMEOUT_S=0 to skip the wait
# (e.g. running handler.py directly without the entrypoint).
PREP_DONE = os.environ.get("PREP_DONE", "/tmp/comfy-prep.done")
PREP_TIMEOUT_S = int(os.environ.get("COMFY_PREP_TIMEOUT_S", "900"))


def _http(path, payload=None, timeout=30):
    url = COMFY_URL + path
    try:
        if payload is None:
            return urllib.request.urlopen(url, timeout=timeout).read()
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout).read()
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"ComfyUI {path} → HTTP {e.code}: {body}") from e


_BOOT_DONE = threading.Event()
_BOOT_ERR = None


def _report_boot_log(log_path, reason):
    # The child process writes to a local file, not RunPod's console. Expose a
    # bounded tail on startup failure so the actual error survives scale-to-zero.
    print(f"[handler] ComfyUI startup diagnostic: {reason}", flush=True)
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 32768))
            tail = f.read().decode("utf-8", errors="replace")
        for line in tail.splitlines()[-100:]:
            print(f"[comfy-boot] {line}", flush=True)
    except OSError as exc:
        print(f"[handler] unable to read ComfyUI boot log: {exc}", flush=True)


def _boot_comfy():
    # Extra flags come from COMFYUI_EXTRA_ARGS (space-separated). Keep the
    # default empty: --fast/--use-sage-attention/--async-offload corrupt the
    # int8-convrot stacks (flat garbage output).
    cmd = [
        "python3", "-u", "main.py",
        "--listen", "127.0.0.1", "--port", "8188",
        "--disable-auto-launch",
        # triton kernels (kitchen) — safe on the int8-convrot stacks (NOT in the
        # corruption list, and the pods run these same models with it) — the
        # sage/fast/async-offload flags stay out, those corrupt the quantized
        # weights into flat garbage.
        "--enable-triton-backend",
    ] + os.environ.get("COMFYUI_EXTRA_ARGS", "").split()
    log_path = "/workspace/comfy.log"
    print(f"[handler] booting ComfyUI from {COMFY_DIR}; "
          f"python={shutil.which('python3')}; prep_done={os.path.exists(PREP_DONE)}; "
          f"workspace_free_gib={shutil.disk_usage('/workspace').free / 2**30:.1f}", flush=True)
    with open(log_path, "ab", buffering=0) as comfy_log:
        proc = subprocess.Popen(cmd, cwd=COMFY_DIR, stdout=comfy_log, stderr=subprocess.STDOUT)
    started = time.monotonic()
    deadline = started + 600
    next_report = started + 30
    last_error = "no readiness response"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _report_boot_log(log_path, f"process exited with code {proc.returncode}")
            raise RuntimeError(f"ComfyUI exited during boot (code {proc.returncode})")
        try:
            _http("/system_stats", timeout=5)
            print(f"[handler] ComfyUI ready after {time.monotonic() - started:.1f}s", flush=True)
            return proc
        except Exception as exc:
            last_error = str(exc)
            now = time.monotonic()
            if now >= next_report:
                _report_boot_log(log_path, f"waiting {now - started:.0f}s; readiness: {last_error}")
                next_report = now + 60
            time.sleep(2)
    _report_boot_log(log_path, f"600s timeout; last readiness error: {last_error}")
    raise RuntimeError("ComfyUI did not become ready in 600s")


def _sync_workflows():
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{FH_REPO}/git/trees/{FH_BRANCH}?recursive=1",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "forgehub-worker"})
        tree = json.loads(urllib.request.urlopen(req, timeout=60).read())
        raw = lambda p: f"https://raw.githubusercontent.com/{FH_REPO}/{FH_BRANCH}/{urllib.parse.quote(p, safe='/')}"
        wanted = []
        for entry in sorted(tree.get("tree", []), key=lambda e: e["path"]):
            mp = entry["path"]
            if not (mp.startswith("workflows/") and mp.endswith(".meta.json")):
                continue
            meta = json.loads(urllib.request.urlopen(raw(mp), timeout=60).read())
            if meta.get("endpoint_name") == FH_ENDPOINT:
                rf = str(meta.get("remote_file") or "").strip()
                wanted.append(mp.rsplit("/", 1)[0] + "/" + rf if rf.endswith(".json")
                              else mp[:-len(".meta.json")] + ".json")
        WF_SYNC_DIR.mkdir(parents=True, exist_ok=True)
        names = set()
        for wp in wanted:
            name = Path(wp).name
            tmp = WF_SYNC_DIR / f"{name}.tmp"
            tmp.write_bytes(urllib.request.urlopen(raw(wp), timeout=120).read())
            os.replace(tmp, WF_SYNC_DIR / name)
            names.add(name)
        if WF_SYNC_MANIFEST.is_file():
            for stale in set(WF_SYNC_MANIFEST.read_text().split()) - names:
                (WF_SYNC_DIR / stale).unlink(missing_ok=True)
        WF_SYNC_MANIFEST.write_text("\n".join(sorted(names)) + "\n")
        print(f"[handler] workflow sync: {sorted(names)}", flush=True)
    except Exception as exc:
        print(f"[handler] workflow sync failed: {exc}", flush=True)


def _wait_prep():
    deadline = time.time() + PREP_TIMEOUT_S
    while not os.path.exists(PREP_DONE) and time.time() < deadline:
        time.sleep(2)
    if os.environ.get("MODEL_SOURCE") == "hf_cache":
        if not os.path.exists(PREP_DONE) or os.path.exists(PREP_DONE + ".failed"):
            raise RuntimeError("HF cache preparation failed or timed out; inspect [hf-cache] worker logs")


def _boot_in_bg():
    # ComfyUI boots on a daemon thread so the runpod handler is live (and the
    # `health` action answers) even while ComfyUI is still starting — or on
    # machines where it can't start at all (e.g. Hub test pods without the
    # network volume). Real jobs wait on _BOOT_DONE via _ensure_comfy().
    global _BOOT_ERR
    try:
        _sync_workflows()
        _wait_prep()
        _boot_comfy()
    except Exception as exc:
        _BOOT_ERR = exc
        print(f"[handler] ComfyUI boot failed: {exc}", flush=True)
    finally:
        _BOOT_DONE.set()


async def _ensure_comfy():
    await asyncio.to_thread(_BOOT_DONE.wait)
    if _BOOT_ERR is not None:
        raise RuntimeError(f"ComfyUI failed to boot: {_BOOT_ERR} (see /workspace/comfy.log)")


def _retry_download(read):
    """Retry transient network errors, not invalid input or permanent HTTP errors."""
    for attempt in range(3):
        try:
            return read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def _media_bytes(value):
    if isinstance(value, str) and value.startswith("http"):
        def read():
            with urllib.request.urlopen(value, timeout=120) as response:
                return response.read()
        return _retry_download(read)
    return base64.b64decode(value)


# Langusta: opt-in external audio for Director only. Existing params-based
# requests are unchanged. Restrict new downloads to operator-trusted hosts.
_AUDIO_MAX_BYTES = 10 * 1024 * 1024
_AUDIO_MAX_SECONDS = 20


class _NoAudioRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("audio_url redirects are not allowed")


def _read_audio_source(job):
    url, file = job.get("audio_url"), job.get("audio_file")
    if bool(url) == bool(file):
        raise ValueError("Supply exactly one of audio_url or audio_file")
    if url:
        if not isinstance(url, str):
            raise ValueError("audio_url must be a URL string")
        p = urllib.parse.urlsplit(url)
        hosts = {h.strip().lower() for h in os.environ.get(
            "LANGUSTA_AUDIO_HOSTS", "langusta.app").split(",") if h.strip()}
        if (p.scheme != "https" or p.hostname not in hosts or p.username
                or p.password or p.port not in (None, 443) or p.fragment):
            raise ValueError("audio_url must be HTTPS on a trusted audio host")
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoAudioRedirect())
        def read():
            with opener.open(url, timeout=30) as response:
                return response.read(_AUDIO_MAX_BYTES + 1)
        data = _retry_download(read)
    else:
        if not isinstance(file, str):
            raise ValueError("audio_file must be a path string")
        root = Path(os.environ.get("LANGUSTA_AUDIO_DIR", "/runpod-volume/audio")).resolve()
        path = (root / file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("audio_file must be a regular file inside the audio directory")
        with path.open("rb") as f:
            data = f.read(_AUDIO_MAX_BYTES + 1)
    if not data or len(data) > _AUDIO_MAX_BYTES:
        raise ValueError("Audio must be nonempty and at most 10 MiB")
    return data


def _audio_seconds(data):
    # Director already uses PyAV to decode the same in-memory audio. Count
    # decoded samples rather than trusting duration metadata in MP3 headers.
    import av
    seconds = 0.0
    with av.open(io.BytesIO(data)) as container:
        if not set(container.format.name.split(",")).intersection({"wav", "mp3"}):
            raise ValueError("Only WAV and MP3 audio are supported")
        if not container.streams.audio:
            raise ValueError("No audio stream found")
        for frame in container.decode(container.streams.audio[0]):
            seconds += frame.samples / frame.sample_rate
            if seconds > _AUDIO_MAX_SECONDS + 1e-6:
                raise ValueError("Audio exceeds 20 seconds")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Audio contains no decodable samples")
    return seconds


def _director_audio_frames(job):
    """Resolve first/last references without changing the existing images API."""
    images = job.get("images", [])
    if not isinstance(images, list) or len(images) > 2:
        raise ValueError("External audio requires one or two reference images")
    if any(not isinstance(v, str) or not v.strip() for v in images):
        raise ValueError("Reference images must be nonempty URL or base64 strings")
    first = job.get("first_frame")
    last = job.get("last_frame")
    for key, value in (("first_frame", first), ("last_frame", last)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a nonempty URL or base64 string")
    if images and first is not None and first != images[0]:
        raise ValueError("first_frame conflicts with images[0]")
    if len(images) == 2 and last is not None and last != images[1]:
        raise ValueError("last_frame conflicts with images[1]")
    first = first if first is not None else (images[0] if images else None)
    last = last if last is not None else (images[1] if len(images) == 2 else None)
    if first is None:
        raise ValueError("External audio requires a first reference image")
    loop = job.get("loop", False)
    if not isinstance(loop, bool):
        raise ValueError("loop must be a boolean")
    if loop:
        if last is not None and last != first:
            raise ValueError("loop=true requires the last reference to match the first")
        last = first
    return first, last


def _prepare_director_audio(job, graph):
    """Opt-in Director lipsync with optional final frame conditioning."""
    if not (job.get("audio_url") or job.get("audio_file") or job.get("lipsync")):
        if any(k in job for k in ("first_frame", "last_frame", "loop")):
            raise ValueError("first_frame, last_frame and loop currently require Director external audio")
        return job, None
    if job.get("lipsync") is False:
        raise ValueError("External audio requires lipsync enabled")
    if not any(n.get("class_type") == "LTXDirector" for n in graph.values()):
        raise ValueError("External audio requires the LTX Director workflow")
    first, last = _director_audio_frames(job)
    if job.get("segment_seconds"):
        raise ValueError("segment_seconds is not supported with external audio")
    fps = job.get("fps", 24)
    if fps != 24:
        raise ValueError("External audio currently supports 24 FPS only")
    delay = float(job.get("audio_start", 0.25))
    padding = float(job.get("audio_end_padding", 1.0 if last is not None else 0.25))
    if not math.isfinite(delay) or not 0 <= delay <= 5:
        raise ValueError("audio_start must be between 0 and 5 seconds")
    if not math.isfinite(padding) or not 0 <= padding <= 5:
        raise ValueError("audio_end_padding must be between 0 and 5 seconds")
    data = _read_audio_source(job)
    duration = _audio_seconds(data)
    # Round up each component to preserve the requested minimum pauses and
    # never trim speech. Director itself rounds video length to 8n+1.
    start_frame = math.ceil(delay * fps - 1e-6)
    audio_frames = math.ceil(duration * fps - 1e-6)
    padding_frames = math.ceil(padding * fps - 1e-6)
    needed = start_frame + audio_frames + padding_frames
    if job.get("auto_duration") is True or job.get("seconds") is None:
        requested = needed
    else:
        seconds = float(job["seconds"])
        if not math.isfinite(seconds) or not 0 < seconds <= 20:
            raise ValueError("seconds must be greater than 0 and at most 20")
        requested = math.ceil(seconds * fps - 1e-6)
        if requested < needed:
            raise ValueError("Requested duration does not fit audio and pauses")
    if requested > 20 * fps:
        raise ValueError("External audio and pauses must fit within 20 seconds")
    frames = ((max(1, requested) - 1 + 7) // 8) * 8 + 1
    if last is not None and frames < 9:
        raise ValueError("First/last frame conditioning requires at least 9 frames")
    # Keep a single starting image for the legacy patch pass; the timeline
    # builder inserts the final reference explicitly at the last pixel frame.
    job = dict(job, seconds=frames / fps, fps=fps, images=[first], last_frame=last)
    print(f"[handler] external audio: {duration:.3f}s; start={start_frame} frames; "
          f"speech={audio_frames}; trailing={frames-start_frame-audio_frames}; "
          f"video={frames} frames ({frames/fps:.3f}s)", flush=True)
    job.setdefault("enhance", False)
    job.setdefault("upscale", False)
    job.setdefault("rife", False)
    job.setdefault("image_size", "768x1344")
    return job, {"start": start_frame, "length": audio_frames,
                 "audioB64": base64.b64encode(data).decode("ascii")}


def _upload(filename, data):
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        COMFY_URL + "/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return resp.get("name", filename)


def _load_workflow(name):
    """Workflow templates must be saved in ComfyUI *API format* (Export API),
    where every node is keyed by id and inputs carry widget names — the UI
    format's positional widgets_values can't be patched reliably."""
    dirs = [d for d in ([WF_SYNC_DIR, WORKFLOWS_DIR] if WF_SYNC_MANIFEST.is_file() else [WORKFLOWS_DIR]) if d.is_dir()]
    for base in dirs:
        path = base / name
        if not path.is_file():
            path = base / f"{name}.json"
        if path.is_file():
            break
    else:
        raise RuntimeError(f"workflow template not found: {name} (available: {sorted(p.name for d in dirs for p in d.glob('*.json'))})")
    wf = json.loads(path.read_text())
    if "nodes" in wf:
        raise RuntimeError(f"{name} is a UI-format graph; re-export it with 'Export API' so widgets are named")
    return wf


def _job_style_text(job):
    style_raw = str(job.get("style") or "").strip()
    return re.sub(r"^\[[^\]]*\]\s*-\s*", "", style_raw) if style_raw and style_raw != "None" else ""


def _patch(prompt, job):
    base = re.sub(r"[^\w.-]+", "-", str(job.get("job_name") or f"job_{uuid.uuid4().hex[:8]}")).strip("-")
    # I2VA-T2VA: the "Switch to Text to Video?" boolean chain bypasses the two
    # LTXVImgToVideoInplace re-injections. With images the graph runs as baked
    # (I2V); without, the image chain (loader → ImageInfo → resize → preprocess
    # → both re-injections) is dead weight with required inputs ComfyUI would
    # reject — drop it and rewire each re-injection's consumers to its latent
    # source, so T2V runs the QwenVL text-only on clean latents.
    bypass_srcs = set()
    for node in prompt.values():
        if node.get("class_type") == "LTXVImgToVideoInplace":
            bp = node.get("inputs", {}).get("bypass")
            if isinstance(bp, list) and bp:
                bypass_srcs.add(str(bp[0]))
    job_images = job.get("images") or []
    has_images = bool(job_images)
    if has_images:
        images = [_upload(f"{base}_{i}.png", _media_bytes(v)) for i, v in enumerate(job_images)]
    elif bypass_srcs:
        images = []
    else:
        images = []
    video_name = None
    if job.get("video"):
        video_name = _upload(f"{base}.mp4", _media_bytes(job["video"]))

    for nid, node in prompt.items():
        if nid not in bypass_srcs or node.get("class_type") != "PrimitiveBoolean":
            continue
        inp = node.setdefault("inputs", {})
        if isinstance(inp.get("value"), bool):
            inp["value"] = not has_images

    # Fill the loaders in TEMPORAL order: each PixaromaLoadImageMini chains
    # resize → LTXVPreprocess → LTXVAddGuide, and the guide's frame_idx is the
    # slot's position in the video (−1 sorts last). With exactly one image per
    # slot it fills 1:1; with the pose-loop shape (n slots, (n+1)/2 stills) it
    # mirrors the sequence — A,B,C into 5 slots → A,B,C,B,A; anything else
    # cycles, which also turns a single still into a closed A→A loop.
    def _slot_order():
        by_id = {str(k): v for k, v in prompt.items()}

        def _follow(src_id, want):
            for nid, n in by_id.items():
                if n.get("class_type") != want:
                    continue
                for v in n.get("inputs", {}).values():
                    if isinstance(v, list) and v and str(v[0]) == src_id:
                        return nid
            return None

        def _frame_idx(loader_id):
            nid = _follow(loader_id, "ResizeImageMaskNode") or _follow(loader_id, "LTXVPreprocess")
            if nid is None:
                return float("inf")
            nid = _follow(nid, "LTXVPreprocess") or nid
            nid = _follow(nid, "LTXVAddGuide")
            if nid is None:
                return float("inf")
            idx = by_id[nid].get("inputs", {}).get("frame_idx")
            return idx if isinstance(idx, int) and idx >= 0 else float("inf")

        return sorted((nid for nid, n in by_id.items() if "LoadImage" in n.get("class_type", "")), key=_frame_idx)

    slots = _slot_order()
    mapping = {}
    if len(images) == len(slots):
        mapping = dict(zip(slots, images))
    elif len(slots) == 2 * len(images) - 1 and len(images) > 1:
        seq = [images[i] if i < len(images) else images[2 * len(images) - 2 - i] for i in range(len(slots))]
        mapping = dict(zip(slots, seq))
    elif images:
        mapping = {lid: images[i % len(images)] for i, lid in enumerate(slots)}

    user_prompt = "\n".join(x for x in (_job_style_text(job), str(job.get("prompt") or "")) if x.strip()) or None
    for nid, node in prompt.items():
        ct = node.get("class_type", "")
        inp = node.get("inputs", {})

        if "LoadImage" in ct and nid in mapping:
            inp["image"] = mapping[nid]
            if "LoadImageMiniState" in inp:
                inp["LoadImageMiniState"] = mapping[nid]
            if "LoadImagePixState" in inp:
                try:
                    state = json.loads(inp["LoadImagePixState"])
                    state["orig_name"] = mapping[nid]
                    inp["LoadImagePixState"] = json.dumps(state)
                except Exception:
                    inp.pop("LoadImagePixState", None)
        elif "LoadVideo" in ct and video_name:
            # core LoadVideo takes "file"; VHS_LoadVideo takes "video"
            inp["file" if ct == "LoadVideo" else "video"] = video_name
        if user_prompt is not None and "prompt" in inp and not isinstance(inp["prompt"], list):
            inp["prompt"] = user_prompt
        if user_prompt is not None and "prompt_text" in inp and not isinstance(inp["prompt_text"], list):
            inp["prompt_text"] = user_prompt
        if user_prompt is not None and ct == "StringConcatenate" and "string_a" in inp and not isinstance(inp["string_a"], list):
            inp["string_a"] = user_prompt
        if job.get("vl_preset"):
            for wkey in ("preset_prompt", "enhancement_style"):
                if wkey in inp:
                    inp[wkey] = job["vl_preset"]
        if "passthrough" in inp:
            inp["passthrough"] = job.get("enhance") is False
        if job.get("seconds"):
            sec = int(job["seconds"])
            if "duration" in inp and not isinstance(inp["duration"], list):
                inp["duration"] = f"{sec}s"
    if job.get("seconds"):
        # Video length: the duration PrimitiveInt only — its value is ≤ 20
        # (fps 25 and the 352+ px dims stay clear of the range), so a blanket
        # PrimitiveInt rewrite cannot touch width/height/fps.
        sec = int(job["seconds"])
        for node in prompt.values():
            if node.get("class_type") != "PrimitiveInt":
                continue
            v = node.get("inputs", {}).get("value")
            if isinstance(v, int) and 0 < v <= 20:
                node["inputs"]["value"] = sec
    # Loaders left on their template value (fewer uploads than loaders, or a
    # T2V job on the I2V graph) would fail validation — drop them, then
    # iterate to a fixpoint: unlink references to the dead; image-chain nodes
    # (resize / preprocess / img-to-video) keep widget inputs so they never
    # reach zero-input and are declared dead once their image link is gone.
    # A dropped LTXVImgToVideoInplace forwards its own latent input to its
    # consumers — its bypass boolean survives as a harmless orphan.
    uploaded = set(images)
    CHAIN_NODES = ("ResizeImageMaskNode", "LTXVPreprocess", "LTXVImgToVideoInplace")
    while True:
        dead = [nid for nid, n in prompt.items()
                if ("LoadImage" in n.get("class_type", "")
                    and n.get("inputs", {}).get("image") not in uploaded)
                or ("LoadVideo" in n.get("class_type", "")
                    and n.get("inputs", {}).get("file" if n.get("class_type") == "LoadVideo" else "video") != video_name)
                or (n.get("class_type") in CHAIN_NODES
                    and not any(k in ("image", "input") for k in n.get("inputs", {})))
                or not n.get("inputs")]
        if not dead:
            break
        for nid in dead:
            n = prompt.pop(nid)
            src = n.get("inputs", {}).get("latent")
            for o in prompt.values():
                for k in [k for k, v in o.get("inputs", {}).items()
                          if isinstance(v, list) and v and v[0] == nid]:
                    if n.get("class_type") == "LTXVImgToVideoInplace" and isinstance(src, list):
                        o["inputs"][k] = src
                    elif k == "filename_prefix":
                        # A required widget fed by a dropped chain node (e.g.
                        # PixaromaImageInfo) — fall back to the job name.
                        o["inputs"][k] = base
                    else:
                        del o["inputs"][k]
    # Post-processing toggles: the graph chain is  save.images <- rife.frames
    # <- upscale.images <- VAEDecode.  upscale=false rewires rife.frames to the
    # decoder output; rife=false rewires save.images to rife's own source.
    upscaler = next((n for n in prompt.values() if "upscaler_trt_model" in n.get("inputs", {})), None)
    rife = next((n for n in prompt.values() if "rife_trt_model" in n.get("inputs", {})), None)
    saver = next((n for n in prompt.values()
                  if isinstance(n.get("inputs", {}).get("images"), list)
                  and n["inputs"]["images"]
                  and rife is not None
                  and n["inputs"]["images"][0] == next(k for k, v in prompt.items() if v is rife)), None) if rife else None
    if not job.get("upscale", True) and upscaler is not None and rife is not None:
        rife["inputs"]["frames"] = upscaler["inputs"]["images"]
    if not job.get("rife", True) and rife is not None and saver is not None:
        saver["inputs"]["images"] = rife["inputs"]["frames"]
        # The VHS saver bakes 50 (the RIFE'd rate) — halve it. CreateVideo takes
        # fps as a LINK from the math node (the pre-RIFE rate): leave it alone.
        if "frame_rate" in saver["inputs"] and not isinstance(saver["inputs"]["frame_rate"], list):
            saver["inputs"]["frame_rate"] = saver["inputs"]["frame_rate"] // int(rife["inputs"].get("multiplier", 2) or 2)
    # Upscaler model / target overrides — the loader node feeds "upscaler_trt_model".
    upscaler_loader = next((n for n in prompt.values()
                            if n.get("class_type", "").endswith("LoadUpscalerTensorrtModel")), None)
    if upscaler_loader is not None and job.get("upscale_model"):
        upscaler_loader["inputs"]["model"] = job["upscale_model"]
    # Stage-2 latent upscaler: "spatial" (detail) or "temporal" (motion
    # coherence) — accepts the short name or the full model filename.
    latent_loader = next((n for n in prompt.values()
                          if n.get("class_type") == "LatentUpscaleModelLoader"), None)
    if latent_loader is not None and job.get("latent_upscaler"):
        v = str(job["latent_upscaler"])
        latent_loader["inputs"]["model_name"] = (
            v if v.endswith(".safetensors")
            else f"ltx-2.5-latent-{v}-upscaler-x2-bf16-1.0.safetensors")
    if upscaler is not None and job.get("upscale_target"):
        upscaler["inputs"]["resize_to"] = job["upscale_target"]
    # Output size: "1344x768" rewrites the PVR tier — explicit size beats the
    # tier labels (_parse_resolution falls through to _parse_size for a "WxH"
    # value) and use_image_aspect goes off: a picked size is literal. "auto"
    # keeps the baked tier (the PVR has no image input by design, so the aspect
    # always comes from its own widgets).
    m = re.match(r"(\d+)\s*x\s*(\d+)", str(job.get("image_size") or job.get("video_size") or ""))
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        for node in prompt.values():
            if node.get("class_type") == "ComfyUI-PerfectVideoResolution":
                inp = node.setdefault("inputs", {})
                inp["resolution"] = f"{w}x{h}"
                inp["use_image_aspect"] = False
    # Per-job seed: baked seeds would repeat identical results across jobs.
    # An explicit job["seed"] pins every seed consumer to the same value.
    job_seed = job.get("seed")
    if job_seed is None:
        job_seed = random.randrange(0, 2**32)
    for node in prompt.values():
        inp = node.get("inputs", {})
        node_seed = job_seed % (2**32)
        for skey in ("seed", "noise_seed"):
            if isinstance(inp.get(skey), int) and not isinstance(inp.get(skey), bool):
                inp[skey] = node_seed
    # %date:fmt% tokens are resolved by the ComfyUI frontend only for widget
    # values — an API-format prompt reaches the nodes literally (VHS then saves
    # the raw token into the filename and /view 404s). Expand here with the
    # same field codes as Pixaroma's _expand_date_tokens.
    now = time.localtime()
    fields = {
        "d": now.tm_mday, "dd": f"{now.tm_mday:02d}",
        "M": now.tm_mon, "MM": f"{now.tm_mon:02d}",
        "h": now.tm_hour, "hh": f"{now.tm_hour:02d}",
        "H": now.tm_hour, "HH": f"{now.tm_hour:02d}",
        "m": now.tm_min, "mm": f"{now.tm_min:02d}",
        "s": now.tm_sec, "ss": f"{now.tm_sec:02d}",
        "yy": f"{now.tm_year % 100:02d}", "yyyy": now.tm_year,
    }
    for n in prompt.values():
        for k, v in n.get("inputs", {}).items():
            if isinstance(v, str) and "%date:" in v:
                n["inputs"][k] = re.sub(
                    r"%date:([^%]+)%",
                    lambda m: "".join(str(fields.get(t, t))
                                      for t in re.findall(r"dd?|MM?|hh?|HH?|mm?|ss?|yyy?y?|.", m.group(1))),
                    v)
    return prompt



def _build_director_timeline(prompt, job, audio=None):
    """ForgeHub mode for the LTX 2.5 Director: stills + per-segment prompts in,
    timeline_data JSON out. Segments text is |-separated (one prompt per still,
    same format the Director's own relay uses); seconds is a comma list or empty
    to distribute the total evenly."""
    director = next((n for n in prompt.values()
                     if n.get("class_type") == "LTXDirector"), None)
    if director is None:
        return prompt
    images = job.get("images") or []
    if not images:
        return prompt
    base = re.sub(r"[^\w.-]+", "-", str(job.get("job_name") or f"job_{uuid.uuid4().hex[:8]}")).strip("-")
    names = [_upload(f"{base}_seg{i}.png", _media_bytes(v)) for i, v in enumerate(images)]
    fps = int(job.get("fps") or 24)
    texts = [p.strip() for p in str(job.get("segments") or "").split("|") if p.strip()]
    seconds_raw = str(job.get("segment_seconds") or "").strip()
    if seconds_raw:
        secs = [float(s) for s in seconds_raw.split(",") if s.strip()]
    else:
        total = float(job.get("seconds") or 0)
        secs = [total / max(1, len(names))] * len(names) if total else [5.0] * len(names)
    while len(secs) < len(names):
        secs.append(secs[-1])
    segments, start = [], 0
    for i, (name, sec) in enumerate(zip(names, secs)):
        length = max(1, round(float(sec) * fps))
        segments.append({
            "id": f"fh{i}{uuid.uuid4().hex[:6]}",
            "start": start, "length": length,
            "prompt": texts[i] if i < len(texts) else "",
            "type": "image", "imageFile": name,
            "imageB64": f"/api/view?filename={name}&type=input",
            "isEndFrame": False,
        })
        start += length
    td = {
        "mainTrackEnabled": True, "audioTrackEnabled": True, "motionTrackEnabled": True,
        "propHeight": 90, "globalPropHeight": 299, "showFilenames": False,
        "overrideAudio": False, "inpaint_audio": True,
        "global_prompt": str(job.get("prompt") or ""),
        "retake_global_prompt": "", "retakeMode": False, "retakeStart": 0,
        "retakeLength": 48, "retakePrompt": "", "retakeStrength": 1, "retakeVideo": None,
        "normalStartFrame": 0, "normalDurationFrames": start,
        "segments": segments, "motionSegments": [], "audioSegments": [],
    }
    inp = director.setdefault("inputs", {})
    if audio is not None:
        # Same graph links as the validated manual lipsync request.
        # Fail explicitly if a future synced workflow changes its topology.
        director_id = next(k for k, v in prompt.items() if v is director)
        concat = prompt.get("147:18", {})
        saver = prompt.get("148:2", {})
        if (director_id != "724" or concat.get("class_type") != "LTXVConcatAVLatent"
                or saver.get("class_type") != "CreateVideo"):
            raise ValueError("Director graph changed; external audio wiring needs review")
        td["audioSegments"] = [dict(audio, id="audio1", trimStart=0)]
        td["inpaint_audio"] = False
        td["motionTrackEnabled"] = False
        segments[0]["prompt"] = texts[0] if texts else str(job.get("prompt") or "")
        last = job.get("last_frame")
        if last is not None:
            # One continuous timeline: split after speech (at least one frame
            # for the final segment). isEndFrame places its guide at N-1.
            first_length = min(start - 1, max(1, audio["start"] + audio["length"]))
            last_name = names[0] if last == images[0] else _upload(
                f"{base}_last.png", _media_bytes(last))
            segments[0]["length"] = first_length
            segments.append({
                "id": f"fhend{uuid.uuid4().hex[:6]}",
                "start": first_length, "length": start - first_length,
                "prompt": texts[1] if len(texts) > 1 else (
                    "The characters smoothly settle into the final reference pose. "
                    "Stable camera, natural movement, consistent identities and lighting."
                ),
                "type": "image", "imageFile": last_name,
                "imageB64": f"/api/view?filename={last_name}&type=input",
                "isEndFrame": True,
            })
            print(f"[handler] first/last guides: frames 0 and {start - 1}", flush=True)
        size = re.fullmatch(r"(\d+)\s*x\s*(\d+)", str(job["image_size"]))
        if not size:
            raise ValueError("image_size must be WIDTHxHEIGHT for external audio")
        width, height = map(int, size.groups())
        if min(width, height) < 32 or max(width, height) > 2048 or width % 32 or height % 32:
            raise ValueError("External audio dimensions must be multiples of 32, at most 2048")
        inp.update(use_custom_audio=True, inpaint_audio=False, override_audio=False,
                   use_custom_motion=False, guide_strength="1.0,1.0" if last is not None else "1.0",
                   custom_width=width, custom_height=height,
                   global_prompt=td["global_prompt"], start_frame=0, start_second=0,
                   end_frame=start, end_second=start / fps, duration_seconds=start / fps)
        concat["inputs"]["audio_latent"] = [director_id, 3]
        saver["inputs"]["audio"] = [director_id, 7]
    inp["timeline_data"] = json.dumps(td)
    inp["segment_lengths"] = ",".join(str(s["length"]) for s in segments)
    inp["duration_frames"] = start
    inp["frame_rate"] = fps
    if job.get("enhance") is not None:
        inp["enhance"] = bool(job.get("enhance"))
    if job.get("vl_preset"):
        inp["enhancer_preset"] = job["vl_preset"]
    print(f"[handler] director timeline: {len(segments)} segments, {start} frames", flush=True)
    return prompt

def _apply_director_negative(prompt, job):
    """Opt-in video-only NAG for the distilled Director (keep CFG at 1)."""
    negative = job.get("negative_prompt")
    if negative is None or negative == "":
        return prompt
    if not isinstance(negative, str) or not negative.strip() or len(negative) > 4000:
        raise ValueError("negative_prompt must be nonempty text up to 4000 characters")
    director = prompt.get("724", {})
    if director.get("class_type") != "LTXDirector":
        raise ValueError("negative_prompt currently requires the LTX Director workflow")
    inp = director["inputs"]
    model, clip = inp.get("model"), inp.get("clip")
    for link in (model, clip):
        if not isinstance(link, list) or len(link) != 2 or str(link[0]) not in prompt:
            raise ValueError("Director model/CLIP wiring changed; review negative prompt support")
    for nid in ("146:28", "147:17"):
        guider = prompt.get(nid, {})
        if guider.get("class_type") != "CFGGuider" or guider.get("inputs", {}).get("cfg") != 1:
            raise ValueError("Director negative_prompt requires both CFG guiders at 1")
    scale = float(job.get("nag_scale", 5.0))
    alpha = float(job.get("nag_alpha", 0.25))
    tau = float(job.get("nag_tau", 2.5))
    if not all(math.isfinite(x) for x in (scale, alpha, tau)) or not (
            1 <= scale <= 20 and 0 < alpha <= 1 and 0 < tau <= 10):
        raise ValueError("NAG requires scale 1–20, alpha (0,1], tau (0,10]")
    enc_id, nag_id = "langusta_negative_text", "langusta_video_nag"
    if enc_id in prompt or nag_id in prompt:
        raise ValueError("Negative prompt node ID collision")
    prompt[enc_id] = {"class_type": "CLIPTextEncode",
                      "inputs": {"clip": clip, "text": negative.strip()}}
    # Must precede Director: its PromptRelay wraps existing attention patches.
    # Do not set nag_cond_audio, so audio attention is not directly modified.
    prompt[nag_id] = {"class_type": "LTX2_NAG",
                      "inputs": {"model": model, "nag_cond_video": [enc_id, 0],
                                 "nag_scale": scale, "nag_alpha": alpha,
                                 "nag_tau": tau, "inplace": True}}
    inp["model"] = [nag_id, 0]
    print(f"[handler] video-only NAG enabled: scale={scale}, alpha={alpha}, tau={tau}", flush=True)
    return prompt


def _apply_director_postprocessing(prompt, job):
    """Opt-in Director RIFE/upscale; leave non-Director workflows unchanged."""
    if not any(n.get("class_type") == "LTXDirector" for n in prompt.values()):
        return prompt
    for key in ("rife", "upscale"):
        if key in job and type(job[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    use_rife = job.get("rife", False)
    use_upscale = job.get("upscale", False)
    if not (use_rife or use_upscale):
        return prompt
    director = prompt.get("724", {})
    video = prompt.get("148:2", {})
    inp = video.get("inputs", {})
    if (director.get("class_type") != "LTXDirector"
            or video.get("class_type") != "CreateVideo"
            or inp.get("images") != ["148:1", 0]
            or prompt.get("148:1", {}).get("class_type") != "VAEDecodeTiled"
            or inp.get("fps") != ["724", 6]):
        raise ValueError("Director graph changed; review postprocessing wiring")
    multiplier = job.get("rife_multiplier", 2)
    if use_rife and (type(multiplier) is not int or multiplier not in (2, 3, 4)):
        raise ValueError("rife_multiplier must be 2, 3 or 4")
    nodes = {}
    frames = inp["images"]
    original_frames = frames
    if use_rife:
        nodes["langusta_rife_model"] = {
            "class_type": "AutoLoadRifeTensorrtModel",
            "inputs": {"model": "rife425_ensemble_False_scale_1_sim",
                       "precision": "fp16", "resolution_profile": "large",
                       "batch_size": 1}}
        nodes["langusta_rife"] = {
            "class_type": "AutoRifeTensorrt",
            "inputs": {"frames": frames, "rife_trt_model": ["langusta_rife_model", 0],
                       "clear_cache_after_n_frames": 100, "multiplier": multiplier,
                       "keep_model_loaded": False, "batch_size": 1, "multiplier_list": ""}}
        frames = ["langusta_rife", 0]
    if use_upscale:
        target = job.get("upscale_target", "2K")
        if target not in ("2x", "3x", "4x", "1080p", "2K", "4K"):
            raise ValueError("unsupported Director upscale_target")
        nodes["langusta_upscale_model"] = {
            "class_type": "LoadUpscalerTensorrtModel",
            "inputs": {"model": job.get("upscale_model", "2xLexicaRRDBNet"),
                       "precision": "fp16", "batch_size": 1}}
        nodes["langusta_upscale"] = {
            "class_type": "UpscalerTensorrt",
            "inputs": {"images": frames, "upscaler_trt_model": ["langusta_upscale_model", 0],
                       "resize_to": target, "batch_size": 1}}
        if target in ("1080p", "2K", "4K"):
            # Upstream fixed presets force landscape dimensions. Resolve the
            # custom dimensions from the decoded frames, not requested size.
            nodes["langusta_upscale_size"] = {
                "class_type": "LangustaUpscaleSize",
                "inputs": {"images": original_frames, "target": target}}
            nodes["langusta_upscale"]["inputs"].update({
                "resize_to": "custom",
                "resize_width": ["langusta_upscale_size", 0],
                "resize_height": ["langusta_upscale_size", 1]})
        frames = ["langusta_upscale", 0]
    if use_rife:
        # RIFE emits (N-1)*M+1 frames. Repeat the last frame M-1 times
        # and multiply output FPS only; the Director/audio timeline stays intact.
        nodes["langusta_rife_timing"] = {
            "class_type": "LangustaRifeTiming",
            "inputs": {"images": frames, "original_images": original_frames,
                       "fps": inp["fps"], "multiplier": multiplier}}
        frames = ["langusta_rife_timing", 0]
    if set(nodes).intersection(prompt):
        raise ValueError("Director postprocessing node ID collision")
    prompt.update(nodes)
    inp["images"] = frames
    if use_rife:
        inp["fps"] = ["langusta_rife_timing", 1]
    print(f"[handler] Director postprocessing: RIFE={use_rife}, multiplier={multiplier if use_rife else 1}, upscale={use_upscale}", flush=True)
    return prompt


def _apply_node_params(prompt, params):
    """Apply generic {node_id:widget} patches, after the built-in passes."""
    for key, value in (params or {}).items():
        node_id, _, widget = key.rpartition(":")
        node = prompt.get(node_id)
        if isinstance(node, dict) and widget:
            node.setdefault("inputs", {})[widget] = value
    return prompt


def _strip_prompt_enhancers(graph, job):
    """Langusta uses caller-authored prompts, without a GGUF enhancer.

    Keep node IDs and STRING output 0 so downstream graph links still work.
    Director's enhancer model and preset are optional inputs; omit them
    entirely, since ComfyUI validates even inactive combo widgets.
    """
    if job.get("enhance") is True:
        raise ValueError("Prompt enhancement is disabled on Langusta")

    for node_id, node in graph.items():
        class_type = node.get("class_type")
        inputs = node.get("inputs", {})

        if class_type == "QwenVL_Unified":
            # Never silently reinterpret a new workflow's non-text outputs.
            for consumer in graph.values():
                for link in consumer.get("inputs", {}).values():
                    if (isinstance(link, list) and len(link) == 2
                            and link[0] == node_id and link[1] != 0):
                        raise ValueError(
                            f"Unsupported QwenVL output {link[1]} on node {node_id}"
                        )
            raw_prompt = inputs.get("prompt", job.get("prompt", ""))
            if not isinstance(raw_prompt, str):
                raise ValueError(f"Expected a string prompt on node {node_id}")

            graph[node_id] = {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {"value": raw_prompt},
            }
            print(f"[handler] QwenVL bypassed: {node_id}", flush=True)

        elif class_type == "LTXDirector":
            inputs = node.setdefault("inputs", {})
            inputs["enhance"] = False
            inputs.pop("enhancer_model", None)
            inputs.pop("enhancer_preset", None)

    return graph


def _interrupt_prompt(prompt_id):
    """Best-effort ComfyUI abort for a cancelled job: dequeue if pending,
    interrupt if mid-flight."""
    for path, payload in (("/queue", {"delete": [prompt_id]}), ("/interrupt", {})):
        try:
            _http(path, payload, timeout=5)
        except Exception as exc:
            print(f"[handler] {path} failed during cancel: {exc}", flush=True)


async def _queue_and_wait(prompt):
    # Async + awaited sleeps: the runpod SDK stops a job by cancelling its
    # task, so the CancelledError can only be delivered at an await — a sync
    # handler would freeze the event loop and never see the stop signal.
    client_id = uuid.uuid4().hex
    resp = json.loads(await asyncio.to_thread(
        _http, "/prompt", {"prompt": prompt, "client_id": client_id}, 60))
    prompt_id = resp["prompt_id"]
    deadline = time.time() + JOB_TIMEOUT_S
    try:
        while time.time() < deadline:
            hist = json.loads(await asyncio.to_thread(_http, f"/history/{prompt_id}", None, 30))
            entry = hist.get(prompt_id)
            if entry and entry.get("status", {}).get("status_str") == "error":
                msgs = [str(m) for m in entry.get("status", {}).get("messages", [])]
                raise RuntimeError(f"ComfyUI job failed: {' | '.join(msgs)[:800]}")
            if entry and entry.get("status", {}).get("completed"):
                return entry
            await asyncio.sleep(3)
    except asyncio.CancelledError:
        # Even if this await gets cancelled again, the orphan thread still
        # completes and ComfyUI gets interrupted.
        await asyncio.to_thread(_interrupt_prompt, prompt_id)
        raise
    raise TimeoutError(f"prompt {prompt_id} exceeded {JOB_TIMEOUT_S}s")


def _s3_cfg(job):
    cfg = job.get("s3Config") or (job.get("input") or {}).get("s3Config")
    if isinstance(cfg, dict) and cfg.get("endpointUrl") and cfg.get("accessId"):
        return cfg
    return None


def _s3_client(cfg):
    import boto3
    from botocore.config import Config
    host = urllib.parse.urlparse(cfg["endpointUrl"]).netloc
    region = cfg.get("region") or host.split(".", 1)[0].removeprefix("s3api-") or "us-east-1"
    return boto3.client(
        "s3",
        endpoint_url=cfg["endpointUrl"],
        aws_access_key_id=cfg["accessId"],
        aws_secret_access_key=cfg["accessSecret"],
        region_name=region,
        config=Config(s3={"addressing_style": "path"}),
    )


def _emit_file(filename, data, job, inline_used):
    """Small outputs inline as b64; large ones upload to the job's s3Config
    storage (e.g. the RunPod network volume S3 API) and return a presigned URL."""
    oversized = len(data) > INLINE_MAX or inline_used[0] + len(data) > INLINE_BUDGET
    s3c = _s3_cfg(job)
    if oversized and s3c:
        try:
            key = f"{S3_PREFIX}/{job.get('id', 'job')}/{filename}"
            client = _s3_client(s3c)
            client.put_object(Bucket=s3c["bucketName"], Key=key, Body=data)
            url = client.generate_presigned_url(
                "get_object",
                Params={"Bucket": s3c["bucketName"], "Key": key},
                ExpiresIn=int(os.environ.get("S3_URL_TTL_S", "3600")),
            )
            print(f"[handler] {filename} -> s3://{s3c['bucketName']}/{key} ({len(data)/1e6:.1f}MB)", flush=True)
            return {"filename": filename, "url": url}
        except Exception as e:
            print(f"[handler] s3 upload failed for {filename}: {e} — falling back to inline", flush=True)
    elif oversized:
        print(f"[handler] {filename}: {len(data)/1e6:.1f}MB over inline limit, no s3Config — result may be dropped by RunPod", flush=True)
    inline_used[0] += len(data)
    return {"filename": filename, "b64": base64.b64encode(data).decode()}


def _prune_volume_outputs(max_age_s=86400):
    """Drop stale volume output dirs — ForgeHub downloads right after the job."""
    root = Path("/runpod-volume") / S3_PREFIX
    cutoff = time.time() - max_age_s
    try:
        for d in root.iterdir():
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def _collect_new_files(since_ts, job, inline_used):
    """Fallback: anything written under ComfyUI's output dir since the job ran."""
    out_dir = Path(COMFY_DIR) / "output"
    try:
        files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.stat().st_mtime >= since_ts)
    except Exception:
        return []
    out = []
    for p in files:
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".gif", ".wav", ".mp3", ".flac"):
            continue
        out.append(_emit_file(p.name, p.read_bytes(), job, inline_used))
    return out


def _collect_outputs(history_entry, prompt, job, inline_used):
    out, texts = [], {}
    for node_id, node_out in (history_entry.get("outputs") or {}).items():
        print(f"[handler] output node {node_id}: keys={list(node_out.keys())}", flush=True)
        for key in ("images", "gifs", "videos"):
            for item in node_out.get(key, []) or []:
                params = urllib.parse.urlencode({
                    "filename": item["filename"],
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                })
                data = _http(f"/view?{params}", timeout=300)
                out.append(_emit_file(item["filename"], data, job, inline_used))
        src = (prompt or {}).get(node_id, {}).get("inputs", {}).get("source")
        if not isinstance(src, list):  # only ShowText-style nodes carry live text
            continue
        for t in node_out.get("text", []) or []:  # ShowText nodes → prompt trace
            src_ct = (prompt or {}).get(str(src[0]), {}).get("class_type", "")
            label = ((prompt or {}).get(node_id, {}).get("_meta", {}).get("title")
                     or ("Wildcards expanded" if "Wildcard" in src_ct else "Final prompt (QwenVL)"))
            texts[label] = t if isinstance(t, str) else str(t)
    return out, texts


# ── LoRA management ops (bypass the ComfyUI queue) ────────────────────────────
LORAS_DIR = os.path.join(os.environ.get("LANGUSTA_MODELS_DIR", "/runpod-volume/models"), "loras")


def _lora_list():
    out = []
    if os.path.isdir(LORAS_DIR):
        for name in sorted(os.listdir(LORAS_DIR)):
            p = os.path.join(LORAS_DIR, name)
            if os.path.isfile(p):
                st = os.stat(p)
                out.append({"name": name, "size": st.st_size, "mtime": int(st.st_mtime)})
    return out


def _lora_delete(inputs):
    name = os.path.basename(str(inputs.get("name") or ""))
    target = os.path.join(LORAS_DIR, name)
    if not name:
        raise RuntimeError("missing lora name")
    if not os.path.isfile(target):
        return {"deleted": name, "already_gone": True}
    os.remove(target)
    return {"deleted": name}


def _lora_repo(inputs):
    res = json.loads(_http("/api/huggingface/repo_tree", {
        "repo_id": inputs.get("repo") or "huchukato/garage",
        "path": inputs.get("path") or "loras",
        "revision": inputs.get("revision") or "main",
    }, timeout=60))
    return res


def _lora_download(inputs):
    url = (inputs.get("url") or "").strip()
    if not url:
        raise RuntimeError("lora_download: missing 'url'")
    payload = {"model_url_or_id": url, "model_type": "lora",
               "save_root": LORAS_DIR, "num_connections": 8}
    if inputs.get("filename"):
        payload["custom_filename"] = inputs["filename"]
    res = json.loads(_http("/api/huggingface/download", payload, timeout=60))
    dl_id = res.get("download_id")
    if not dl_id:
        raise RuntimeError(f"download rejected: {res}")
    deadline = time.time() + float(inputs.get("timeout", 480))
    while time.time() < deadline:
        time.sleep(3)
        st = json.loads(_http("/api/huggingface/status", timeout=30))
        for it in st.get("history", []):
            if it.get("id") != dl_id:
                continue
            if it.get("status") == "completed":
                return {"status": "completed", "id": dl_id}
            raise RuntimeError(f"download {it.get('status')}: {it.get('error')}")
    raise RuntimeError("download timed out")


# ── LoRA chain injection ──────────────────────────────────────────────────────
# inputs.loras = [{name, weight}] → insert a LoraLoader (or LoraLoaderModelOnly
# when no CLIP chain exists) right after the model/clip loaders, rewiring the
# consumers. No lora → prompt returned untouched.

_LORA_CT = ("LoraLoader", "LoraLoaderModelOnly", "LoraLoaderOnly")
_MODEL_ROOTS = {
    "CheckpointLoaderSimple", "CheckpointLoader", "unCLIPCheckpointLoader",
    "UNETLoader", "UNETLoaderGGUF", "UnetLoaderGGUF", "UNETLoaderGGUFAdvanced",
    "DiffusionModelLoader", "UNETLoaderQwenImage",
}
_CLIP_ROOTS = {
    "CLIPLoader", "CLIPLoaderGGUF", "DualCLIPLoader", "DualCLIPLoaderGGUF",
    "TripleCLIPLoader", "TripleCLIPLoaderGGUF", "QuadrupleCLIPLoader",
}


def _inject_loras(prompt, loras):
    if not loras:
        return prompt

    def is_lora_ct(ct):
        return "lora" in str(ct).lower()

    def consumers(nid, slot):
        return [(m, key) for m, node in prompt.items()
                for key, v in (node.get("inputs") or {}).items()
                if isinstance(v, list) and len(v) == 2 and v[0] == nid and v[1] == slot]

    def chain_end(root, in_key, out_slot):
        cur, seen = root, set()
        while cur[0] not in seen:
            seen.add(cur[0])
            nxt = [m for m, key in consumers(*cur)
                   if key == in_key and is_lora_ct(prompt[m].get("class_type", ""))]
            if not nxt:
                return cur
            cur = (nxt[0], out_slot)
        return cur

    model_roots = [nid for nid, n in prompt.items()
                   if n.get("class_type") in _MODEL_ROOTS]
    clip_roots = []
    for nid, n in prompt.items():
        ct = n.get("class_type", "")
        if ct in _CLIP_ROOTS:
            clip_roots.append((nid, 0))
        elif ct in {"CheckpointLoaderSimple", "CheckpointLoader", "unCLIPCheckpointLoader"}:
            clip_roots.append((nid, 1))
    if not model_roots:
        return prompt

    n = 0
    for mroot in model_roots:
        m_end = chain_end((mroot, 0), "model", 0)
        c_end = chain_end(clip_roots[0], "clip", 1) if clip_roots else None
        prev_m, prev_c = m_end, c_end
        last_id = None
        for entry in loras:
            if isinstance(entry, str):
                name, weight = entry, 1.0
            else:
                name = entry.get("name") or entry.get("lora_name")
                weight = float(entry.get("weight", entry.get("strength", 1.0)))
            if not name:
                continue
            n += 1
            nid = f"__lora{n}"
            while nid in prompt:
                nid += "_"
            if c_end:
                prompt[nid] = {"class_type": "LoraLoader", "inputs": {
                    "model": list(prev_m), "clip": list(prev_c),
                    "lora_name": name,
                    "strength_model": weight, "strength_clip": weight}}
                prev_m, prev_c = (nid, 0), (nid, 1)
            else:
                prompt[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                    "model": list(prev_m), "lora_name": name,
                    "strength_model": weight}}
                prev_m = (nid, 0)
            last_id = nid
        if not last_id:
            continue
        for m, key in consumers(*m_end):
            if m != last_id and not m.startswith("__lora"):
                prompt[m]["inputs"][key] = [last_id, 0]
        if c_end:
            for m, key in consumers(*c_end):
                if m != last_id and not m.startswith("__lora"):
                    prompt[m]["inputs"][key] = [last_id, 1]
    return prompt


async def handler(job):
    print(f"[handler] job {job.get('id')} received", flush=True)
    inputs = job.get("input") or {}
    if inputs.get("action") == "health":
        # Hub smoke test: answers 200 without touching ComfyUI or models, so it
        # also works on an endpoint deployed without the network volume.
        return {
            "status": "ok",
            "comfyui": "failed" if _BOOT_ERR else ("ready" if _BOOT_DONE.is_set() else "booting"),
            "comfyui_error": str(_BOOT_ERR) if _BOOT_ERR else None,
            "workflows": sorted({p.name for d in (WF_SYNC_DIR, WORKFLOWS_DIR) for p in d.glob("*.json")}),
            "volume_mounted": os.path.isdir("/runpod-volume"),
            "model_source": os.environ.get("MODEL_SOURCE", "network"),
        }
    op = inputs.get("op")
    if os.environ.get("MODEL_SOURCE") == "hf_cache" and op in ("lora_delete", "lora_download"):
        raise ValueError("HF cache is read-only; update the Hugging Face repository and endpoint revision")
    if op == "lora_list":
        return {"loras": _lora_list()}
    if op == "lora_delete":
        return _lora_delete(inputs)
    if op == "lora_repo":
        await _ensure_comfy()
        return await asyncio.to_thread(_lora_repo, inputs)
    if op == "lora_download":
        await _ensure_comfy()
        return await asyncio.to_thread(_lora_download, inputs)
    if inputs.get("enhance") is True:
        raise ValueError("Prompt enhancement is disabled on Langusta")
    # Any real workload needs ComfyUI — wait for the background boot first.
    await _ensure_comfy()
    _prune_volume_outputs()
    # _patch uploads input media (blocking, up to minutes for video) — run it
    # off-thread so a cancel signal can still be delivered during uploads.
    if isinstance(inputs.get("prompt_graph"), dict):
        # Raw API-format graph shipped inside the job (ForgeHub mode).
        wf = inputs["prompt_graph"]
    else:
        wf = _load_workflow(inputs.get("workflow") or "")
    inputs, audio = await asyncio.to_thread(_prepare_director_audio, inputs, wf)
    prompt = await asyncio.to_thread(_patch, wf, inputs)
    prompt = await asyncio.to_thread(_build_director_timeline, prompt, inputs, audio)
    prompt = _apply_node_params(prompt, inputs.get("params"))
    prompt = _inject_loras(prompt, inputs.get("loras"))
    prompt = _apply_director_negative(prompt, inputs)
    prompt = _apply_director_postprocessing(prompt, inputs)
    prompt = _strip_prompt_enhancers(prompt, inputs)
    print(f"[handler] queuing prompt ({len(prompt)} nodes)", flush=True)
    started = time.time()
    comfy_log = Path("/workspace/comfy.log")
    log_mark = comfy_log.stat().st_size if comfy_log.is_file() else 0
    history = await _queue_and_wait(prompt)
    print(f"[handler] comfy execution took {time.time() - started:.1f}s", flush=True)
    inline_used = [0]
    outputs, texts = await asyncio.to_thread(_collect_outputs, history, prompt, job, inline_used)
    try:  # surface ComfyUI warnings/errors from this job in the worker log
        with open(comfy_log, "rb") as f:
            f.seek(log_mark)
            interesting = [l for l in f.read().decode(errors="replace").splitlines()
                           if re.search(r"warn|error|missing|unexpected|fail|dtype|clip|traceback", l, re.I)]
            for l in interesting[-40:]:
                print(f"[comfy] {l}", flush=True)
    except Exception:
        pass
    if not outputs:
        outputs = _collect_new_files(started, job, inline_used)
        print(f"[handler] fallback sweep — {len(outputs)} file(s) in output/", flush=True)
    print(f"[handler] done — {len(outputs)} output(s)", flush=True)
    return {"outputs": outputs, "texts": texts}


if __name__ == "__main__":
    threading.Thread(target=_boot_in_bg, daemon=True).start()
    runpod.serverless.start({"handler": handler})
