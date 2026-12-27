![LTX 2.5 — pose loops and AV generation](https://raw.githubusercontent.com/huchukato/runpod-ltx-25/main/media/banner.jpeg)

# LTX 2.5 — ComfyUI Serverless Worker

[![Runpod](https://api.runpod.io/badge/huchukato/runpod-ltx-25)](https://console.runpod.io/hub)
[![Discord](https://img.shields.io/discord/1578889783093231737?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/kFJ26Hvazm) <a href="https://ko-fi.com/S6S21U9QDE"><img src="https://ko-fi.com/img/githubbutton_sm.svg" height="28" alt="ko-fi"></a>

A production-ready [Runpod Serverless](https://docs.runpod.io/serverless/overview) worker running **LTX 2.5** (22B distilled, INT8 ConvRot) on ComfyUI — text/image/first-last-frame-to-video **with synchronized audio**, **pose-loop keyframe workflows** (A→B→C→B→A seamless loops from 2–3 still poses), TensorRT RIFE + upscaling, wildcards and an uncensored Qwen3-VL enhancer. Built for [ForgeHub](https://github.com/huchukato/ForgeHub), but the endpoint speaks plain Runpod API.

## Deploy

1. **Storage first**: create a [network volume](https://console.runpod.io/user/storage) (≥80GB) in a datacenter with 96GB Pro GPUs — e.g. `US-NE-1`.
2. Click **Deploy** → endpoint → **Edit** → set **Max workers = 1** + attach your volume. Cold start is heavy (~60GB of models on first boot, big model loads after), so one warm worker with jobs queued beats N cold workers — Runpod's deploy default is 3, lower it. Workers auto-download the models on first boot (once). No volume = every job fails on missing models.
3. Call it via the Runpod API or ForgeHub below — workflows, wildcards, job queue and outputs included; paste your API key and it detects the endpoint by itself.

[![Download ForgeHub](https://raw.githubusercontent.com/huchukato/runpod-ltx-25/main/media/forgehub-release.jpeg)](https://github.com/huchukato/ForgeHub/releases/latest)

## Workflows included

| Workflow | Description |
| --- | --- |
| `LTX25-I2VA-T2VA.json` | Text OR image → video + audio (2-stage: base pass → 2x latent upscale → refine); the worker switches I2V/T2V automatically from the presence of `images` |
| `LTX25-FL2VA.json` | First/last frame → video + audio — a closed A→A loop when both slots carry the same still |
| `LTX25-Loop-ABCBA.json` | **Pose loop**: up to 5 keyframe stills pinned at exact frames (0 / ¼ / ½ / ¾ / −1) — 3 stills A,B,C mirror into A→B→C→B→A and the loop closes by construction |
| `LTX25-Director.json` | **Director**: keyframe stills + per-segment prompts (or one idea auto-split by the enhancer) → multi-scene timeline with synchronized audio, any duration |
| `RelayVSR-x2.json` | **Video x2 upscale**: RelayVSR 1-step DiT + Flash VAE — any input clip, exact 2x, audio passthrough |

## Requirements

- **GPU**: 96GB class (`BLACKWELL_96` pool). The I2VA 2-stage loads both text encoders (Gemma-4 12B heretic INT8 + E2B BF16) plus the 22B DiT — 48GB-class cards are at the limit.
- **Network volume**: ≥80GB at `/runpod-volume`. Models auto-download from `models-manifest.txt` (~60GB). Disable with `VOLUME_AUTOPOPULATE=false`.
- **CUDA**: 13.0+ hosts.

## Model stack (auto-provisioned)

- DiT: `ltx-2.5-22b-distilled-transformer` INT8 ConvRot
- Text encoders: `gemma4-12b-uncensored-heretic` INT8 (main) + `gemma4_e2b_it_bf16` (T2V prompt generator)
- VAEs: `ltx-2.5-video-vae-conv` + `ltx-2.5-audio-vae` (synchronized audio)
- Latent upscaler: `ltx-2.5-latent-spatial-upscaler-x2` (2-stage refine)
- LoRA: `LTX_10Eros-v15` (uncensored style, strength 0.7 in the graphs)
- Enhancer LLM: Qwen3.5-9B Defiant-Fable NEO-MAX Q6_K GGUF + mmproj

## Job input

```json
{
  "input": {
    "workflow": "LTX25-Loop-ABCBA.json",
    "prompt": "Doggystyle: the man takes her from behind with a deep steady rhythm...",
    "seconds": 5,
    "images": ["<pose A>", "<pose B>", "<pose C>"],
    "vl_preset": "LTX › NSFW Loop",
    "image_size": "1344x768",
    "upscale": true,
    "rife": true
  }
}
```

- `prompt` — enhancer text; `__ltx/...__` wildcards expand inside ForgeHub before the job runs. The LTX presets want ONE flowing paragraph: motion arc, one continuous camera move that returns to the starting framing, audio cues
- `images` — filled into the LoadImage slots in **temporal order** (sorted by each slot's keyframe `frame_idx`); 3 stills into the 5 pose-loop slots mirror automatically (A,B,C → A,B,C,B,A); a single still into FL2VA closes an A→A loop
- `seconds` — any whole number of seconds: drives the video length and the QwenVL preset duration variant (clamped to the preset's own durations); the Director node snaps to its 8n+1 frame grid
- `vl_preset` — `LTX › Director` / `LTX › SFW T2V` / `LTX › NSFW T2V` / I2V / FL2VA / Loop variants (the enhancer's guidance preset)
- **Director** (`LTX25-Director.json`): `images` = keyframe stills in order; `segments` = one prompt per still, `|`-separated (empty = the enhancer auto-splits `prompt` into one scene per still); `segment_seconds` = comma list or empty for an even split of `seconds`; `fps` = 24/25
- `enhance: false` — skip the QwenVL, use the prompt verbatim (passthrough)
- `image_size` — explicit `WxH` pins the PVR tier; omit for the baked default
- **RelayVSR** (`RelayVSR-x2.json`): `video` = input clip (required); output is exactly 2x, frames/audio pass through — no prompt needed
- `upscale` / `rife` — TensorRT post chain · `"action": "health"` — status + workflow list, no generation

## Langusta: external audio / lipsync (experimental)

Use the Director with one still and a pre-recorded WAV or MP3. The worker downloads the recording internally and feeds the same audio to both generation stages and the final video. No Base64 is required in the API request.

```json
{
  "input": {
    "workflow": "LTX25-Director.json",
    "prompt": "The male receptionist speaks in sync with the supplied audio. The guest listens silently. Static camera.",
    "images": ["https://langusta.app/media/cover/example.png"],
    "audio_url": "https://langusta.app/media/audio/dialogue.wav",
    "lipsync": true,
    "auto_duration": true,
    "audio_start": 0.25,
    "audio_end_padding": 0.25,
    "image_size": "768x1344",
    "fps": 24,
    "enhance": false,
    "upscale": false,
    "rife": false
  }
}
```

The example URLs are placeholders. Alternatively, replace `audio_url` with `audio_file: "dialogue.wav"` after uploading the file to `/runpod-volume/audio/` on the attached network volume.

- Provide exactly one audio source and a first image. `lipsync` defaults to enabled when a source is provided.
- Optional native first/last frame guides: use `images: [first]` with `loop: true` to reuse the starting image at the final frame, `first_frame` and `last_frame` instead of `images`, or `images: [first, last]` for distinct endpoints. A conflicting last reference with `loop: true` is rejected. Reference values use the existing image URL/Base64 format. These options currently apply only to Director external audio jobs.
- The final image uses Director's `isEndFrame` at pixel frame N-1; no crossfade, reversal or forced pixel replacement is performed. Identical guides do not guarantee identical decoded pixels. The default trailing pause is 1 second when a final reference is present (explicit `audio_end_padding` overrides it).
- External audio supports 24 FPS and a 10 MiB audio file limit. `audio_start` and `audio_end_padding` are independent minimum pauses in seconds (0–5 each, default 0.25 each unless a final reference is present).
- If `auto_duration` is true or `seconds` is omitted, each pause and the recording are rounded up to frames, then the total is rounded up to the nearest valid LTX frame count (8n+1). There is no five-second minimum. Otherwise fractional `seconds` is accepted, provided the recording and both pauses fit before grid alignment. The requested timeline is capped at 20 seconds before grid alignment (up to 481 frames at 24 FPS). Actual output duration and quality require GPU verification.
- `LANGUSTA_AUDIO_HOSTS` is a comma-separated operator-controlled list of trusted HTTPS hostnames (default: `langusta.app`). Redirects are rejected. Only list hosts you control/trust; this is not a general-purpose URL sandbox. `LANGUSTA_AUDIO_DIR` defaults to `/runpod-volume/audio`.
- Optional `negative_prompt` activates video-only Normalized Attention Guidance using the existing KJNodes `LTX2_NAG` before Director, keeping both CFG guiders at 1. Example: `"negative_prompt": "subtitles, captions, text overlays, watermark"`. Optional `nag_scale` (1–20, default 5), `nag_alpha` (0–1 exclusive of 0, default 0.25), `nag_tau` (0–10 exclusive of 0, default 2.5). No direct audio NAG is applied. Omit the negative prompt to preserve the original graph. Experimental: GPU validation, quality, memory and runtime must be tested.
- The original Base64 / `params` path and non-audio workflows remain available. Do not mix external audio with conflicting manual node overrides. Workflow topology is checked against the tested Director node IDs; this production image ships a fixed, checksummed workflow bundle.
- Audio is preserved as the source for the video; audio encoding/resampling may change the bytes. Lip synchronization quality must be verified on GPU before production use.

### Director postprocessing (opt-in)

- `"rife": true, "rife_multiplier": 2` inserts the baked TensorRT RIFE 4.25 model after VAE decoding. Multipliers 2, 3 and 4 are supported; at 24 FPS they produce 48, 72 and 96 FPS. Omit RIFE or set it false to leave the graph unchanged.
- The Director timebase and audio link are left untouched. The timing node verifies RIFE's frame count and repeats the final frame M-1 times, so N source frames at F FPS become N*M frames at F*M FPS. This is postprocessing, not a change to the number of diffusion steps.
- Optional `"upscale": true` adds a pixel-space TensorRT upscaler, default `"upscale_model": "2xLexicaRRDBNet"` and `"upscale_target": "2K"`. Targets: 2x, 3x, 4x, 1080p, 2K, 4K. Fixed presets fit the actual decoded aspect ratio into the oriented resolution bounds, using even output dimensions (e.g. 720x1280 -> 1440x2560 and 768x1344 -> 1440x2520 at 2K); relative targets are unchanged. If both are enabled, interpolate at source resolution before pixel upscaling. The existing latent upscaler remains independent.
- Both toggles default to false for Director; other workflows retain their previous behavior. First use can download weights and compile a TensorRT engine. Output memory and file size increase; test short clips first. These changes require real GPU testing, and RIFE cannot repair existing motion discontinuities.

CPU regression tests: `python -m unittest discover -s tests -v`. WAV tests require PyAV and timing tests require PyTorch (CPU is sufficient). No GPU or RunPod SDK is required for these tests.

## Custom nodes baked in

`ComfyUI-VideoHelperSuite` · `ComfyUI-Easy-Use` · `ComfyUI-QwenVL-Mod` · `ComfyUI-RIFE-TensorRT-Auto` · `ComfyUI-Upscaler-TensorRT-Auto` · `ComfyUI-TagForge` · `ComfyUI-PerfectVideoResolution` · `ComfyUI-Pixaroma` · `ComfyUI-KJNodes` · `ComfyUI-LTX-Director-Enhanced`

## Companion stack

- 🎥 Video sibling: [huchukato/runpod-minimax-h3](https://github.com/huchukato/runpod-minimax-h3) (MiniMax H3 + Director)
- 🖼 Image sibling: [huchukato/runpod-qwen21](https://github.com/huchukato/runpod-qwen21) (Qwen Image 2.1 T2I/Edit + Pony)


## Langusta HF Cache: pinned production workflows

This image bundles the five LTX 2.5 API templates from `huchukato/ForgeHub` commit `2362108419eb2cff391ae3db9219023da44b3541`. Workers never sync workflow templates from GitHub at startup. The handler verifies SHA-256 checksums before ComfyUI boot and whenever a workflow is loaded. A missing or changed template fails closed. `action: health` returns `workflow_source: bundled` and `workflow_revision`.

To update workflows, review the upstream changes, replace the bundled JSON files, update `WORKFLOW_REVISION` and `WORKFLOW_HASHES`, run CPU regression tests and smoke-test external audio, loop, NAG, RIFE, and silent I2V on GPU before switching production to the new immutable SHA image tag. Legacy `FORGEHUB_BRANCH` and `FORGEHUB_REPO` settings no longer select templates. This image derives from the existing HF-cache SHA-tagged build; to update ComfyUI, dependencies, custom nodes, or the entrypoint, build and test a new HF-cache base, then update the `FROM` reference in `Dockerfile.hf-cache-production`. Raw `prompt_graph` requests remain supported.
