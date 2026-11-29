# Supported Architectures

Radiance loads architecture `.so` plugins from `$RADIANCE_HOME/architectures/` (current ABI: **46**). Every plugin is selected by `(arch_id, quant_descriptor)` from the container or checkpoint metadata.

Common rule: legacy 1.x block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers are refused at startup (`linear_retired` in `arch/common/rad_linear.h`). Serve BF16, IQ8R, IQR-V4, EXL3-V3, W4A8 or GGUF containers instead.

---

## Text & Multimodal LLMs

| Plugin | Arch ID(s) | Models & Highlights |
|---|---|---|
| `arch/qwen35_bf16`, `qwen35_fp8`, `qwen35_w8a8` | `qwen35` | Qwen3.5 / 3.8 dense (27B etc.), hybrid GDN + full attention, M-RoPE vision/video, DFlash2 drafter, control vectors |
| `arch/qwen35moe_fp8`, `qwen35moe_w8a8` | `qwen35moe` | Qwen3.5 / 3.6 MoE (35B-A3B), hybrid GDN + MoE, vision, MTP drafter |
| `arch/qwen4exp_fp8` | `qwen4exp` | Qwen3.8-Flash-Next MoE, QSA sparse attention ([`docs/QSA.md`](QSA.md)), IQR-V4 / W4-W6 experts, PLE n-gram table, vision, MTP drafter |
| `plugin/qwen35_exl3` | `qwen35`, `qwen35moe` (`exl3i`) | Qwen3.5 dense & MoE with EXL3-V3 trellis linears (`mad` codebook, `plugin/exl3i`, RDNA4), MTP, vision |
| `arch/qwen3vl` | `qwen3vl` | Qwen3-VL dense (e.g. 32B W4A8) with DeepStack vision features & M-RoPE |
| `arch/gemma3` | `gemma3` | Gemma 3 & TranslateGemma 27B (BF16 / IQ8R / W4A8, DFlash2) |
| `arch/gemma4`, `gemma4_bf16` | `gemma4` | Gemma 4 dense (12B/31B) & MoE (26B-A4B), sliding-window + global KV, vision, E2B/E4B audio, IQR/IQ8R-V4, DFlash2 / MTP, control vectors |
| `plugin/gemma4_exl3` | `gemma4` (`exl3i`) | Gemma 4 dense & MoE with EXL3-V3 trellis linears (`plugin/exl3i`, RDNA4), vision/audio, assistant/DFlash drafter |
| `arch/glm5next` | `glm5next` | GLM-5.3-Flash, MLA with int8 latent cache (`plugin/glm`), 4 mHC residual streams, vision, native serial MTP |
| `arch/deepseek41` | `deepseek41` | DeepSeek-V4.1-Flash, MLA + sparse sink attention, GGUF / tiered experts, vision, DSpark drafter |
| `arch/ernie55` | `ernie55` | Baidu ERNIE-5.5-Flash-Preview, IQ8R / block-FP8 trunk, MXFP4 experts, TP3 EP, DSpark drafter |
| `arch/bailing_hybrid*` | `bailing_hybrid` | Ling-3.0-flash / tiny (IQ8R + 5 GGUF variants: `iq4_nl`, `q4_K_M`, `q5_K_M`, `q6_K`, `q8_0`), MLA paged prefill |
| `arch/nemotronh` | `nemotronh` | NVIDIA Nemotron-3.5-Bolt-74B-A9B hybrid Mamba/attention/MoE, IQ2_XXS/IQ8R, LiliCorr drafter |
| `arch/flint` | `flint` | Recursive Flint 39.8B-A2.5B, sink attention + 513 sliding window, IQ8R |
| `arch/inkling2` | `inkling2` | Inkling 2 Mini loop backbone, relative attention (`RADIANCE_REL_COMPACT_MIN`), vision, DFlash2, `hc=1` control vector |
| `arch/museglimmer`, `museglimmer_ct` | `museglimmer` | Meta Muse Glimmer 30B (BF16, W4A8, IQ8R, IQR-V4), windowed ViT + video, DFlash2 |
| `arch/llama_fp8`, `llama_dense_fp8` | `llama` | LLaMA-family & MiniCPM5-2B (BF16, IQ8R, DSpark drafter) |
| `arch/spark25_bf16`, `spark25_w8a8` | `spark25` | Spark X2.6 4B (BF16, IQ8R, thinking + tool calls, DSpark drafter, TP 1/2/3/4/8) |
| `arch/lfm2_bf16`, `lfm3_bf16` | `lfm2`, `lfm3` | LiquidAI LFM2 / LFM2-VL and LFM3-1.7B (BF16 / IQ8R) |
| `arch/hyv3_bf16`, `hyv3_fp8`, `hyv3_gguf` | `hyv3` | Tencent Hy-Memory-30B-A3B (BF16, W4 GPTQ, GGUF) |
| `arch/unlimitedocr_bf16` | `unlimitedocr` | Baidu Unlimited-OCR with DeepEncoder vision tower |
| `arch/clef_bf16`, `clef_fp8`, `arch/laya` | `clef`, `laya` | Decision / SystemOne models (`/v1/systemone`, `/v1/decisions`) |

## Image, Video, Audio & 3D Generation

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/qwenimage21` | `/v1/images/*` | Qwen-Image 2.1 & 2.1-Turbo (IQ8R, text-to-image and up to 10-ref edits, 2048x2048 default) |
| `arch/mossimage` | `/v1/images/*` | MOSS-Image (prompt-to-image, FLUX.2 VAE decoder, BF16 / IQ8R / LoRA) |
| `arch/krea2` | `/v1/images/*` | Krea 2 Raw & Turbo (IQ8R, text-to-image, instruction editing, registered outfill) |
| `arch/flux3`, `arch/flux3distilled` | `/v1/images/*` | FLUX.3 [klein] base & distilled (IQ8R, text-to-image and up to 10-ref edits) |
| `arch/sdxl` | `/v1/images/*` | Stable Diffusion XL & single-file finetunes (Illustrious, NoobAI, Pony) |
| `arch/anima` | `/v1/images/*` | Anima (BF16) |
| `arch/minimaxh3` | `/v1/videos` | MiniMax-H3 & FastH3 (int8/W4A8 DiT, stereo audio, optional 2x latent upscaler, ComfyUI node in `integrations/`) |
| `arch/ltx2` | `/v1/videos` | LTX-2.5 base & distilled (IQ8R, video + stereo audio, LoRA support) |
| `arch/wan` | `/v1/videos` | Wan 2.2 TI2V-5B (text-to-video & first-frame I2V, 24 fps MP4, UniPC BH2) |
| `arch/breeze` | `/v1/audio/speech`, WS | Breeze-TTS-2 (BF16, 24 kHz mono, streaming + live `/v1/audio/speech/stream`) |
| `arch/fishomni` | `/v1/audio/speech` | Fish Audio drama-3 (int8, 44.1 kHz mono, speaker tags & voice cloning) |
| `arch/minimaxmusic3` | `/v1/audio/speech` | MiniMax-Music3 (BF16, 44.1 kHz stereo songs from lyrics + prompt) |
| `arch/hunyuan3d2` | `/generate`, `/send` | Hunyuan3D-2 3D shape generation |

## Embeddings, Rerankers & ASR

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/embgemma2` | `/v1/embeddings` | EmbeddingGemma 2 (BF16, text/image/video/audio embeddings) |
| `arch/qwen3_embed` | `/v1/embeddings`, `/v1/rerank` | Qwen3-Embedding & Qwen3-Reranker (0.6B, 4B, 8B; BF16 or experimental FFN IQ8R) |
| `arch/nemotron35_embed` | `/v1/embeddings`, `/v1/rerank` | Nemotron-3.5-Embed (1B/8B, text + Pixtral vision) & Rerank 8B |
| `arch/nomicbert` | `/v1/embeddings` | `nomic-embed-text-v2-moe` (BF16) |
| `arch/qwen3asr_bf16` | `/v1/audio/transcriptions`, `/v1/realtime` | Qwen3-ASR 1.7B (BF16, 30 languages, batch & live WebSocket transcription) |

---

## Per-Model Notes & Traps

### Qwen3-VL (`qwen3vl`)
Convert BF16 checkpoints with `data/recipes/qwen3vl-32b-w4a8.recipe` (`rad-convert <hf_dir> -o qwen3-vl-32b-w4a8.rad --recipe data/recipes/qwen3vl-32b-w4a8.recipe --max-ctx 262144`). Set `mm-max-patches: 0` in YAML for a text-only deployment; no speculative drafter is paired.

### Qwen3-Embedding & Qwen3-Reranker (`qwen3_embed`)
Serve Hugging Face checkpoints directly (`tp: 1`), or quantise FFNs with `data/recipes/qwen3-retrieval-ffn-iq8r-rtn.recipe`. Reference parity scripts live in `tests/qwen3_retrieval_reference.py` and `tests/mkqwen3retrievalgolden.py`.

### Recursive Flint (`flint`)
Convert with `data/recipes/flint-iq8r.recipe`, adding `flint-zero-bias.safetensors` (`--add`) and `flint-chat-template.jinja` (`--chat-template`). Uses sink attention with a 513-token sliding window; serve via `radiance.yaml` (`tp: 2`, `kv-cache-dtype: i8`).

### TranslateGemma 27B (`gemma3`)
Its upstream chat template expects structured language-pair turns and rejects plain health-check turns at startup; set `override-chat-template: deploy/compose/gemma3.jinja` and send formatted prompts to `/v1/completions` if needed.

### DeepSeek-V4.1-Flash (`deepseek41`) & GLM-5.3-Flash (`glm5next`)
- **DeepSeek-V4.1:** Serve with `placement: expert_tiered`, `kv-cache-dtype: fp8`, `ngram-placement: disk`, `expert-profile: data/deepseek41-expert-profile.json`, and `expert-split` on asymmetric PCIe links.
- **GLM-5.3:** Ensure `plugin/glm` is ahead of `libr4d` (`server.kernels: glm,libr4d,libavx,libref`) for fused SwiGLU and int8 MLA kernels.

### Krea 2 Instruction Editing & Outfill (`krea2`)
Convert with `--set pipeline.krea_reference_encoder=1 --recipe data/recipes/krea-2-iq8r.recipe`. An edit container keeps its conditioning store resident (`~0.94 GiB` at 1 ref / 1 MP / 8 lanes, up to `6.3 GiB` at 2 refs / 4 MP / 8 lanes; scales linearly with `max-num-seqs`). Send `POST /v1/images/edits` with `images: [...]` (up to `image-gen-max-refs: 2`, optional `ref_boost`; masks are rejected). For Registered Outfill, pass `"outfill": {"horizontal": "center", "vertical": "center"}` (or use `scripts/krea2_outfill.py`).

### Wan 2.2 TI2V-5B (`wan`)
Convert with `rad-convert <Wan2.2-TI2V-5B-Diffusers> --recipe data/recipes/wan-2.2-ti2v-5b-bf16.recipe -o wan-2.2-ti2v-5b-bf16.rad`. Serve with `tp: 1` and `max-num-batched-tokens: 32768`. Emits 24 fps MP4 (`4 * chunks - 3` frames, up to 31 chunks, max 1280x704, sides divisible by 32); pass `input_reference` for first-frame I2V.

### EXL3-V3 Plugins (`plugin/qwen35_exl3`, `plugin/gemma4_exl3`)
Target RDNA4 (`plugin/exl3i`, `^gfx12`) with the `mad` codebook. See [`plugin/exl3i/README.md`](../plugin/exl3i/README.md), [`plugin/qwen35_exl3/README.md`](../plugin/qwen35_exl3/README.md) and [`plugin/gemma4_exl3/README.md`](../plugin/gemma4_exl3/README.md) for bpw recipes and details.
