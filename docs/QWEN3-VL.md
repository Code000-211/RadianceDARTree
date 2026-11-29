# Qwen3-VL text generation and visual QA

The dense `qwen3vl` plugin serves ordinary text-only chat and writing, or the same
chat API with images for captions and visual questions. An image is optional.
This is a language model with a vision tower, rather than an image generator.

The initial conversion targets
[Qwen3-VL-32B-Instruct-abliterated-v1](https://huggingface.co/prithivMLmods/Qwen3-VL-32B-Instruct-abliterated-v1),
revision `251bcf1a0806c895d33a1714b41f56afd5f406cf`. Accept its access conditions
before downloading. Its upstream model license still applies. No control vector
is bundled with the converted checkpoint.

Convert its BF16 checkpoint using the same signed INT4/F16 group-scale grid used
by the Gemma W4A8 recipe. The text projections use INT8 activations; the vision
tower, embeddings, output head and normalization weights retain their reference
precision. Quantization changes the model's numbers.

```sh
build/bin/rad-convert /srv/models/hf/Qwen3-VL-32B-Instruct-abliterated-v1 \
  -o /srv/models/qwen3-vl-32b-instruct-abliterated-w4a8.rad \
  --recipe data/recipes/qwen3vl-32b-w4a8.recipe --max-ctx 262144
```

The conversion context bound does not reserve a serving KV pool. Set a practical
serving bound separately. Dense attention KV grows with context length; available
memory, concurrent sequences, and other resident models still constrain capacity.
The plugin has no paired speculative drafter.

Add an entry to an existing Fleet file, adjusting the path:

```yaml
models:
  qwen3-vl-32b-abliterated:
    model: /srv/models/qwen3-vl-32b-instruct-abliterated-w4a8.rad
    tp: 2
    max-model-len: 32768
    max-num-seqs: 2
    max-num-batched-tokens: 1024
    num-speculative-tokens: 0
    mm-max-patches: 4096
    image-max-pixels: 1048576
    park: {ram: allowed}
```

If a group already makes the other secondary models exclusive, add this entry's
name to that group's `exclusive` list as well. Keep the primary model's own
context and caching settings. `mm-max-patches: 0` disables vision for a text-only
profile. Otherwise, keep the vision tower enabled to accept image parts.

Text-only generation uses the usual endpoint:

```json
{
  "model": "qwen3-vl-32b-abliterated",
  "messages": [{"role": "user", "content": "Write a short introduction to this manual."}],
  "max_tokens": 512
}
```

For visual QA, send the same request to `/v1/chat/completions` with a content array:

```json
{
  "model": "qwen3-vl-32b-abliterated",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Describe the scene and read any visible text."},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<encoded PNG>"}}
    ]
  }],
  "max_tokens": 512
}
```

Build the engine and every loaded plugin together: DeepStack feature transport
changes the encoder feature layout. The release assigns the ABI version; rebuild
the engine and every plugin together. Older layouts are rejected by the fingerprint check.
