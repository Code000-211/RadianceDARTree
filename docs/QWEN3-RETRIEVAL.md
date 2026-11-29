# Qwen3 embeddings and reranking

Radiance serves Qwen3-Embedding and Qwen3-Reranker at BF16 and TP1 in 0.6B, 4B and 8B.
Use the original SafeTensors checkpoint directories or converted `.rad` files.
See the [architecture notes](ARCHITECTURES.md)
for the model graph and scoring details.

## Convert to `.rad`

Build Radiance in Linux/WSL (`RAD_WITH_HIP=OFF` for CPU). From the repository root:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
CHECKPOINT_ROOT=/srv/models/Qwen
build/bin/rad-convert "$CHECKPOINT_ROOT/Qwen3-Embedding-0.6B" \
  -o qwen3-embedding-0.6b-bf16.rad --max-ctx 8192
build/bin/rad-convert "$CHECKPOINT_ROOT/Qwen3-Reranker-0.6B" \
  -o qwen3-reranker-0.6b-bf16.rad --max-ctx 8192
```

The default conversion keeps BF16 weights. `1_Pooling/config.json` selects embeddings.
`1_LogitScore/config.json` selects reranking and supplies the `yes` and `no` token IDs.
Conversion preserves those settings, the tokenizer and named embedding prompts.

If module configs are missing, conversion accepts `--set retrieval.type=embedding`,
or `--set retrieval.type=rerank --set logit_score.true_token_id=9693
--set logit_score.false_token_id=2152`. These IDs apply to Qwen3-Reranker-0.6B.

## Serve

Copy the `qwen3-embedding` and `qwen3-reranker` entries from the
[TP1 example](../deploy/compose/tp1.radiance.yaml) into the `models` section of
`qwen3.radiance.yaml`. Point each `model` at its checkpoint directory or `.rad` file.
Use `server.host: 127.0.0.1` and `server.port: 8000` for the local requests below.

```sh
RADIANCE_HOME="$PWD/build/radiance_home" build/bin/radiance --config qwen3.radiance.yaml
```

Set `server.kernels` to the installed libraries for your device or let Radiance select them.

| Device | `server.kernels` |
| --- | --- |
| CPU | `libavx` |
| RDNA4 | `libr4d` |
| RDNA3 | `libr3d` |
| Strix Halo (`gfx1151`) | `libhalo,libr3d` |

Each embedding input or reranking pair must fit in one step. The smaller of
`max-model-len` and `max-num-batched-tokens` caps the encoded input, including
prompt text and special tokens. The TP1 examples set both to 8192.

For container builds and the one-card deployment, see the [Docker guide](DOCKER.md#compose).

## Requests and outputs

```sh
curl http://localhost:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding","input":"Where can I borrow books?","prompt_name":"query"}'
curl http://localhost:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding","input":["A library lends books.","A football match."],"prompt_name":"document"}'
curl http://localhost:8000/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker","query":"Where can I borrow books?","documents":["A library lends books.","A football match."],"top_n":2}'
```

Embeddings return a normalised vector with 1024, 2560 or 4096 dimensions for the
0.6B, 4B and 8B checkpoints respectively. `dimensions` truncates and renormalises it.
For text inputs, the last pooled token follows the checkpoint's tokenizer post-processor.
`prompt_name: query` uses the checkpoint's instruction prefix; `document` adds
nothing. Raw token arrays are already formatted and receive no prefix.

Reranking formats each query/document pair with the Qwen3 prompt, including
the empty thinking block. `instruction` can replace the default retrieval instruction.
Documents must be strings. Results are sorted by descending relevance, preserve
the original document indices, and support `top_n` and `return_documents`.
In the example, the library document should rank first.

## Validation

`tests/mkqwen3retrievalgolden.py` is an offline Transformers oracle; the stored
fixture records dependency versions. C++ end-to-end tests exercise native loading
and conversion, causal mixed-length batches, last-token pooling, named prompts,
dimension truncation, scores, sorting, token usage and context rejection on
`libref` and `libavx`.

```sh
ctest --test-dir build -R checkpoint_test --output-on-failure
RADIANCE_HOME="$PWD/build/radiance_home" build/tests/engine_e2e_test qwen3
```

On a GPU build, run the mixed-length parity test with the kernel list for that
card. It compares native host inference with converted weights on the GPU.
Set `ROCR_VISIBLE_DEVICES` to select a card when needed.

```sh
RAD_QWEN3_GPU_KERNELS=libr4d build/tests/engine_e2e_test qwen3_retrieval_gpu_matches_host
```

With PyTorch and Transformers installed in your Python environment,
`tests/qwen3_retrieval_reference.py` generates a BF16 SDPA reference from the
local checkpoints and compares it with a running server. It checks exact
prompt token counts, absolute rerank score error below 0.015, and embedding
cosine similarity above 0.999.

```bash
CHECKPOINT_ROOT=/srv/models/Qwen
SIZE=0.6B  # Also accepts 4B or 8B. Serve the matching pair before running this loop.
for task in Embedding Reranker; do
  name="${task,,}"
  checkpoint="$CHECKPOINT_ROOT/Qwen3-$task-$SIZE"
  reference="/tmp/qwen3-$name-$SIZE-reference.json"
  python3 tests/qwen3_retrieval_reference.py "$checkpoint" "$reference" &&
    python3 tests/qwen3_retrieval_reference.py "$checkpoint" "$reference" \
      --url http://127.0.0.1:8000 --model "qwen3-$name" || break
done
```

## Experimental FFN-only IQ8R for 8B

This variant quantizes `gate_up` and `ffn_down` by round-to-nearest after a
128-column Hadamard rotation. It stores INT8 codes with one BF16 scale per
128 columns. Attention, the token table, norms and reranking score rows keep
their existing precision. The converter writes a separate descriptor for the
`qwen3_embed_ffn_iq8r` plugin.

```bash
cmake --build build-gpu --parallel 4 --target qwen3_embed_ffn_iq8r rad-convert engine_e2e_test
export RADIANCE_HOME="$PWD/build-gpu/radiance_home"
CHECKPOINT_ROOT=/srv/models/Qwen
for task in Embedding Reranker; do
  build-gpu/bin/rad-convert "$CHECKPOINT_ROOT/Qwen3-$task-8B" \
    --recipe data/recipes/qwen3-retrieval-ffn-iq8r-rtn.recipe \
    --set quantization_config.quant_method=w8a8 \
    --set quantization_config.fmt=ffn_fwht128 \
    --max-ctx 8192 -o "qwen3-${task,,}-8b-ffn-iq8r.rad" || break
done
```

For RDNA4, serve the converted files with `server.kernels: libr4d`. Use the same
GPU, request mix, batch limits and warm-up as the BF16 `.rad` run. Set `SIZE=8B`
in the validation loop above and use the same reference JSON for both server
runs. Check score and ranking agreement before comparing input tokens/s.

The synthetic parity test also exercises the FFN-only path when enabled.

```sh
ROCR_VISIBLE_DEVICES=0 RAD_QWEN3_GPU_KERNELS=libr4d RAD_QWEN3_GPU_FFN_IQ8R=1 \
  build-gpu/tests/engine_e2e_test qwen3_retrieval_gpu_matches_host
```
