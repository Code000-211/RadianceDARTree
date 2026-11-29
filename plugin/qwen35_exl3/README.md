# qwen35_exl3 -- the Qwen3.5 / 3.6 / 3.8 dense and routed architectures with EXL3-V3 weights

One codebook for the exl3i weights: **mad**.

The radiance architecture plugin for the dense text models of the Qwen3.5 / 3.6 / 3.8 family whose linear layers are
EXL3-V3 weights (plugin `exl3i`). Radiance at plugin ABI 44. It declares the model's graph (the names map, the
blocks, the ops) and does not run kernels itself; the linears are `exl3i_dense` and the token table is `embed_exl3i`.

## What it serves

- **The trunk**: the decoder layers of the family: gated attention layers, gated delta-net (GDN, linear-attention)
  layers, the gated MLP, rmsnorm, rope. The blocks are `rad_block_attn_gated_exl3.h`, `rad_block_gdn_exl3.h`,
  `rad_block_mlp_exl3.h`.
- **The linears**: each EXL3-V3 weight is served through `exl3i_dense` at the rate its container carries (any rate in
  1/8 steps), with codebook mad (the one codebook), and the activation mode of its `exl3.act.<weight>` key (f16, a8t, a8g<N>).
  `exl3_dense_op.h` checks each weight's encoding and picks its mode; a mode no kernel serves fails the load by name.
- **The token embedding**: `token_embd.weight` as an exl3i trellis table (`embed_exl3i`, codebook mad, rows
  natural or R16), as a table-quantised fwht128 table (`embed_tq`), or as a plain bf16 table.
- **The head**: `output.weight` as an exl3i head in R16 row order (the rows of the head are stored permuted), and the
  drafter's candidates rescored against it by `exl3i_rerank` (on one rank only).
- **The drafter**: DFlash2 when the container carries a `draft.` block (`arch/common/rad_block_dflash2.h`), fed by the
  trunk's taps. Its logits are rescored against the trunk's head, or against the recipe's `dflash.rerank_head`.
- **The decode step**: small ops fused where a kernel serves them (`exl3_fuse.h`: `addnorm`, `gdn`, `qk`, `gate`). The A8
  activation quantiser (AQ) feeds the linears its rows directly, also in the decode band for the mad GEMV. The test
  compares each with the chain it replaces through test pins (`Exl3TestPins`, `exl3_dense_op.h`) that nothing in a
  served engine sets.
- **Multi-instance** (`rad_arch_multi_instance`), as `qwen35_fp8` and `gemma4_exl3`: every per-instance state is
  indexed by slot, so two engines in one process (a fleet with two Qwen3.5 / 3.8 EXL3 models) serve their own.

Not served: the V1 / V2 `exl3` containers (no importer for them in this tree).

**Tensor parallel (TP2 / TP4).** The trunk's exl3i weights serve sharded: the loader cuts each plane in its own
elements (the record by 16-row groups, suh / suh.1 along K, svh along the rows), so the rank owns its rows of a
row-parallel projection (q|k|v, z, gate|up, qg) or its K of a column-parallel one (o, ssm_out, down); the row-parallel
outputs carry an `all_reduce`. The fused GDN a | b (`ssm_ab`) serves whole on every rank -- its a / b rows are not a
slice of the trellis record -- and the block reads the rank's own value heads' gate and beta as column views of the
full output. The R16 head (the rows stored permuted) likewise serves whole on every rank, over the whole vocabulary
(the engine reads rank 0); a natural-order exl3i head row-shards with the vocabulary. The trellis token table is read
whole on every rank, as at one rank. `exl3i_rerank` (the drafter's rescoring against the trunk's head) stays at one
rank.

## The routed build (qwen35moe)

The same source builds a second translation unit (`qwen35moe_exl3.cpp`, the engine's own two-TU
pattern: the selection key is the (arch_id, quant) pair, matched exactly, one .so per pair) that
serves the routed family -- Ornith-1.5-35B-A3B and the rest: arch `qwen35moe`, quant `exl3`.

- **The trunk**: the dense build's trunk as above (gated attention, GDN, the `exl3i_dense`
  linears, `embed_exl3i`, the R16 head). The dense MLP is not served.
- **The routed experts**: the checkpoint's experts arrive as exl3i records (any rate in 1/8
  steps, codebook mad; `plugin/exl3quant` writes them as
  `blk.<L>.ffn_{gate_up,down}_exps.<E>.weight`) and the MoE block
  (`rad_block_moe_q_exl3.h`, `MoeQEXL3`: this branch's `arch/common/rad_block_moe_q.h` carried
  whole and renamed, the plugin's own way) runs them through `moe_exl3_gate_up` /
  `moe_exl3_down` (the interface of `plugin/exl3import/include/exl3i_moe_abi.h`): the stock op
  names and schema, the format's rate in the `dtype` slot, `codebook` mad, `a_rot` = 0.
- **The shared expert**: the block's own dense arm over plain bf16 weights (the block's bf16
  rails: every linear of this build is an exl3i expert or a plain bf16 weight, so the geometry
  reads `w_bf16`, no activation code pair).
- **Tensor parallelism: expert parallel.** The format-15 record has no width slice, so at W
  ranks each rank owns a contiguous run of whole experts (`n_expert` must divide by W; the
  per-rank count must be even for the two parity tables). The router stays replicated and the
  per-layer collective adds the partials; the shared expert's width slices by columns. TP1/2.
- **The MTP head**: the container's own head, with its own routed leg (its own experts and
  shared arm) under the same block.
- **Media**: the stock vision tower beside the experts when the container carries one and the
  deployment asked for media.
- **Refused by name**: a dense container (that is `qwen35`), a DFlash2 drafter container (this
  build serves the trunk only), experts in a form the exl3i rows do not serve (plain bf16), an
  uneven expert split, and a shared width that does not divide into 128-blocks over the ranks.

## Files

- `qwen35_exl3.cpp`: the architecture: the names map, the declaration of the graph, the step's ops.
- `exl3_dense_op.h`: the per-linear op (the encoding check, the act modes, the shared row buffers for AQ).
- `exl3_fuse.h`: the step fusions and their switch.
- `rad_block_*_exl3.h`: the attention, GDN and MLP blocks.
- `qwen35moe_exl3.cpp`: the routed translation unit of the same source (the ids and the
  `QWEN35_EXL3_MOE` define; the body is `qwen35_exl3.cpp`).
- `rad_block_moe_q_exl3.h`: this branch's MoE block carried as `MoeQEXL3` (renamed, so the
  standalone build never mixes it with the installed core's MoeQ). Keep it in step with
  `arch/common/rad_block_moe_q.h` on this branch.
- `qwen35_exl3.h`: the plugin's declarations and static structures. `RADIANCE_VERSION`: the radiance version it targets (2.2.0).

## Build and test

```
cmake -S plugin/qwen35_exl3 -B build-qwen35 -G Ninja -DCMAKE_PREFIX_PATH=<radiance install, plugin ABI 44>
cmake --build build-qwen35 -j
ctest --test-dir build-qwen35 -R qwen35_exl3_test --output-on-failure
```

The test (`tests/qwen35_exl3_test.cpp`) is host-only: it declares the architecture on fake containers (a mixed
container whose weights answer exl3i encodings) and checks the refusals (an unknown act value, a shared-input group
given two act modes, a 256-row ssm_ab) and the tensor-parallel split: the exl3i planes declared at the rank's extents
(TP2, row and column shards), the whole container at TP2 / TP4 (sharded trunk, whole R16 head with the whole-vocab
logits, whole ssm_ab and trellis table, one all_reduce a row-parallel output, the step lint clean at both edge
ranks). It needs no GPU; the device rows are checked by the exl3i tests (which cover the sliced planes through the
layout hooks and a launch).

The routed build is in the same test (`test_moe_exl3i`): the second translation unit on a fake
routed container -- the two builds' mutual refusals, plain bf16 experts, a codebook the exl3i
read refuses, an uneven expert-parallel split, a shared width that does not divide over the
ranks, the full 64-layer declaration (64 routed expert pairs, 48 GDN, 16 full attention) and
the step (the plugin's norm leg, the routed ops, the shared gate).

## Numbers

The step-pass measurements (what was fused, the decode step by family) are in rad-exl3-mix under
`docs/plugins/qwen35_exl3/PERF.md`.
