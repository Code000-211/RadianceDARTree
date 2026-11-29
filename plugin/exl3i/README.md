# exl3i -- EXL3-V3 linears and token embeddings on RDNA4 (gfx12)

One codebook: **mad**.

The radiance kernel plugin for EXL3-V3 weights: a trellis-coded weight at any rate in 1/8 steps (K = m/16, from 0.125
to 8 bits a weight), decoded on the GPU in the GEMM itself. Radiance at plugin ABI 44, interface version 5
(`include/exl3i_abi.h`). Device code is gfx12: gfx1201, gfx1200 or gfx12-generic (one object for both chips; the
loader takes an exact-chip object first). Every measured number here is gfx1201's. The host parts build and test
without a GPU.

## What it serves

Rows of the op `exl3i_dense` (radiance picks the path by the launch's real rows and the act mode):

| row | act | what it does |
|-----|-----|--------------|
| `exl3i_gemm_nt` | f16 / bf16 | the f16 WMMA kernel. Below 512 rows it is the whole linear; from 512 rows a two-pass prefill (T2: the decoded plane once per launch). |
| `exl3i_gemm_nt_a8` | `a8t`, `a8g128`, `a8g256`, `a8g512`, `a8g1024` | the A8 path from 512 real rows: rows rotated and quantised to int8 once (actq), the trellis decoded once per column chunk into an int8 plane (wdec8), then radiance's i8a8 GEMM. Below 512 rows it falls back to the f16 row. mad at `a8g128` with 1 to 8 rows takes the byte-sum GEMV (`exl3i_mad.hip.h`). |
| `exl3i_actq` | (producer side) | the A8 quantiser for up to four consumers of one x (AQ, interface version 5): optional pre stage (rmsnorm, silu_mul, mul), residual add, packed rows. |
| `exl3i_rerank` | (head) | logit rerank against an exl3i head for the drafter's candidates (up to 256 a row). |
| `embed_exl3i_gather` / `ref_embed_exl3i` | (token table) | the token embedding gathered from an exl3i trellis table: device row and host row (the reference). |
| `embed_tq_gather` / `ref_embed_tq` | (token table) | the token embedding from a table-quantised fwht128 table: device and host rows. |

Codebook: **mad** (IQR's computed code on the int8 grid, byte-sum form; the linears, the A8 path and the token table). Any other
codebook name is refused by name (`RAD_E_DTYPE` at the op's parse, `RAD_E_FORMAT` at the encoding
read), so a container that names one fails at load.

Per-weight activation modes come from the container's `exl3.act.<weight>` key (`include/exl3_act.h`): `f16`, `a8t`,
`a8g<N>` (N a multiple of 128). A value the parser does not know is refused, never read as f16.

Not in this plugin: the int4-activation (A4) path and the V1 / V2 f16 kernels.

## MoE: routed experts (`moe_exl3_gate_up`, `moe_exl3_down`)

The gate/up and the down projection of a routed mixture of experts whose weights are exl3i records -- the same record,
`suh` / `suh.1` / `svh` planes and rates as a trunk weight, so `exl3quant` / `exl3import` make an expert exactly as they
make a trunk linear (gate_up stacked: gate rows then up rows with `suh.1`; down plain). The contract is
`../exl3import/include/exl3i_moe_abi.h` (interface version 4): radiance-exl3's two ops (routing by `sorted_tok` /
`expert_offset`, one weight TABLE a plane a parity class, `h_rot`) on the STOCK op names and schema
(exl3/include/exl3_abi.h) -- the `dtype` slot carries the format's rate (exl3i_rate_parse; a stock value is refused),
`codebook` is `mad`, `a_rot` = 0, `bi` / `xring` 0 only -- so the stock and the exl3i libraries load into one registry.

| row | domain | what it does |
|-----|--------|--------------|
| `exl3i_moe_gate_up` | device | units pass, then a workgroup a (unit, 128 output columns): token rows gathered, x `suh` / `suh.1`, rotated; both halves decoded in registers; f16 WMMA; output rotation x `svh`; `h = f16(silu(gate) * up)`, both sides clipped to `limit` with `limit > 0`; with `h_rot = 1` rotated by down's `suh` |
| `exl3i_moe_down` | device | the same over the sorted `h` rows (read as given with `h_rot = 1`), bf16 `y` |
| `ref_moe_exl3i_gate_up`, `ref_moe_exl3i_down` | host | the references (`moe_ref.c`): the contract step for step, the oracle's decode |

- **Forms.** DECODE (a pass of at most 16 tokens: one 16-row tile a workgroup, the workgroup rotates its own rows, two
  dispatches an op) and PREFILL (4 tiles = 64 rows a workgroup, a prep dispatch rotates the rows, three dispatches). Both
  give the same bits for a row (`test_moe` B). `EXL3I_MOE_FORM=decode|prefill` forces one (tests, benches).
- **Units.** `exl3i_moe_units_kernel` turns `expert_offset` into (expert, row range) units once a launch and zeroes the
  rows no expert owns; an empty expert costs nothing, a long run is several units. The scratch holds the unit table and
  the rotated rows; nothing persists between launches (no counters).
- **Activations: f16** (the input rotated to fp16, f16 WMMA) -- the shared stock schema carries no activation key; the
  dense op's A8 path starts at 512 real rows of ONE weight; a routed run is rarely that long, so an A8 form for experts
  is its own design (open).
- **Numerics.** A row's arithmetic is the dense linear's (`rotate128`, one WMMA a 16 k ascending, `epilogue_block`).
  Against the host reference the device is within rounding, not byte-identical (the rotation's single rounding, WMMA sum
  order): `test_moe` bounds `h` at max |ref| / 256 and `y` at one bf16 ulp of the largest output (max |ref| / 128).
- **Not carried over from the exl3r4d MoE library** (each would be its own port): the `a_rot = 1` form
  (`moe_exl3_prep_gu` writes it; the rows refuse `a_rot = 1`), the fused `moe_exl3_gate_up_down`, the `_mod4` four-class
  forms and classes of different width (the intra-expert width split for TP2 / TP4), the persistent / counter launches
  and the staged K loops, the T2 two-pass form for long runs, and glu (the shared schema has no slot for it; gate_up is
  silu). `bi` and `xring` exist in the shared schema; the rows refuse a nonzero value.
- **Tensor parallelism: experts whole on their rank.** At W ranks the routed block gives rank r the experts
  `[r E / W, (r + 1) E / W)` whole (expert parallel; E / W must be even for the two parity tables), each rank runs these
  ops over its own tables, and the block's all-reduce sums the ranks' gathered outputs; no rank holds a slice of an
  expert. Declared and stepped under the test fakes at TP1 and TP2 (`arch_test`); TP4 is the same split (32 of 128 a
  rank) and has not been run. An architecture that slices every expert
  (qwen4exp's parity split) is refused for exl3i experts until the two-width / `_mod4` forms exist.
- **Architecture.** `arch/common/rad_block_moe_q.h` (the MoeQ block) reads an expert in the `exl3i` scheme as format 15
  (`Config::expert_exl3i`) and declares / issues these ops (`declare_exl3i`, `issue_exl3i`): two parity tables a plane,
  `h_rot = 1`, `a_rot = 0`, each projection at its own rate (the `dtype` slot), the block's `swiglu_limit` as the op's
  `limit`. The op names and the schema are the core-EXL3 family's, so the stock and the exl3i kernel libraries load
  together; the rows are apart by their constraints (codebook `mad`, `a_rot` = 0) and the rows refuse a `dtype` value
  they do not decode, by name. Any plugin on that block with bf16 activations takes it; `tests/arch_test` runs the HYV3
  bf16 plugin (dense layer + routed layer with a shared expert) with exl3i experts at one and two ranks.

### The codebook hook

Everything above sits on ONE decode on each side; nothing else in the MoE files names a codebook:

- **Host:** `exl3i_decode_what_rows()` (`../exl3import/common/exl3i_decode.h`), which `moe_ref.c` calls once an expert.
  Its codebook is `exl3i_codebook_value(state, cb)`.
- **Device:** the rate policy `R` of `exl3i_rate.hip.h`, a template parameter of every kernel in `exl3i_moe.hip.h` (used
  in exactly one line, `plan.decode(w)` in `moe_pass`). The mad-only shortcuts of the dense decode form (DQ: grid indices
  into the WMMA, the byte-sum GEMV) are deliberately not used by the MoE kernels.

A new codebook `X` implements:

1. `exl3i_decode.h` / `.c`: an `EXL3I_CB_X` id, its name in `exl3i_codebook_name` / `_from_name`, and
   `exl3i_codebook_value(state, EXL3I_CB_X)` -> the fp16 bits of a 16-bit state's value (the oracle; the encoding's
   transform then reads `X/h128/k<rate>`).
2. `exl3i_rate.hip.h`: rate policies with `R::NW`, `R::words(m)`, `R(lane, m)` (the lane plan: `woff[2][NW]`) and
   `v8h decode(const unsigned (&w)[2][NW])` returning the lane's WMMA A fragment of fp16 values -- for the existing
   `RateInt` / `RateFrac` that is one more arm of `exl3i_fin16<CB>` / `exl3i_hash4<CB>` (the state extraction, the lane
   plans and the fractional rates are codebook-free).
3. One translation unit `exl3i_moe_X.hip` (three lines, as `exl3i_moe_mad.hip`) exporting `exl3i_launch_moe_X`, one more
   case in `moe.c`'s `op_launch`, and `X` in the rows' `RAD_CIN("codebook", ...)` (`rows.c`).

`tests/exl3i_gpu_test.hip` section A checks a policy's decode against the oracle bit for bit at every rate; `test_moe`
then needs no change (its cases name the codebook once, in `moe_fixture.h`).

## Files

- `rows.c`: the rows, their constraints (codebook, act, K and N in 128s), and the shape hook.
- `nt.c`: the host side of `exl3i_gemm_nt` and `_a8`: operands, dispatch, the scratch arenas, the record's layout hooks.
- `exl3i_nt.hip.h`, `exl3i_nt_mad.hip`: the f16 kernel (mad). `exl3i_rate.hip.h`: the decode
  policies (integer and fractional rates, the lane plans in `exl3i_plan*.h`).
- `exl3i_a8*.hip`, `exl3i_8a8.hip.h`, `exl3i_a8.h`, `exl3i_a8_dev.h`: the A8 path. `exl3i_mad.hip.h`: the mad GEMV.
- `exl3i_rerank.hip`, `rerank.c`, `rerank_ref.c`: the rerank row and its host reference.
- `embed_exl3i.*`, `embed_tq.*`: the two token-embedding gathers.
- `moe.c`, `moe_ref.c`, `exl3i_moe.hip.h`, `exl3i_moe_mad.hip`, `exl3i_moe_dev.h`, `exl3i_moe.h`: the routed-expert rows
  (host side and layout hooks, host reference, kernels; the imported parts are named in the root NOTICE).
- The oracle (every decoder is checked against it) is `../exl3import/common/exl3i_decode.c`; the record's encoding is
  `../exl3import/include/exl3i_encoding.h` (transform `<codebook>/h128/k<rate>`, `/r16` for the head's row order).

## Build

```
cmake -S plugin/exl3i -B build-exl3i -G Ninja -DCMAKE_PREFIX_PATH=<radiance install, plugin ABI 44>
cmake --build build-exl3i -j
```

With HIP and `RAD_GPU_TARGETS` including gfx1201, gfx1200 or gfx12-generic the library and the device tests build; without it the library is
left out and the host tests still build. `EXL3I_BUILD_ID` sets the build id the plugin reports.

## Test

- Host (no device): `ctest --test-dir build-exl3i -L host` -- `exl3i_plan_test`, `exl3i_plan_tab_test`,
  `exl3i_twopass_host_test` (the A8 arithmetic, the arena, dispatch and refusals with the launchers stubbed),
  `exl3i_rerank_host_test`, `embed_exl3i_test` (the embedding host rows against the oracle, bit for bit, mad),
  `exl3i_moe_host_test` (the routed-expert reference against the oracle's whole-weight decode in double; table forms,
  classes, the `h_rot` pair, the zero rule; the limit; the refusals), `exl3i_moe_schema_test` (in-tree: the shared
  moe schemas against the stock exl3's, as the loader compares them).
- Device (a gfx12 card): `ctest --test-dir build-exl3i -L gpu` -- `exl3i_gpu_test`, `exl3i_twopass` (and
  `exl3i_twopass_nofuse`, the A8 path's two passes), `exl3i_ks`, `exl3i_r16`, `exl3i_aq`, `exl3i_rerank`,
  `embed_exl3i_gpu_test`, `exl3i_moe` (the routed-expert rows against the host reference on synthetic experts:
  K 2 .. 6, 2.5, 4.125, 0.5, 7.625; 1 .. 64 experts; top_k 1 / 2 / 8; 1 .. 700 tokens; empty experts, protected rows,
  dropped slots; the bit-exact invariants; the refusals) (the executables `test_twopass`, `test_ks`, `test_r16`,
  `test_aq`, `test_rerank`, `test_moe`).
- Timing: `bench_twopass EXL3I.so --rate 4 --codebook mad --modes f16,a8,a8x,phases` (a driver, not a test).
- Timing of the routed rows beside the dense row: `test_moe EXL3I.so --bench` (a driver, not a test).

In radiance's tree the library builds with the engine when its GPU targets name a gfx12 target and installs as
`kernels/exl3i.so`; the tests above are part of the suite (`ctest -R 'exl3i|embed_exl3i'`), the host ones in the fast
tier, the device ones under `-L gpu`. `ctest -L oot` rebuilds the library out of tree as above and compares its device
code with the tree's.

The path a launch takes follows from its shape and act mode alone. The device tests and the bench compare each fast
form with the form it replaces through test pins (`exl3i_pin.h`, `exl3i_test_pin`, reached by `dlsym`): the A8
threshold and chunk, the decode form's K split, the mad GEMV, the one-row DOT form, the two-pass prefill form, the
residual rmsnorm's split and the fused A8 GEMM. A served engine never sets them.

## Numbers

The full records (kernel tables, the decode and prefill measurements, the A8 design) are not in this tree: they are in
rad-exl3-mix under `docs/plugins/exl3i/` (PERF.md, TWOPASS.md; A4.md for the W4A4 path).
