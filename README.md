# radiance · DARTree

This is the `dartree` branch of a [radiance](https://codeberg.org/StillDeadcode/radiance) fork: the
C++/HIP inference server for AMD GPUs, with speculative-decoding, DFlash2 and kernel optimisations
built and tuned on **Qwen4-35B-A3B** (`IQ4R-v4` and `IQ8R`) on two Radeon AI PRO R9700 cards
(gfx1201, 32 GB each, TP=2).

It is a working branch, not a release: rebased cleanly onto upstream radiance **v2.5.0**, with
targeted speculative-decoding, runtime and RDNA4 kernel work.

## What is in it

- **Qwen4-35B-A3B (`qwen4_moe` / `qwen4exp_fp8`):** full support for Qwen4-35B-A3B (GQA8,
  sliding-window paged attention for decode & prefill `WIN=1`, `H256 GQA8 BS4`, `G8_TSEL`/`G8_USEL`,
  RAM-placed n-gram table with `all_vram` weights).
- **DFlash2 Adaptive Verify Truncation (`--draft-depth adaptive`):** truncates DFlash2's verify
  batch dynamically (`k=1..7`, up to `15`) based on the running draft-head confidence product
  (`--draft-depth-stop`), avoiding wasted MoE expert reads on low-probability tail tokens.
- **DFlash2 5-layer replication (`RADIANCE_DF2_REPL=1`):** replicates DFlash2's 5 lightweight
  transformer layers across TP ranks (`+56 MiB` VRAM/card), eliminating **10 PCIe `all_reduce`
  collectives per decode step** while keeping vocab-parallel `draft_head` sharded.
- **DARTree & Coupled drafting:** adaptive draft trees for MTP / block drafters, lossless coupling,
  traversal verification, load-aware draft depth and suffix decoding (`--draft-suffix`).
- **Prefix store and caches:** persistent prefix store with LRFU scores, admission and write budget,
  plus in-step tail snapshots for fast prefix resume.
- **Scheduler & transport:** `prefill-span`, `prefill-span-pass: step`, `prefill-span-first`, and
  `tp-wire: wht6` (`tp-wire-min-kb: 256`) to compress large prefill all-reduces while keeping decode
  100 % exact BF16.
- **Kernels (libr4d):** `hc_read_fused_kernel` tuned for `n=2048` (`PER=8`, `ta=24` for
  `rows>=4 && lr<=256` to avoid 4-block wave spill on 64-CU gfx1201), sliding-window paged prefill
  and decode attention, plus ported `RadianceHy4Flash` AQL blit / tierexec runtime optimisations.

## Measured (Qwen4-35B-A3B + DFlash2 Adaptive, 2× R9700 @ 330 W, TP=2, BetterBench)

All runs measured with BetterBench `--quick` using Qwen4 standard sampling
(`temperature=1.0, top_p=0.95, top_k=20`, `ngram-placement: ram`, `placement: all_vram`, 0 expert
swaps, 0 preemptions):

| Metric | **IQ4R-v4 (`stop=0.65`)** | IQ4R-v4 (`stop=0.85`) | IQ8R (`stop=0.85`) |
|---|--:|--:|--:|
| **Combined decode (weighted median)** | **322.1 tok/s** | 299.9 tok/s | 282.8–301.5 tok/s |
| **Reasoning mean / Answer-only decode** | **328.9 / 331.6 tok/s** | 310.6 / **371.8** tok/s | 295.3 / 349.9 tok/s |
| **`math` / `json` / `code` median** | **411.2 / 408.9 / 331.3 tok/s** | 379.8 / 369.8 / 311.0 tok/s | 369.5 / 296.0 / 306.8 tok/s |
| **`summarization` / `file_edit` median** | **321.9 / 284.4 tok/s** | 281.8 / 270.2 tok/s | 276.7 / 260.2 tok/s |
| **`chat` / `prose` median** | **244.5 / 232.8 tok/s** | 235.3 / 225.0 tok/s | 239.2 / 224.3 tok/s |
| **TTFT p50 / Update p99** | **27 ms** / 12.1 ms | 28 ms / **11.7 ms** | 38 ms / 14.8 ms |
| **Concurrency `c=1` per-req (48 reqs)** | **299.5 tok/s** | 279.7 tok/s | 283.7 tok/s |
| **Concurrency `c=2 / 4 / 8` busy** | **331.4 / 443.0 / 640.5 tok/s** | 317.1 / **460.6** / 625.8 tok/s | 309.0 / 389.3 / 590.5 tok/s |
| **Prefill 16K / 32K / 64K median** | 13,097 / 13,431 / 13,483 tok/s | 13,097 / 13,431 / 13,483 tok/s | **13,698 / 14,067 / 14,100 tok/s** *(peak 14,554)* |
| **VRAM per card** | **22.45 GiB** | **22.45 GiB** | 29.61 GiB |

Compared to fixed-depth DFlash2 (`k=7`, 231.9 tok/s combined on IQ8R), **IQ4R-v4 + DFlash2 Adaptive
(`stop=0.65`) + 5-layer replication** reaches **322.1 tok/s combined (+38.9 %)**, **>400 tok/s** on
`math` and `json`, and **640.5 tok/s** busy throughput at concurrency 8.

## Example config (Qwen4-35B-A3B IQ4R-v4 + DFlash2)

```yaml
server:
  host: 127.0.0.1
  port: 8011
models:
  qwen4-35b-a3b:
    model: /root/models/Qwen4-35B-A3B-Radiance-IQ4R-v4/qwen4-35b-a3b-iq4r-v4-df2.rad
    tp: 2
    max-model-len: 200000
    kv-cache-dtype: i8
    max-num-seqs: 8
    placement: all_vram
    embedding-placement: vram
    ngram-placement: ram
    max-num-batched-tokens: 8192
    prefill-span: 2
    prefill-span-pass: step
    prefill-span-min: 0
    prefill-span-first: on
    tp-wire: exact
    tp-wire-min-kb: 256
    prefix-cache-mib: 16384
    prefix-cache-ttl: 0
    busy-prefill-chunk: 1088
    prefix-resume: nearest
    num-speculative-tokens: 7
    draft-verify: traversal
    draft-coupling: on
    draft-depth: adaptive
    draft-depth-stop: 0.65
```

Run with:

```sh
RADIANCE_DRAFTER=dflash2 RADIANCE_HOME=build/radiance_home \
  ./build/bin/radiance --config qwen4-35b-a3b-iq4r-df2.yaml
```

### Key options & environment variables

| Option / Env | Default | Purpose |
|---|---|---|
| `draft-depth: adaptive` | `fixed` | Dynamic DFlash2 verify truncation (`k=1..7`, up to `15`) based on draft-head confidence |
| `draft-depth-stop` | `0.85` | Confidence-product cutoff (`0.65` recommended for IQ4R-v4, `0.85` for IQ8R) |
| `draft-depth-min` | `1` | Minimum verify rounds per step |
| `ngram-placement: ram` | `vram` | Keeps Qwen4's PLE n-gram table in host RAM so all MoE experts fit in VRAM (`placement: all_vram`) |
| `prefill-span: 2` | `4` | Prefill step span (`2` gave the best 16K–64K prefill throughput on 2× R9700) |
| `tp-wire: wht6` + `tp-wire-min-kb: 256` | `exact` | 6-bit WHT wire compression for large prefill all-reduces only; single-seq decode stays 100 % exact BF16 |
| `RADIANCE_DRAFTER` | auto | Select drafter when both are present (`dflash2`, `mtp`, or `both` for `rad_convert`) |
| `RADIANCE_DF2_REPL` | `1` (`n_embd<=2048`) | Replicates DFlash2's 5 layers across TP ranks (0 per-layer `all_reduce`); set `0` to shard |
| `RADIANCE_DF2_RHO` / `RADIANCE_DF2_GAMMA` | `0` / `0` | Optional `argmax E[tok]/T(k)` truncation mode (`0` uses `draft-depth-stop`) |

Model containers:
- IQ4R-v4 + DFlash2: [`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4) (`qwen4-35b-a3b-iq4r-v4-df2.rad`)
- IQ8R: [`davetha/Qwen4-35B-A3B-Radiance-IQ8R`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ8R) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## Build from source

You need Linux, git, a C++20 compiler, CMake 3.21+, Ninja and ROCm (`hipcc`).

```sh
git clone --branch dartree https://github.com/Code000-211/RadianceDARTree.git && cd RadianceDARTree
./build.sh                                   # configure, build for the cards present, run the fast tests
```

Set `RADIANCE_HOME=build/radiance_home` when running from the build tree. For everything else
(other models, Docker, the full option list) see the upstream README and [`docs/GUIDE.md`](docs/GUIDE.md).

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE)
with any copy or derivative. It credits the authors and lists the MIT-licensed code the tree
includes. The model weights are not covered: each keeps the license of the model it was converted
from.
