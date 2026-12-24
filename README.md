# RadianceTP4-Lab (Unofficial 4x R9700 TP4 Lab) THIS IS A FORK OF A FORK AND UNLESS YOU HAVE OPTANE DATACENTER DRIVES MANY SPEED ENHANCEMENTS WILL NOT APPLY TO YOU

> **Personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) — **not** an official Radiance repository.
>
> The parent lab tested its configs on a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`, ROCm 7.2, 210 W / -70 mV, 256 GiB host RAM)** setup. The goal of this repo is to test TP4 optimizations, publish reproducible configs for anyone running a similar 4x R9700 box, rebase onto each new upstream Radiance release, and upstream clean fixes back into main Radiance. Currently based on **Radiance v2.13.0** (`fdf733d9`, **ABI 53**).

## Changes in this fork

This fork builds on [Pearcenator/RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab).
The benchmark tables and production configs below describe the parent lab. The changes here
have host tests and a separate GPU compile check. They still need on-device timing and
numerical validation on this revision.

DeepSeek V4.1 reads `RADIANCE_DS41_CED_MODE` at model load. The default `stock` runs the
full prefill. Use `lab` for the parent lab's skip and compact paths or `replay` for the
tail replay adapted from [bakon's #1682](https://codeberg.org/StillDeadcode/radiance/pulls/1682).
Replay uses the same quantized output head and TP index split as ordinary prefill. It falls
back to full prefill when the batch needs earlier rows, for example for an interior checkpoint.
Unset `RADIANCE_DS41_CED_SKIP`, `RADIANCE_DS41_CED_COMPACT` and `RADIANCE_DS41_CED_REPLAY`.
Even `0` on a legacy switch prevents startup.

Engram defaults to mapped files. To try direct reads for codes while keeping scales mapped,
set these variables on the server process before loading the model.

```dotenv
RADIANCE_ENGRAM_READER=hybrid
RADIANCE_ENGRAM_CODE_CACHE_MIB=8192
RADIANCE_ENGRAM_GATHER_AHEAD=1
RADIANCE_ENGRAM_DECODE=avx2
```

The example uses an 8 GiB code cache. The default is 128 MiB. Hybrid requires Linux,
direct I/O and a working io_uring setup. It fails startup if those requirements are missing.
See the [reader modes and checks](libavx/README.md#native-engram) for file layout,
cache sizing, diagnostics and a CPU test.

Hybrid drafting defaults to on for eligible heads. Explicit `--draft-hybrid off` in a preset
still wins. Use `--prefill-staging off` or `RADIANCE_PREFILL_STAGER=0` to disable the prefill
stager. Set `RADIANCE_DS41_U2_PACK10=0` to restore the older U2 tile limits independently of U1.

## Active Production Models & Verified Configs

[![RadianceTP4-Lab Production Model Decode and Prefill Benchmarks](docs/benchmarks/summary.svg)](https://pearcenator.github.io/RadianceTP4-Lab/)

**[Open Interactive Benchmark Dashboard (filter by model, decode/prefill curves, and history over time)](https://pearcenator.github.io/RadianceTP4-Lab/)** · Raw ledger: [`docs/benchmarks/history.json`](docs/benchmarks/history.json)

Measured on **Radiance `v2.13.0` + TP4-Lab (`meeow` W0–W5 + Profundus P1–P4 + TP3 fix)** (`BetterBench v26.12.2.2`, `210 W / -70 mV` per card, stock `1258 MHz` MCLK, `tp-wire: exact`, PCIe 4.0 x16 root ports; `--passes 20` on DS4.1 V2, ML5 Flash, Nano 95B, and Glimmer 1.5; `--passes 5` on live Qwen 4 prod, QFN, and ERNIE; Hy4 CAST v3 from `v2.12.0`, Hemmingway 1.5 from `v2.11.0`):

| Model | Role / Quant | Container / Weights | Weighted Decode | Prefill 16K | Code / Reasoning | TTFT p50 | Notes / Required Env | TP4 Config |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **Qwen 4 35B OpenCast** *(default live)* | 35B-A3B MoE (`IQ6R` + MTP-11 + OpenCast `4.1.0`) | Local IQ6R + `.ocast` v2 (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn)) | **447.4 tok/s** | **11,388 tok/s** | 468.1 / 408.4 | 30 ms | Live prod (`4K/48G/tip-only`, `AR_CODED=1`, `HC_QUANT_E4M3=1`), `p99 12.0 ms`, `64K PF 11,200`, `19.57 GiB` KV | [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml) |
| **Mistral Nano 95B** | 95B-A7B latent MoE (`IQ8R`, `all_vram`, MTP-4) | [StillDeadcode/mistral-5-nano-iq8r-rtn](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn) or [Pearcenator TP4 RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD) | **333.7 tok/s** | **13,335 tok/s** | 335.5 / 297.7 | 38 ms | 20p (`RADIANCE_AR4_NB_CAP_OV=8`), **8.5 ms** p99, `64K PF 13,051`, `12.70 GiB/card` KV (`339.3` / `13,121` 5p) | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Qwen 3.8 Flash Next** | MoE (`IQR-V4`, 114 GiB, `all_vram`, i8 KV) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | **334.3 tok/s** | **8,489 tok/s** | 333.8 / 266.3 | 50 ms | 5p (`4K/n9`, `tip-only`), `10.58 GiB/card` KV, `p99 15.0 ms`, `64K PF 8,517`, `RADIANCE_HC_QUANT_E4M3=1` | [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml) |
| **Muse Glimmer 1.5 30B** | 30B multimodal (`IQ8R`, `all_vram`, DFlash2-15 + coupling, `bf16` KV) | [Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | **254.6 tok/s** | **5,522 tok/s** | 223.7 / 226.5 | 83 ms | 20p (`p99 21.6 ms`, `64K PF 5,182`, `13.58 GiB` KV); opt-in `draft_tree`: `c=4 543.8`, `c=8 647.5` | [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml) |
| **Hy4 Flash Auto Router** | 220B MoE (`IQR-V4`, 141 GiB, CAST v3 `hy4:auto`) | Local `hy4-flash-iqr-v4-np.rad` + CAST v3 GGUF | **201.0 tok/s** | **5,256 tok/s** | 205.0 / 185.3 | 51 ms | `201.0` w/ CAST v3 (`188.3` 5-pass unsteered on Wave 2, `186.4 / 175.2` code/reas, `p99 16.4 ms`, `5,281` 16K PF) | [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml) |
| **ERNIE 5.5 Flash Preview** | MoE (`IQ8R` + `IQR-V4`, 121 GiB, DSpark-7) | Local `ernie55-u21.rad` (or [gostar77 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance)) | **149.2 tok/s** | **2,607 tok/s** | 165.0 / 139.5 | 78 ms | 5p (`prefill-staging: "off"`, `p99 32.5 ms`, `64K PF 2,252`, `3.78 GiB` KV) | [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml) |
| **Mistral Flash 422B (Pruned `IQ3R` GPTQ)** | 422B-A24B latent MoE (`IQ3R` `u3`/`u4` GPTQ, 165.60 GiB, MTP-3 + Suffix) | [Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD) | **146.7 tok/s** | **4,644 tok/s** | 145.5 / 134.6 | 103 ms | 20p (`dual_lane=1`, `p99 26.0 ms`, `64K PF 4,625`, `4.23 GiB` KV); `DUAL_LANE=0` 5p `152.1 t/s` / `4,408` 64K PF | [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) / [`TP2 192G`](configs/tp2-nemochonk-flash-192gib.yaml) |
| **Hemmingway 1.5** *(v2.11.0)* | 27B fine-tune (`IQ4R-S`, 14 GiB, TP2 `all_vram`) | [gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) | **133.1 tok/s** | **3,870 tok/s** | 127.4 / 110.6 | 87 ms | TP2 `all_vram` with adaptive MTP-5 (retained from v2.11.0 baseline) | [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml) |
| **DeepSeek V4.1 Flash 1214 V2** | MoE + MLA + Engram + MXFP4 DSpark (`1.83 bpw` IQR-V4, 236.1 GiB) | [Pearcenator/DeepSeek-V4.1-Flash-1214-V2-IQR-V4-1.83bpw-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-V2-IQR-V4-1.83bpw-RAD) | **119.5 tok/s** | **6,429 tok/s** | 116.2 / 94.3 | 96 ms | 20p (`prefill-staging: "off"`): **`7,459 t/s` 64K PF**, **`7,098` 32K**, `p99 26.4 ms`, **`9.51 GiB/card` KV**; TP3 fixed (`#3`) | [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) / [21-preset matrix](configs/tp2-ds41-128gib.yaml) |

<!-- UPSTREAM-PRS:START -->
## Upstream PRs Carried Here (Not Yet in Base Radiance)

Base upstream release: **[Radiance `v2.13.0`](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.13.0)** (`fdf733d9`, ABI `53`). Carrying **19** upstream PRs (13 open, 6 closed).

| Upstream PR | Author | Area | What It Adds | Live Upstream Status |
| --- | --- | --- | --- | --- |
| [#1681](https://codeberg.org/StillDeadcode/radiance/pulls/1681) | gregnetau | Device / Host Pinning | Lock ROCr shared host ranges and warn when vm.compact_unevictable_allowed=1 | Open upstream |
| [#1680](https://codeberg.org/StillDeadcode/radiance/pulls/1680) | bakon | Config / Prefill Staging | Add --prefill-staging on\|off flag (extended in vram_budget.cpp + engine_bringup.cpp to skip ring reservation) | Open upstream |
| [#1657](https://codeberg.org/StillDeadcode/radiance/pulls/1657) | ErikBAndersen | Muse Glimmer / libr4d | Windowed decode rows (gqa16w) for sliding layers at q_len <= 16 | Open upstream |
| [#1649](https://codeberg.org/StillDeadcode/radiance/pulls/1649) | sodre90 | libr4d / DeepSeek V4.1 | Keep fast index_score and 2-level index_topk active past 262,144 positions | Open upstream |
| [#1645](https://codeberg.org/StillDeadcode/radiance/pulls/1645) | gostar | libr4d / Pixtral Vision | Sweep all M bands per N-tile for M>=2048 in gemm_bf16_nt_tiled | Open upstream |
| [#1644](https://codeberg.org/StillDeadcode/radiance/pulls/1644) | gostar | libr4d / Pixtral Vision | Generalize 1-pass WMMA FlashAttention embed_attn to head_dim 128 | Open upstream |
| [#1643](https://codeberg.org/StillDeadcode/radiance/pulls/1643) | gostar | NemoChonk / Pixtral Vision | Run replicated Pixtral encoder only on stage lead rank | Open upstream |
| [#1641](https://codeberg.org/StillDeadcode/radiance/pulls/1641) | foolian25 | Engine / Bringup | Fix TpCardPause self-deadlock loading an n-gram model next to a resident engine | Open upstream |
| [#1675](https://codeberg.org/StillDeadcode/radiance/pulls/1675) | demilenos | Muse Glimmer / libr4d | Fuse attention gating and rotated o_proj quantisation via gate_had_quant_i8g | Open upstream |
| [#1673](https://codeberg.org/StillDeadcode/radiance/pulls/1673) | gregnetau | Device / Host Pinning | Advise MADV_NOHUGEPAGE after pin_pieces locks host memory to stop khugepaged stalls | Open upstream |
| [#1672](https://codeberg.org/StillDeadcode/radiance/pulls/1672) | gregnetau | libr4d / DeepSeek V4.1 | Walk live experts in r4d_ggml_wmma_moe at every decode height when sharded across ranks | Open upstream |
| [#1668](https://codeberg.org/StillDeadcode/radiance/pulls/1668) | Pearcenator (vick2djax) | libquant / GPTQ TCQ | Refuse tcq_order=1 with tcq_colf=1 (prevents un-unpermuted scale.col) | Open upstream |
| [#1581](https://codeberg.org/StillDeadcode/radiance/pulls/1581) | Pearcenator (vick2djax) | DSpark / DeepSeek | Truncate DSpark post-backbone head, top-k, and walk to draft-depth-max | Closed upstream (review) |
| [#1430](https://codeberg.org/StillDeadcode/radiance/pulls/1430) | Pearcenator (vick2djax) | DeepSeek V4.1 / Scheduler | History-end chat snapshots, helper-thread Engram gather-ahead, and checkpoint-guarded CED prefill skip | Closed upstream (review) |
| [#1537](https://codeberg.org/StillDeadcode/radiance/pulls/1537) | gostar | TP4 Collectives | all_reduce2: pack two messages through one exact TP4 collective | Closed upstream (review) |
| [#1561](https://codeberg.org/StillDeadcode/radiance/pulls/1561) | ErikBAndersen | Engine / Offloaded Prefill | Choose prefill chunk size from host-tiered expert traffic with mid-chunk resume checkpoints | Closed upstream (review) |
| [#1493](https://codeberg.org/StillDeadcode/radiance/pulls/1493) | ErikBAndersen | Engram / Host Pinning | Pin the n-gram table's host copy alongside its disk read | Closed upstream (review) |
| [#1495](https://codeberg.org/StillDeadcode/radiance/pulls/1495) | meeow | Muse Glimmer / libr4d | Extend gemm_i8a8_multi_m16 to group=256 (IQ8R) and fuse Q+gate+K+V | Open upstream |
| [#1590](https://codeberg.org/StillDeadcode/radiance/pulls/1590) | demilenos | Prefix Cache | Prefer keeping checkpoints needed by queued text requests | Closed upstream (review) |

**Lab-only stacks not yet PR'd upstream:**
- **DeepSeek V4.1 V2 TP4 Stack (Waves 4-7C):** u1_pack10, fused ar_mhc_pcn_hq_tail, swiglu_clamped_had_quant_i8g, pitched-Y gemm_i8a8, 16 MiB weight prefetch, CHAIN_MAX_ROWS=64, lock-free EMA depth cut, 3+ width 0-spill pinning, RADIANCE_ENGRAM_ODIRECT=1, and opt-in RADIANCE_DS41_EFFORT_TIERS=1
- **NemoChonk TP4 Super-Optimizations & Upstream Safety Guards:** Fused wres_write_read_rmsnorm_had_quant_i8g (toggleable via RADIANCE_ML5_WRN_FUSE=0|1), Wave 1C group=128 ar_rmsnorm_had_quant_i8g_4rank, #1515 router_fuse guard for sigmoid_logit n_group<=1, and 6 TP4 safety guards on merged #1592 ar_wres_write_4rank (wire!=0, alias, M/max_numel bounds, decode-only chaining, Wres4Args pad=0, min_coded slot_bytes floor)
- **Lab Plugins, Configs & Benchmark Dashboard:** 20-cell DeepSeek & 8-model TP4 verified configs, tools/ds41_presets.py, plugin/glm (Hy4), out-of-tree OpenCast v2 ABI 53 build support, YAML/radisa CI checks, live Codeberg PR tracker, and interactive BetterBench dashboard

_Auto-checked against Codeberg on Dec 23, 2026 at 11:29 AM CST via [`scripts/sync_upstream_prs.py`](scripts/sync_upstream_prs.py) (manifest: [`docs/carried_prs.json`](docs/carried_prs.json))._
<!-- UPSTREAM-PRS:END -->

## Recent Fix Release (`reasoning_effort` & `block-fp8` Refusal)

Pull the latest `main` commit if you run DeepSeek V4.1 Flash (or any multi-model server using `RADIANCE_DS41_EFFORT_TIERS=1`):
- Fixed 7 `reasoning_effort` server bugs where `max`, `xhigh`, YAML defaults, or `/v1/responses` and `/tokenize` requests could silently drop to `high` (`75`), mishandle integer `1..100` efforts, let `null`/`""` kwargs mask defaults, or apply DeepSeek numeric tiers to non-DeepSeek models.
- Added a clean `"block fp8"` startup refusal for retired `fp8_e4m3*e8m0[32x32]` containers instead of falling through to a confusing BF16 widening error.

## Quick Build & Serve (4x R9700, `gfx1201`)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j

# Example: serve Qwen 4 35B OpenCast (edit model/vector paths in configs/tp4-qwen4-35b-opencast.yaml)
RADIANCE_HOME=$PWD/build/radiance_home \
OPENCAST_BUNDLE=/path/to/control-vector.ocast \
RADIANCE_HC_QUANT_E4M3=1 \
  ./build/bin/radiance --config configs/tp4-qwen4-35b-opencast.yaml
```

> **ABI note:** `RAD_ABI_VERSION` is `52`. Build `radiance`, in-tree plugins (`build/radiance_home/kernels/*.so`), and any out-of-tree plugin (such as v2 `opencast.so`) against the same checkout.

## Consolidated Single-Model Repos

Earlier single-model experiment repos are archived and redirect here:
- `Pearcenator/RadianceDeepSeek41` -> [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml)
- `Pearcenator/RadianceNemoChonk` -> [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) / [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml)
- `Pearcenator/RadianceErnie55` -> [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml)
- `Pearcenator/RadianceQwen4` -> [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml)
- `Pearcenator/RadianceHy4Flash` -> [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml)

Full hardware notes, [`v2.13.0` merge notes](docs/merges/2026-12-23-v2.13.0.md), OpenCast v2 ABI 53 plugin build steps, optimization queue, and automatic release/README sync policy live in **[`TP4-LAB.md`](TP4-LAB.md)**, **[`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md)**, and **[`docs/NEMOCHONK.md`](docs/NEMOCHONK.md)**. Upstream Radiance documentation follows below.

---

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Point `gfx1150`, Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode). Release notes and changelogs are published at [radiance.stilldeadco.de/changelog](https://radiance.stilldeadco.de/changelog/).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic`, `gfx1150` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Maincode Matilda Quokka 1 40B, Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1-1017](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [DeepSeek-V4.1-1214 IQ2_XXS + Vision + DSpark](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark) · [DeepSeek-V4.1-1214 uncensored (IQ2_XXS/IQ3_XXS + Vision + DSpark)](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint (DFlash2) | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), [Clef-2](https://huggingface.co/Cloudflare/clef-2) (35B-A3B), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net | `rad-convert` (`data/recipes/u2net-bf16.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B, FlashVSR+ (upscaling) | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket), Cohere Transcribe 2 (14 languages, word timestamps)| [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) · [Cohere Transcribe 2 BF16](https://huggingface.co/KharanHF/cohere-transcribe-2.0-radiance) |
| **Forced alignment** (`/v1/audio/align`, `timestamp_granularities` on speech) | Qwen3-ForcedAligner 0.6B (word times, 11 languages) | [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 51) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
