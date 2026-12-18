# Refill: Stable GPU Radix Sort without a Second Buffer

**Author:** Guo-Wei Huang

This repository contains the source code for the paper Refill, accepted at NTU-PP-MiniConf '26.  
The work was conducted as part of the 2026 Parallel Programming course at National Taiwan University (NTU).

## Abstract

Fast GPU radix sorts write every pass to a second array as large as the input, so they can sort data that fills at most half of the device memory.
CPU sorts avoid this array by recycling the memory of input already read, but give each thread private spare memory, which on a GPU grows with the hundreds of concurrent blocks; a shared pool instead makes blocks wait for one another and can deadlock.

We present Refill, a stable GPU radix sort that writes its output into chunks whose keys have already been read.
Its key idea is a rule we call *load before wait*: blocks take work in input order, and each block moves its keys into on-chip memory and returns their chunks before any step that can wait for memory.
We prove that under this rule 2R−1 spare chunks suffice for R buckets, independent of the number of keys and of concurrent blocks, and that some inputs need all of them.
For each pass, we also prove memory safety under the PTX memory model, stability, and freedom from deadlock under stated progress assumptions.

The result is either *chunked*, accessed through a map, or *contiguous*.
Refill sorts inputs up to 1.9× as large as CUB, NVIDIA's two-buffer sort.
It sorts 23.6 GB in 299 ms on an RTX 4090 and 78 GB in 590 ms on an H100, using only 64 MB and 174 MB of extra memory, respectively, at most 0.3% of the input.
Above half of the device memory, Refill is up to 2.1× faster than an in-place MSD radix sort and 4.1× faster than a host-assisted CUB sort.
On the RTX 4090, its chunked output is within 2% of CUB's throughput for inputs of at least 1 GB, and joins and group-bys that consume it directly handle tables of up to 23.2 GB, where CUB does not fit.

The scripts reproduce every number in the paper.

## Requirements

- An NVIDIA GPU. The paper used an RTX 4090 (sm_89) and an H100 (sm_90); we also ran it on an RTX 5090 (sm_120). For other GPUs, set `ARCH`.
- CUDA 12.8 or newer for the default `ARCH` (12.6 works with `ARCH="89 90"`; the paper used 13.5 on the 4090 and 12.6 on the H100), a C++17 host compiler and Python 3.
- `git`, `curl` and `unzip`, to fetch the third-party code.

## Hardware and environment used in the paper

| | RTX 4090 machine | H100 machine |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24 GB (25.3 GB usable), PCIe 4.0 x16 | NVIDIA H100 80GB HBM3 (SXM5, 700 W), ECC on |
| Host CPU | Intel Xeon w5-3435X, 32 threads | Intel Xeon Platinum 8480+ |
| OS | Ubuntu 24.04.5 LTS | Linux cluster node |
| Driver | 580.178.04 | 550.127.08 |
| CUDA | 13.5 | 12.6 (V12.6.85) |
| CUB | CCCL 3.5.0 | CCCL 3.5.0 |

All runs use default clocks and power limits and -O3, with no other programs on the GPU. All programs use one GPU except `twogpu`, which uses two H100s.

## Build

```bash
scripts/fetch_deps.sh          # CCCL 3.5.0, Koopman et al.'s partition, cubit -> third_party/
scripts/build.sh               # all programs -> build/
ARCH=89 scripts/build.sh test  # one program, one architecture
```

`build.sh` reads these environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `ARCH` | GPU architectures to compile for | `89 90 120` |
| `TUNE=h100` | the H100 tile sizes of the paper | RTX 4090 tile sizes |
| `DEFS` | extra `-D` flags, for example `-DIPT4=32` | none |
| `OUT` | output directory | `build/` |
| `NVCC`, `J` | compiler and number of parallel compile jobs | `nvcc`, 8 |

## Quick start

```bash
build/sort_keys                          # examples/sort_keys.cu: sort 2^28 keys through the API
build/test ip 1000000000 0               # Refill: 1e9 uniform 32-bit keys, contiguous result
build/test ipraw 1000000000 0            # Refill-C: chunked result
build/test cubdb 1000000000 0            # CUB with two buffers, for comparison
build/test ip 5900000000 0               # 23.6 GB, more than CUB can sort on a 24 GB card
```

The sorts check their output on the GPU: the order, a hash over all elements, and for pairs the order of equal keys.
`test ipraw` leaves a chunked result and is not checked itself; it runs the same passes as `test ip`, which is checked.
The applications check their results against the input.

## Using Refill

Refill is header-only.
Add `include/refill` to the include path and call `ip::sort`:

```cpp
#include "driver.cuh"
using namespace ip;
uint32_t* keys = ...;   // n keys in device memory
none* vals = nullptr;   // or a V* for key-value pairs
// key type, value type, log2 chunk size in keys (14 = 64 KB), keys per thread, mode 1 = near in place
Stats s = sort<uint32_t, none, 14, 44, 1>(keys, vals, nullptr, nullptr, n);
// keys now points to the sorted, contiguous result; s.extra is the extra device memory in bytes
```

To get Refill-C, pass `contiguous=false` and a `ChanHost` that receives the chunk map.
`apps/join.cu` and `apps/groupby.cu` show how to read the chunked result directly.

## Repository layout

| Path | Contents |
|---|---|
| `include/refill/ipsort.cuh` | Refill: tiles, chunk channels, maps, counters, queue, fences, restoring a contiguous result |
| `include/refill/plan.cuh` | Refill-P, planned placement |
| `include/refill/driver.cuh` | host side: allocation, passes, `ip::sort` |
| `tests/` | `test` (sort and check), `ptest` (Refill-P), `slack` (spare chunks needed, stress tests), `ablate`, `ablate_kv` (cost of each part), `trace` (Figure 1) |
| `baselines/` | in-place MSD (`msd`), CUB-Merge (`bmerge`), CUB-Host (`evac`), CUB with a host buffer (`base hostalt`), Koopman partition sort (`kpart`, `kpart64`), bitonic (`bitonic`, `cubitb`), private pools (`pool`, `pool2`, `pool3`) |
| `apps/` | group-by (`groupby`, `gbpart`), join (`join`), hash alternatives (`hash`), edge list to CSR (`csr`), Friendster parser (`parse`) |
| `model/` | explicit-state model checkers: `mc`, `mc2` (one pass), `plan_mc.py`, `plan_mc2.py` (planned placement); `mc2_sum.py` sums `mc2` output |
| `tools/remap.cpp` | cost of remapping pages with `cuMemMap` instead of copying |
| `extra/` | additional experiments: `vmm` (mapping the room of Refill-P), `twogpu` (two-GPU split sort) |
| `scripts/` | `fetch_deps.sh`, `build.sh`, `run_4090.sh`, `run_h100.sh` |

Every program has a usage line at the top of its source file.

## Build variants

| Flag | Effect |
|---|---|
| `-DNO_FENCE` | no fences (unsafe, for the ablation) |
| `-DONEFENCE` | one fence fewer in the plain kernels (the proof of Theorem 4.3 needs only the fence before the counter update) |
| `-DREL_POS=2` | chunks released right after the loads, the "fence right after loading" row of Table 4 (ablation) |
| `-DWDFLAG` | report-only watchdog: after 2^24 spins a wait raises a flag the host can poll, and keeps waiting |
| `-DFENCE_AR` | `fence.acq_rel.gpu` instead of `__threadfence` (`fence.sc.gpu`), for a timing comparison |
| `-DPROFILE` | time each part of a pass (`ablate`, `ablate_kv`) |
| `-DIPT4`, `-DIPTP`, `-DIPT8` | keys per thread for 32-bit keys, 32/32 pairs and 64-bit keys (4090 defaults 44, 40, 22) |

`build.sh` builds the variants the scripts use, for example `test_nofence`, `test_onefence`, `test_watchdog`, `test_acqrel`, `ablate_prof`, `slack_scat` and `slack_onefence`.

## Reproducing the paper

```bash
scripts/run_4090.sh              # all RTX 4090 experiments, several hours
scripts/run_4090.sh sort types   # only some sections
scripts/run_h100.sh              # H100 experiments; builds its own tuned programs
G=5090 scripts/run_4090.sh sort  # the same runs on another 24-32 GB card, results in results/5090/
DRY=1 scripts/run_4090.sh        # only print the commands
```

Each run appends its command line and output to `results/<gpu>/<section>.txt`.
A script can be started again after a stop: finished runs are skipped (runs that failed or timed out are repeated).
Start on an idle GPU; after each run the scripts record how many other processes were on the GPUs.
`TMO` sets the time limit of one run in seconds (default 1800); `B` the directory of the programs (default `build`).
Programs read a few environment variables: `SPARE` (spare slices per block for `pool2`, `pool3`), `RAW` (chunks for release after the write in `ablate`), `FRIENDSTER` (edge file for `ptest` dist 11 and 13).

| Paper | Script section |
|---|---|
| Figure 1 | `run_4090.sh trace` |
| Figure 4, Section 5.2 | `run_4090.sh pareto pool planned` (Refill-P's line is `planned`) |
| Figure 5, Section 5.3 (including cubit's 1666 ms) | `run_4090.sh sort throughput dists planned` |
| Section 5.3, results on the H100 | `run_h100.sh sort dists types ablation planned apps slack pool` |
| Table 3 | `run_4090.sh types` |
| Table 4, Section 5.4 | `run_4090.sh ablation` |
| Figure 6, Section 5.5 | `run_4090.sh slack` |
| Sections 4.1 and 5.1 (200 random sorts, 140 of them on the H100; 1680 stress sorts on the H100; 840 stress sorts with one fence fewer, 420 on each GPU) | `run_4090.sh slack`, `run_h100.sh slack` |
| Figure 7, Section 5.6 | `run_4090.sh apps` |
| Section 3.5 (remapping) | `run_4090.sh remap` |
| Section 4.5 (model checking) | `run_4090.sh checker` (CPU only) |
| Additional experiments (watchdog, VMM, two GPUs) | `run_h100.sh extra` (the two-GPU sort needs two GPUs) |
| Additional experiment (`fence.acq_rel` against `fence.sc` on the H100) | `run_h100.sh ablation` |

The PTX check of Section 4.1 is done by hand: `nvcc -ptx -arch=sm_89 -std=c++17 --extended-lambda -I include/refill tests/test.cu -o test.ptx` (plus the `third_party/cccl` include paths) writes the PTX, in which each kernel's fences appear as `membar.gl` and its synchronizing words as `ld.relaxed.gpu` and `st.relaxed.gpu`.

Input sizes in `run_4090.sh` assume 25.3 GB of usable memory; there CUB fits 3.0e9 32-bit keys (12 GB) but not 3.1e9.
On a smaller card, the largest sizes report that they do not fit.

### Friendster graph

The CSR experiment and the Friendster inputs of `ptest` need the SNAP Friendster graph:

```bash
mkdir -p data
curl -L https://snap.stanford.edu/data/bigdata/communities/com-friendster.ungraph.txt.gz | zcat | build/parse data/friendster.bin
FRIENDSTER=data/friendster.bin scripts/run_4090.sh apps
```

The resulting file has 1,806,067,135 edges (14,448,537,080 bytes); its SHA-256 is
`bdb7ad4c72a31fd6af863d5a8bb1195846ba45e4e652f75d2d7557e1233352bb`.

All other inputs are generated by the programs themselves from a 64-bit mixer with fixed seeds, so no other data files are needed:
- uniform keys, AND of two and of four random words, sorted, reversed, constant, ten values, Pareto keys and keys with four equal random bytes (`dist` 0 to 8);
- the inputs of the spare-chunk tests and the worst case of Proposition 4.9 (`tests/slack.cu`);
- every input of the model checkers, which they enumerate.

## Third-party code

`scripts/fetch_deps.sh` downloads the following into `third_party/`. None of it is part of this repository.

| Code | Version | License |
|---|---|---|
| NVIDIA CCCL | v3.5.0 (CUB 3.5.0) | Apache-2.0 with LLVM exception |
| "Artifact of the paper: Partitioning In-Place on Massively Parallel Systems" by Koopman, Scholz and van Gastel (Euro-Par 2025), https://doi.org/10.5281/zenodo.15576891 | headers unchanged | CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/ |
| cubit, in-place bitonic sort by Ingo Wald, https://github.com/ingowald/cudaBitonic | commit 2e94b1d | Apache-2.0 |

We wrote the sort around the Koopman partition kernel and all the other baselines ourselves.

## Citation

```bibtex
@inproceedings{refill,
  title     = {Refill: Stable {GPU} Radix Sort without a Second Buffer},
  author    = {Guo-Wei Huang},
  booktitle = {NTU Parallel Programming MiniConf (NTU-PP-MiniConf '26)},
  year      = {2026}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
