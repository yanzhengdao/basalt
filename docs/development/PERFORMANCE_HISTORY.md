# Local Basalt development: performance history

Target: Windows 11, Intel Core Ultra 9 285HX, RTX PRO 3000 12 GiB (sm_120), 64 GiB RAM. Real coding-agent tasks,
long contexts, and VM resource contention matter more than peak tokens/s. This is a local fork's record, not upstream benchmark data.

## Baselines and experiments

| Date (Sydney) | Revision | Change / flags | Observations | Status |
|---|---|---|---|---|
| 2026-11-27 | `9b76276db930685cdbb71bd4e4ad60385bd5594f` | Unmodified fork baseline, Basalt 0.5.7 | User reports good speed; no controlled numerical baseline supplied | Reference; retain |
| 2026-11-27 | `d0dd368116d20c6c29b2d8e1458cd040f8bf5066` | Solo decode window telemetry, `decode_window_tokens=256`; later `decode-timing` and sampling settings | User reports slightly lower speed and reduced fluctuations, then some recovery but not as fast as original; settings and system state not controlled | Qualitative only; not a verified regression or gain |
| 2026-11-27 | `490d965f861cde05c679533a386dc2429413d164` | `cpu_stage_timing=1`, per-thread native task timing; no intentional scheduling changes | Pending Windows build, parity tests and real coding logs | Diagnostic, off by default |
| 2026-11-27 | Upstream merge (this change), upstream `d0f35a8fe93cdb03b06fa1c14885037577fe37ba` | 21 official commits since original baseline: reply continuation / thinking budget reuse, NVFP4 AVX-VNNI, MXFP4 and L3 warming, changed down prefetch, batch FP16 KV, ERNIE model | Pending Windows build and real workload tests; no measured speed claim | New upstream baseline; preserve `490d965f861cde05c679533a386dc2429413d164` for comparisons |

The official main branch is a pure upstream mirror. The merge preserves the official grouped pool and new prefetch path; our stage timing deliberately excludes grouped pools (Windows group pinning is unsupported upstream). No new PCIe experiment in this merge.

Best known **measured** performance revision: not established. No performance milestone tag yet.

## Reproduction record

For a run worth retaining, record full commit SHA and dirty state, compiler / CUDA / CMake versions and flags,
binary and server versions, exact model pack filename and hash (if available), sanitized full JSON settings,
seed / temperature, expert profile and actual starting placement, GPU power limit, VM count and workload,
RAM / VRAM pressure, boot/session state, context/prompt and output token counts, fixture or task identity,
prefill and decode speed, window acceptance, expert lookups, elapsed task time, and original logs.
Never include API keys, proprietary source, or private prompts in repository logs.

Compare builds within the same system session, alternating ABBA when practical. Match starting placement,
sampling and model, keep VM load consistent, and disable diagnostics for final timing. Record repeat counts
and spread rather than only a peak. If a faster revision is reproducible, preserve its exact commit, sanitized
config and full compatible binary/server/profile bundle locally, then create a milestone tag with approval.
Record failed experiments as well. Avoid attributing changes in token stream or machine state to code.

## Adaptive traffic experiment

The existing QFN fast adaptive path may select four times the configured swap count when saturated. The local
`adapt_no_boost=1` experiment limits this to the configured count in single-GPU non-batched sessions; it leaves
publication at fixed windows. This is not a direct port of PolyStrata's upload-ahead queue guard (5d25761), since
QFN has a different staged transfer and landed-word protocol. The independent `adapt_stage_timing=1` diagnostic
reports host work and exposed join time without new CUDA synchronization. Default behaviour is retained. Source
inspection and compile-time cap checks only so far; Windows build, greedy comparison and ABBA benchmarks pending.

A/B real coding logs supplied on 2026-11-27: the no-boost arm eliminated reported RAM-place deferrals and
reduced swaps substantially; the longest comparable-context request ran at 59.7 vs 51.1 tok/s. Different prompts,
profile history and RAM budgets (25.70 vs 24.64 GiB) prevent a causal speed claim. Add selectable saturation
multiplier (default 4, experiment 1-3), effective startup cap and submitted payload byte counters. No kernel
port in this commit: the existing shared IQ path already dispatches AVX-VNNI and hybrid gather selection;
inspect those paths separately before changing them. Target-machine build and controlled benchmarks pending.

## Shared native pool experiments

The flat native pool is used by QFN and Inkling 2 (among other callers). Add independently gated AVX2 task
count, worker park timeout and down-weight speculative warming cap. The combined candidate uses 6 tasks per
thread (baseline 8), 2 ms park timeout (baseline 20 ms), and 16 KiB warming cap per waiting down task
(baseline unlimited). Lower task count can reduce claims but increase tail latency; earlier sleep can increase
wake latency; less warming can increase down misses. Existing serial parity suite gets a tuned CTest arm.
No arithmetic/kernel changes. This is an architecture-adapted experiment, not a validated PolyStrata port.
Source review only; compile, parity and real workload timing pending. Keep adaptive boost fixed when testing.

## Independent flat AVX2 row caps

The combined 6-task/2-ms/16-KiB experiment with boost 2 did not improve the supplied QFN coding run.
The long-request gate/up cost and host-tail fraction rose relative to the boost-1 run; different prompts,
context, profile and memory conditions prevent attribution to any one gate. Keep the earlier experiments
opt-in and add independent gate/up and down row caps (candidate 16/32), preserving the dynamic partition,
quarter-size tails and 16-bit queue bound. No change to default behavior or kernel arithmetic.
Test with boost 1 and original pool settings. Source review and compile-time partition checks only;
target build, parity and performance validation pending.
