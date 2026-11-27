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

## PolyStrata data-path ports

Restore the tested boost-1 tree before porting; no CPU pool experiments. Adapt upstream 5d25761's
upload backpressure to QFN optional prefill guesses: skip if the shared copy stream has outstanding
work, invalidate old parity maps, retain ordinary staging and all existing ordering. This is prefill,
not PolyStrata's decode path; the source benchmark does not predict a Basalt gain. Adapt upstream
034399e's metadata copy-engine avoidance to Inkling prompt-loan address publication: after its existing
payload completion barrier, batch distinct table writes in compute kernels with by-value arguments,
64 entries per launch; remove the pinned address staging array. Keep fixed publication boundary.
Basalt already has mapped grouping tables, fused Inkling projections, decode split scratch and shared
merge, and prompt arena lending. Peer-only work excluded for a single card; PolyStrata FDEC is a different
attention implementation. No claim of end-to-end improvement until target compilation, parity and tests.

## Primary-card decode metadata publication

The first port c6d6bbc was retained as a separate observed-performance baseline (one coding task, not a controlled A/B). Extend the existing peer sparse-table publication technique and PolyStrata 034399e's copy-engine avoidance to QFN's primary-card device-planned decode. For up to 128 changed slots, publish residency and pointer entries together in one compute-stream kernel; no contiguous span uploads for sparse changes. First load, dense changes, and peer configurations retain the old path. Preload the kernel during initialization. Fixed adaptive publication and landed-word ordering remain unchanged. Added synthetic exact table comparison covering sparse insertions, removals, untouched entries and repeated updates. No CPU changes, no config experiments. Target build and benchmark pending. QSA and Inkling attention already use distinct split/merge mechanisms; no unverified FDEC kernel transplant.
