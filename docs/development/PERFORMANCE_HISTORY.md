# Local Basalt development: performance history

Target: Windows 11, Intel Core Ultra 9 285HX, RTX PRO 3000 12 GiB (sm_120), 64 GiB RAM. Real coding-agent tasks,
long contexts, and VM resource contention matter more than peak tokens/s. This is a local fork's record, not upstream benchmark data.

## Baselines and experiments

| Date (Sydney) | Revision | Change / flags | Observations | Status |
|---|---|---|---|---|
| 2026-11-27 | `9b76276db930685cdbb71bd4e4ad60385bd5594f` | Unmodified fork baseline, Basalt 0.5.7 | User reports good speed; no controlled numerical baseline supplied | Reference; retain |
| 2026-11-27 | `d0dd368116d20c6c29b2d8e1458cd040f8bf5066` | Solo decode window telemetry, `decode_window_tokens=256`; later `decode-timing` and sampling settings | User reports slightly lower speed and reduced fluctuations, then some recovery but not as fast as original; settings and system state not controlled | Qualitative only; not a verified regression or gain |
| 2026-11-27 | `490d965f861cde05c679533a386dc2429413d164` | `cpu_stage_timing=1`, per-thread native task timing; no intentional scheduling changes | Pending Windows build, parity tests and real coding logs | Diagnostic, off by default |
| 2026-11-27 | `c2cec6bb4d637094837caaca7cf5bf800c04524c`, upstream `d0f35a8fe93cdb03b06fa1c14885037577fe37ba` | 21 official commits since original baseline: reply continuation / thinking budget reuse, NVFP4 AVX-VNNI, MXFP4 and L3 warming, changed down prefetch, batch FP16 KV, ERNIE model | Pending Windows build and real workload tests; no measured speed claim | New upstream baseline; preserve `490d965f861cde05c679533a386dc2429413d164` for comparisons |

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

## QFN5 restoration and 2026-11-30 upstream integration

| Log | Assumed revision (logs do not contain Git SHA) | Decode tok/s | Prefill tok/s | File reads/token (decode) | GPU hit | Dependency thread ms/token |
|---|---|---:|---:|---:|---:|---:|
| engine_qfn5.log | `c6d6bbc` | 54.65 | 621.54 | 19.55 | 50.16% | 9.06 |
| engine_qfn6.log | `62074db` | 53.28 | 521.60 | 30.48 | 46.93% | 12.71 |

Different coding workloads, starting placement/profile and RAM availability; no controlled attribution. Retain both baseline branches. Revert `62074db` in `056b084` to the exact QFN5 tree, removing sparse primary metadata publication before merging upstream `0d6524cda26429fba9069da4106737a3760facbd`. Keep diagnostics, boost-1 and first data-path port. Retain upstream adaptive lifetime fixes, shared KV pool and NVFP4 KV; do not change the test KV format initially. Windows build, parity and performance validation pending. Future RAM/file residency work starts after this baseline is validated.
