# Local Basalt development: performance history

Target: Windows 11, Intel Core Ultra 9 285HX, RTX PRO 3000 12 GiB (sm_120), 64 GiB RAM. Real coding-agent tasks,
long contexts, and VM resource contention matter more than peak tokens/s. This is a local fork's record, not upstream benchmark data.

## Baselines and experiments

| Date (Sydney) | Revision | Change / flags | Observations | Status |
|---|---|---|---|---|
| 2026-11-27 | `9b76276db930685cdbb71bd4e4ad60385bd5594f` | Unmodified fork baseline, Basalt 0.5.7 | User reports good speed; no controlled numerical baseline supplied | Reference; retain |
| 2026-11-27 | `d0dd368116d20c6c29b2d8e1458cd040f8bf5066` | Solo decode window telemetry, `decode_window_tokens=256`; later `decode-timing` and sampling settings | User reports slightly lower speed and reduced fluctuations, then some recovery but not as fast as original; settings and system state not controlled | Qualitative only; not a verified regression or gain |
| 2026-11-27 | CPU stage timing commit (this change) | `cpu_stage_timing=1`, per-thread native task timing; no intentional scheduling changes | Pending Windows build, parity tests and real coding logs | Diagnostic, off by default |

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
