# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/basalt` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `basalt-bench`.

## One-shot generation

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0; the same seed gives the same text on every model, and `--temperature 0` stays greedy. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens. |
| `--gpu-plan` | engine | | Print the `--gpu`, `--gpu-mode` and `--gpu-share` choice as JSON and exit. |

## Timing and profiles

| Flag | Binary | What it does |
|---|---|---|
| `--stats` | CLI | Per-token wall time, host phases and the pool's breakdown. |
| `--no-pool` | CLI | Skip the CPU expert pool: the GPU-only floor. |
| `--no-capture` | CLI | Run layers directly, not as graphs. Needs `--no-pool`. |
| `--stage-timing` | CLI | Per-stage shares by kernel count. Needs `--no-capture`. |
| `--graph-only` | CLI | Time the per-layer `pre` graphs only. |
| `--gpu-only-full` | CLI | Replay every graph and the head, no pool: the per-token GPU floor. Not with `gpu-mode split`. |
| `--gpu-stages` | CLI | Time each layer's three graphs, print, exit. Not with `gpu-mode split`. |
| `--profile` | serve | GPU stage times per request. Not for A/B timing. |
| `--wait-stats` | serve | Host wait times in the decode loop. |
| `--decode-timing` | serve | One line per request on where decode time went. |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time). |

## Dumps and speculation tests

| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed`, `--dump-final-r` | CLI | Write residual or head inputs as f32, for bisecting. |
| `--dump-routing` | CLI | Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Replace every Nth draft with a wrong token, to test rejection. |
| `--diag-batch-check` | CLI | With `--batch N` (2 or more) and a prompt: every session's windows alone against the same windows batched, bitwise ([batched decoding](../architecture/batching.md)). |
| `--diag-gpu-check` | CLI | With `--tokens-file`, `--max-new N` and two or more cards: the prompt and N greedy steps, each step's logits recorded (`--diag-gpu-trace FILE`) or compared with a reference run's (`--diag-gpu-ref FILE`, which feeds the reference's picks so every step sees the same context): bitwise steps, greedy identity, KLD (mean and worst step), top-1 ([several GPUs](../architecture/multi-gpu.md)). |
| `--diag-gpu-cut L` | CLI, serve | With `gpu-mode split`: the first layer of the second card, in place of the cut the shares make. One flag for every model. |
| `--diag-gpu-same` | serve | Flash-Next with `gpu-mode split` and `--diag-gpu-cut L`: both stages of the split on GPU 0, the split's reference. |
| `--diag-main-card-bits` | CLI, serve | Flash-Next: the other cards' stages run the main card's cuBLAS algorithms and plan by its SM count, so a peer's prompt stages and a split are bitwise against the main card (and `--diag-gpu-same`). A normal run lets each card use its own, which costs nothing and keeps the BF16 KLD level; the flag costs a little prefill speed. |
| `--diag-fixed-experts` | CLI, serve | Flash-Next: a prompt's experts all run on the GPU and a window's verifiers see none in VRAM, so the CPU pool computes every window row; two placements of the same experts (a split and its `--diag-gpu-same` reference) then compute the same rows. |
| `--diag-teacher` | CLI | DeepSeek with `--spec-oracle`: teacher-forces the file's tokens and counts differing picks. |
| `--diag-tier-frozen` | CLI, serve | DeepSeek: fixed placement (no copies or promotion). |
| `--diag-drafter-gpu DEV` | CLI, serve | DeepSeek: the card the drafter runs on. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

## Experts and n-gram table

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-io direct`, `ram` | engine | `direct` | Read the n-gram table unbuffered (`direct`) or lock it in RAM (`ram`). |
| `--ple-row-cache`, `--ple-inflight`, `--ple-delay-us` | engine | 1048576 rows, 256, 0 | Row cache size, outstanding reads, and injected read delay for tests. |

## Quality suite, KLD gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality FILE` | bench | | Run the quality suite against a stored BF16 `.safetensors` reference. [quality suite](../precision/quality-suite.md) |
| `--smoke` | bench | | Quality suite: deterministic smoke slice (every 20th conversation shorter than 5,000 tokens). |
| `--quality-top K` | bench | 256 | Quality suite: top-K ids written per row (`score_top=K`, 1..256). |
| `--quality-role R` | bench | `assistant` | Quality suite: rows to score (`assistant`, `other`, or `all`). |
| `--quality-max-context N` | bench | 5120 | Quality suite: `--max-context N` for the engine (unless overridden after `--`) and skip longer conversations. |
| `--quality-boot B` | bench | 2000 | Quality suite: conversation-level bootstrap resamples (fixed seed 0). |
| `--kld [N]` | bench | 20 chunks | Run the wikitext PPL/KLD/top-1 gate through decode. [wikitext KLD](../precision/quality.md#wikitext-kld) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base for `--kld`. |
| `--kld-t N` | bench | 3 | Tokens per verify window in `--kld`. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests (wikitext KLD), and where `ppl=` and `score=` requests write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Wikitext KLD gate: score chunk K; window width T. |
| `score=N`, `score_top=K` | request keys | | Teacher-force the request's own ids and write the rows from position N to `--ppl-out` with their K likeliest ids (0: the whole row). [quality suite](../precision/quality-suite.md) |

| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose` | | Decode fixtures, run in that order. |
| `-p DEPTHS` | `-p 16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed every decode request. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | `basalt` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--community-dir DIR` | bench | | The community preset and its row, which names the model ([community runs](../community.md)). |

`basalt-device` (in the build folder): `--list-devices`, `--link-rates`, `--selftest`.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches. They carry no stability promise and go away with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.
- `decode_window_tokens=256`: local development diagnostic, off by default. At each completed solo decode window,
  print an interval once at least N generated tokens have accumulated (1..65536; 0 disables it), and any nonempty
  remainder at normal loop exit. Use `--exp decode_window_tokens=256` or `"exp": "decode_window_tokens=256"`
  in the engine config. Use `parallel: 1`; batch-slot runs and PPL scoring are excluded.
  `basalt decode window:` lines are stderr diagnostics, not protocol lines. Token ranges are zero-based, end exclusive,
  relative to this engine run (not the full HTTP conversation). `context` is the end of the last committed window.
  `tg` uses steady-clock wall time; Unix millisecond timestamps let the lines be aligned with external hardware logs.
  The interval includes host work and may include folded prompt rows in its first window; `folded` identifies them.
  `rows` and `kept` count verifier rows, not output tokens. Draft counts use the same acceptance semantics as DONE
  (accepted/offered, which can include accepted drafts beyond the output limit). `suffix_drafts` are lookup drafts;
  `other_drafts` are the remaining drafts (MTP for Flash-Next). Expert hits/lookups/offloaded/files are deltas of the
  model's existing counters, including speculative work, not per-token hit rates. The experiment adds no CUDA events,
  synchronization or routing changes; logging overhead means it should be disabled for final A/B measurements.
  Intervals on failed requests may be incomplete; this is not a GPU execution-time profiler.

- `cpu_stage_timing=1`: opt-in native CPU expert task timing. Combine experiment keys in one string, e.g.
  `"exp": "decode_window_tokens=256,cpu_stage_timing=1"`. The pool allocates cache-line-aligned per-thread counters
  at construction only when enabled. The Flash-Next solo request reports `basalt cpu stages:` at completion, using
  differences of snapshots taken after prefill and after decode. Batch admissions and PPL are excluded from reports.
  The timed path measures elapsed wall time inside each task (including OS descheduling), summed across the host
  and workers; `gu_thread_ms` includes SwiGLU, `quant_thread_ms` intermediate quantization, `down_thread_ms` the
  down projection, and `ready_thread_ms` the down task's prefetch and wait for quantization. These overlap across
  threads and must not be added as request wall time. `batch_wall_ms` sums existing native batch elapsed times,
  including async overlap; `host_tail_ms` measures wait_done after the host's own drain. Neither is GPU idle time.
  Row counts are multiplied by each expert's token count; `quant_tasks` counts expert intermediates, not tokens.
  Worker min/max counts cover all allocated workers, including inactive ones, and exclude host and quant sub-tasks.
  This does not measure time parked, input activation quantization, other CPU kernels, or hardware utilization.
  The diagnostic reports only the flat native pool (grouped L3 execution is not instrumented). A grouped pool
  returns no stage snapshot; it retains its upstream scheduling and counters.
  Clock reads can perturb small tasks; disable for throughput A/B comparisons. No kernel, routing or task sizing changes.

- `adapt_stage_timing=1`: local Flash-Next solo-decode diagnostic, off by default. At request completion, the
  `basalt adapt stages:` line reports host-observed elapsed milliseconds and call counts (ms/count) for early
  ranking, adaptive work (including internal waits and non-early ranking), external presync, application of pending
  moves, and RAM exchanges. Join times measure the caller's wait for background jobs; these, main_apply and ram_commit
  occur on the request thread. Other timings can overlap verification/drafting and must not be added to join times.
  The counters do not measure GPU DMA duration, bytes, or waits inside GPU landed-word kernels. Swap/deferred counts
  refer to the decode interval before the final tier drain. No additional CUDA events or synchronization.
- `adapt_no_boost=1`: local opt-in Flash-Next single-GPU, non-batched experiment. Disable the saturated-round
  multiplier (normally 4x `adapt-swaps`) while retaining ranking, cadence, decay, and fixed window publication.
  This caps the round's selected swaps, not all PCIe traffic. Defaults remain unchanged. The smaller rounds can
  reduce bus/CPU memory contention, but can also reduce GPU hit rate and change tier placement and rounding.
  Compare 0 and 1 with the same initial profile/placement, prompt, seed, and system session; check greedy outputs,
  throughput, acceptance and stage timings. Disable diagnostics for final speed comparisons.

- `ram_file_probe=1`: local Flash-Next single-GPU solo decode shadow planner. Counts successful host `blob()` lookups by expert and tier from decode start through final adaptive drain; excludes prefill, batch, paired windows, peer GPUs and PPL. These are logical requests (including adaptive copies), not physical SSD reads or CPU-only routes. At the drained request boundary, compare file-resident experts with RAM-resident victims of identical blob size, excluding GPU residents; rank by the historical difference between incoming file lookups and victim host lookups, up to 64 pairs. `candidate_mib` is payload size, not additional allocated memory. No bytes or placements are changed (`applied=0`); historical counts are not a future hit-rate or throughput forecast. The next observed request also reports `replay_eligible` (previous pairs still eligible at its end), `replay_improved`, and their observed `replay_incoming` / `replay_victim` lookup counts; this is an out-of-sample demand check, not an exact counterfactual trace replay. Counters add a branch and atomic increments when enabled; disable for final throughput measurements.
