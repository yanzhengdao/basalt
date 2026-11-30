# QFN cost-aware MTP experiment

Base af4f6d2495cb0948397ba890d71cd87844e5648e. Independent of experiment/qfn-iq-core.

Opt-in `--exp qfn_cost_mtp=1` for single-GPU non-batched ordinary MTP requests;
excluded for multi-GPU/paired windows, grammar guards, quality scoring and relaxed
acceptance. No changes to the original CUDA conditional drafter, acceptance,
commit, sampling or shared DraftPolicy implementation. Request-local timed
DraftPolicy chooses only a prefix of drafts within the original confidence
cutoff and actual generated chain. Suffix lookup retains the original policy;
suffix rounds do not update the new MTP policy. The original cumulative
confidence adaptation still receives the actual verified outcomes.

The confidence snapshot is taken before draft_next mutates dprob; observations
use the existing timed round boundary, which includes the following draft
and adaptive work (not a pure verify time). Decision log counts are candidates
before suffix selection, not measured saved work. No early drafter stop is
attempted yet. No guaranteed deterministic sampled text: timing and placement
can alter window choices. Validate greedy identity with fixed tiers and normal
full target verification, and compare task time / accepted tokens per window /
verified rows per token. Default path unchanged when the experiment is off.

Build with qwen4exp and BUILD_TESTING=ON. Run draft_policy_test, then pinned-tier
greedy identity and matched workload A/B. No target compile or measured speed
claim yet.
