# QFN core experiment

Base: af4f6d2495cb0948397ba890d71cd87844e5648e. Target: GSQ-RCO IQ3_S-Q8PLE, single Blackwell GPU, AVX2/VNNI hybrid CPU.

First candidate: test-only Gate/Up paired dot for IQ2_S, IQ3_XXS, IQ3_S, nt=1/2.
Uses the existing scalar/BMI2 Fmt32 decoders and the same accumulation/FMA order,
shares the activation load. No persistent expanded weights. Mode 2 is **not**
selected by inference, and nt>2 falls back to mode 0. Existing automatic
P/E-core gather dispatch, default kernel paths and frozen hashes are untouched.

Build Release with BUILD_TESTING=ON. Run:
```
ctest --test-dir build -R "^iq_avx2_test$" --output-on-failure
build/iq_avx2_test --qfn-compare
```
On Windows use the .exe suffix. Comparison checks random and extreme weight codes,
offset ranges, two distinct activations, then reports median and range of four
interleaved calls in hot and >96 MiB streaming cases, modes 0/1 versus 2.
It is single-threaded, may migrate between P/E cores; no claim of full pool
or target performance. Repeat separately on each core type using the host's
process affinity controls if useful; do not change serving affinity.

Gate: require bitwise parity and reproducible improvement over the existing
automatic path, then check pool parity, pinned-tier greedy identity, and
full engine decode before enabling the candidate. Record no measured gains
until target tests run. Cost-aware MTP remains an independent follow-up.

## Round 2: isolate lookup and fusion

First comparison on Ultra 9 285HX (user log): all 24 original-half comparisons
favoured the paired candidate, all 24 grouped-gather comparisons favoured the
existing kernel. VNNI+BMI2 scalar was unexpectedly slower than AVX2 scalar in
several cases. These are unpinned single-thread results, not full model gains.

Modes (test-only): 0 original half; 1 original grouped gather; 2 paired original
half; 3 paired half gather; 4 separate scalar non-PDEP; 5 paired scalar non-PDEP;
6 separate half gather (control for mode 3). Compare 4 vs 0 within VNNI for
PDEP, 4 across base/VNNI for instruction build, 3 vs 6 for fusion, 6 vs 1
for half/grouped lookup. 3 vs 1 is the net practical comparison. IQ3_XXS
does not use PDEP: 4 and 0, 5 and 2 should be equivalent arithmetic there.

The benchmark now checks all modes with two distinct activations, random/extreme
codes, saturating activations, offset rows and token-position invariance against
single-token mode 0. Then it measures all modes in rotated/reversed order across
four samples for each cache regime and nt. Reports CPUID core-type snapshots at
start/end of each timed pass (P=0x40, E=0x20); not proof of thread pinning.
Run the same --qfn-compare command; no model or configuration changes. If all
samples are P, E-core conclusions remain untested. No candidate selected by
serving; no measured improvement asserted until the new log is available.
