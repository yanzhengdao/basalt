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
