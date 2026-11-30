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

## Round 3: isolated, pinned P/E comparison

Round 2 passed all mode parity checks but nearly all measurements were on P-cores.
IQ3_S old half timings also regressed substantially versus round 1; the large
relative gain over that slowed path cannot be credited as a real improvement.

Restore the production IQ include and public header exactly from af4f6d2495cb0948397ba890d71cd87844e5648e.
Compile VNNI candidates only into iq_avx2_test, using a separate translation unit
with private snapshot symbols and the same ISA flags. base0/base1 and vnni0/vnni1
call the restored actual library; trial0/trial1 call the unchanged algorithms in
the candidate TU as code-generation controls. trial2..6 are the prior candidates.
No experimental kernel is selected or linked by the engine. The copied helper
logic is temporary test-only code; remove it when a winner is integrated.

--qfn-compare now automatically tests one pinned P and one pinned E logical
processor, detected through topology enumeration and verified CPUID. The Windows
serving affinity stub stays unchanged; the new explicit current-thread pin
function is used only by the short-lived benchmark thread. Failure to obtain a
core is logged; hybrid comparisons lacking either class are incomplete.
Compare against vnni1 on P and vnni0 on E; also compare base0/1 and trial0/1 to
distinguish compiler effects. All variants must match the isolated baseline
bitwise before timing. 264 timing rows if both core classes are available.
This remains single-thread synthetic performance, not a pool or end-to-end
benchmark. No new kernels or tuning options beyond the existing candidates.

## Round 4: opt-in integration of E-core winners

V3 pinned results (285HX): 264 rows, six parity groups passed. E-core
streaming nt=1/2: IQ2_S 57.534/63.293 -> 43.508/52.416 us; IQ3_XXS
49.488/59.077 -> 44.940/53.858; IQ3_S 73.523/77.685 -> 54.568/63.707.
P-core keeps grouped gather. These are measured single-core candidate
results, not production or end-to-end numbers.

Move only the three winning paired algorithms into an independent
iq_ecore_avx2_vnni.cpp. Reuse Fmt32 with BMI2=0 (same scalar index arithmetic
as trial5; IQ3_XXS never used PDEP), VNNI integer accumulation and original
floating reduction. The shared include's helpers-only guard avoids compiling
duplicate baseline exports. Remove the other temporary comparison kernels.
Because the TU and decoder spelling differ from V3, production performance
must be verified again rather than assumed.

Opt-in via --exp qfn_iq_ecore=1, default off. Gate in native_gu_rows on tested
2560x640 geometry, uniform plain SwiGLU, no tail and supported x86 VNNI path.
The existing Intel hybrid gather/core cache selects E cores for nt 1/2
and types 18/21/22; all other cases keep baseline. Geometry is a guard,
not a model identity: another model with identical geometry could use
this path if the experiment is explicitly enabled. No pool tuning or
weight/cache/quantization changes. Core cache can lag OS migration by up
to 63 calls, like existing dispatch; results are bitwise intended.

Ordinary iq_avx2_test adds forced pair parity against the already tested
baseline. --qfn-compare now uses the actual linked candidate and native
dispatch, validates the E-core selection with pinned cores, and benchmarks
base0/base1/vnni0/vnni1/paired/dispatch (144 rows if P and E available).
After passing, compare the same engine/config with qfn_iq_ecore=0 and 1,
fixed expert placement for greedy identity and matched real-task A/B.
Do not change MTP, KV, profile, pool or context concurrently. Not compiled
or validated on the target at commit time. Merge only after measured gain.
