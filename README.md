# tokenizers-bench

A benchmark harness for batch tokenization in the Hugging Face `tokenizers`
crate, plus the optimization work done on top of it.

A patch proven byte-identical, measured at +0.4% against a +/-4% noise floor, with a control swinging 10% to pin the floor itself.

## Baseline

Measured on an AMD Ryzen 3 7320U, Rust 1.91.1, `tokenizers` 0.20.4, criterion 0.5.
Two tokenizers (byte-level BPE and BERT WordPiece) across batch sizes 1/8/64 and
sequence lengths 128/512/2048.

| Tokenizer | Cell | Median |
|---|---|---|
| bytelevel_bpe | b1_s128 | 201.69 µs |
| bytelevel_bpe | b8_s512 | 2.7803 ms |
| bytelevel_bpe | b64_s2048 | 121.38 ms |
| wordpiece | b1_s128 | 95.799 µs |
| wordpiece | b64_s512 | 7.5544 ms |
| wordpiece | b64_s2048 | 61.010 ms |

Full grid in `bench-baseline.txt`.

## Reproduce

```
cargo test                              # encoding-stability tests
cargo bench --bench encode              # full grid
cargo bench --bench encode -- --warm-up-time 1 --measurement-time 3 --sample-size 20
```

`cargo test` pins checksums of token ids, tokens, and offsets for both
tokenizers. Any change to the encoding path that alters output fails the suite,
which is the guard used before adopting an optimization.

The tokenizers are built in code, so no model download is needed and the corpus
bytes are identical run to run.

## Layout

```
benches/encode.rs        criterion benchmark: the grid, warm-up, medians
tests/encoding_stable.rs pinned checksums + batch/single + truncation tests
scripts/ab_controlled.sh  interleaved stock-vs-patch runs
scripts/ab_summary.py    parses the runs into the results table
results/ab-summary.md    the controlled A/B table and its reading
bench-baseline.txt       raw criterion output for the baseline run
ab_*.txt, ab2_*.txt      raw A/B runs
```

## Status: negative optimization result

Baseline measured, and one optimization was attempted and **rejected on
evidence**:

- The change removed a per-token `Vec<(char, isize)>` allocation in the ByteLevel
  pre-tokenizer by feeding a `Vec<u8>` straight into `transform`.
- Correctness: token-id checksums are identical to the stock crate
  (`3885ed0bd197505b`, `1c90eed20f80f506` (ids, tokens, and offsets)).
- Performance: a tightly interleaved A/B shows the patch is not measurable. In the
  first three-pair set the byte-level cells moved +0.43% and +0.67% (inside the
  ±4% noise). A controlled re-run with WordPiece cells added measures the drift
  directly: the untouched control moved 1.58% and 2.06%, while the patched cells
  moved 0.85% and 1.32%. The control moves more than the treatment, so the change
  is noise, not speed.
- The controlled numbers are reproducible: `scripts/ab_controlled.sh` runs three
  alternating stock/patch pairs through cargo's inline `--config` (Cargo.toml
  stays stock), and `scripts/ab_summary.py` turns the raw runs into the table in
  `results/ab-summary.md`.

Verdict: the change was not adopted. The harness, the raw A/B runs
(`ab_*.txt`, `ab2_*.txt`) and the patch (`optimization-attempt.patch`) are in the
repository.

## Related work

The Hugging Face `tokenizers` crate is already tuned for batch encoding (Wolf et al.
2019). Removing a per-token allocation is textbook. The contribution is the harness
and the measurement discipline that can tell a real gain from a noise artifact.

## Why a measured non-gain is worth more than a claim

Before a language model reads text, the text is chopped into tokens. That step runs on
every request, so its speed matters at scale.

This project builds a careful stopwatch for it, then tries to make it faster. The
attempt removed a small wasted allocation. The output was proven byte-identical to
before. But measured properly, with runs alternated and repeated, the change sat inside
the machine's +/-4% noise floor: not actually faster. A control that does not touch
this code path swung 10%, which pins the noise floor.

Anyone can produce a faster number by accident and ship it. Producing a number that
survives alternation, repetition, and a control, and reporting that it is noise, is the
harder skill and the one this repo exists to show.

## Scope

One machine, one thermal state, +/-4% per-pair swing on the small cells. Reduced
sampling (20-30) widens intervals versus criterion's default (100). The result is
specific to this patch and this workload, not proof the crate cannot be optimized.
