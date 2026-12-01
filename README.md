# tokenizers-bench

A benchmark harness for batch tokenization in the Hugging Face `tokenizers`
crate, plus the optimization work done on top of it.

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
cargo bench --bench encode
# reduced sampling for a quick run:
cargo bench --bench encode -- --warm-up-time 1 --measurement-time 3 --sample-size 20
```

The tokenizers are built in code, so no model download is needed and the corpus
bytes are identical run to run.

## Layout

```
benches/encode.rs   criterion benchmark: the grid, warm-up, medians
bench-baseline.txt  raw criterion output for the baseline run
```

## Status: negative optimization result

Baseline measured, and one optimization was attempted and **rejected on
evidence**:

- The change removed a per-token `Vec<(char, isize)>` allocation in the ByteLevel
  pre-tokenizer by feeding a `Vec<u8>` straight into `transform`.
- Correctness: token-id checksums are identical to the stock crate
  (`3885ed0bd197505b`, `1c90eed20f80f506` (ids, tokens, and offsets)).
- Performance: a tightly interleaved A/B (3 alternating pairs) shows
  **+0.43%** and **+0.67%** on the byte-level cells, i.e. slightly slower and
  inside the machine's ±4% run-to-run noise. A control (WordPiece, which does not
  use this code path) swung up to −10%, confirming the noise floor.

So this crate is a benchmark harness and a documented negative result, not an
optimization with a percentage to claim. Full analysis in
