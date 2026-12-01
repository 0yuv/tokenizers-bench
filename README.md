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

## Status

Baseline measured. The optimization change (T-2) is the next step; until it lands
and the grid is re-run, no improvement figure is claimed. See
