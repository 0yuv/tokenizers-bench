// Batch-encoding benchmark for the Hugging Face tokenizers crate.
//
// Measures throughput and per-call latency across a grid of batch sizes and
// sequence lengths. The point is a fair, repeatable comparison: identical
// bytes, warm-up excluded, medians reported, and the same harness used before
// and after any optimization.
//
// Run:  cargo bench
// A BERT WordPiece and a byte-level BPE tokenizer are both exercised because
// they stress different code paths (normalization vs byte handling).

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use tokenizers::tokenizer::{Tokenizer, TruncationParams};

fn corpus_words(n: usize) -> Vec<String> {
    // Deterministic pseudo-corpus drawn from a small vocabulary so the token
    // counts are stable across runs and machines.
    let vocab = [
        "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as",
        "was", "with", "be", "by", "on", "not", "he", "i", "this", "are",
        "or", "his", "from", "at", "which", "but", "have", "an", "they",
        "model", "data", "train", "token", "input", "vector", "function",
        "matrix", "gradient", "network", "layer", "batch", "sequence", "loss",
    ];
    (0..n).map(|i| vocab[(i * 7 + 3) % vocab.len()].to_string()).collect()
}

fn build_bpe() -> Tokenizer {
    // A byte-level BPE with a minimal, deterministic vocabulary. It is built in
    // code so the benchmark needs no model download and stays reproducible.
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    let mut vocab: std::collections::HashMap<String, u32> =
        std::collections::HashMap::new();
    // 256 byte symbols plus a few whole words that act as merges.
    for b in 0u32..256 {
        let ch = char::from_u32(b as u32).unwrap_or('\u{FFFD}');
        vocab.insert(ch.to_string(), b);
    }
    let mut id = 256u32;
    for w in ["the", "of", "and", "token", "model", "data", "train", "vector"] {
        vocab.insert(w.to_string(), id);
        id += 1;
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, Vec::<(String, String)>::new())
        .build()
        .unwrap();

    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::default()));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.with_truncation(Some(TruncationParams { max_length: 512, ..Default::default() }))
        .unwrap();
    tok
}

fn build_wordpiece() -> Tokenizer {
    use tokenizers::models::wordpiece::WordPiece;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::processors::bert::BertProcessing;

    let mut vocab: std::collections::HashMap<String, u32> =
        std::collections::HashMap::new();
    vocab.insert("[PAD]".to_string(), 0);
    vocab.insert("[UNK]".to_string(), 1);
    vocab.insert("[CLS]".to_string(), 2);
    vocab.insert("[SEP]".to_string(), 3);
    let words = ["the", "of", "and", "to", "in", "a", "is", "that", "for"];
    for (i, w) in words.iter().enumerate() {
        vocab.insert(w.to_string(), (i as u32) + 100);
    }
    let wp = WordPiece::builder()
        .vocab(vocab)
        .unk_token("[UNK]".to_string())
        .build()
        .unwrap();

    let mut tok = Tokenizer::new(wp);
    tok.with_pre_tokenizer(Some(Whitespace::default()));
    tok.with_post_processor(Some(BertProcessing::new(
        ("[SEP]".to_string(), 3),
        ("[CLS]".to_string(), 2),
    )));
    tok
}

fn bench_batch(c: &mut Criterion, name: &str, tok: Tokenizer) {
    let mut group = c.benchmark_group(name);

    for &(batch, seq) in &[
        (1usize, 128usize), (8, 128), (64, 128),
        (1, 512), (8, 512), (64, 512),
        (1, 2048), (8, 2048), (64, 2048),
    ] {
        let words = corpus_words(seq);
        let text = words.join(" ");
        let batch_vec: Vec<String> = (0..batch)
            .map(|j| format!("{text} {j}"))
            .collect();
        // Rough token budget so criterion reports tokens/second.
        let est_tokens = (batch * seq) as u64;

        group.throughput(Throughput::Elements(est_tokens));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("b{batch}_s{seq}")),
            &batch_vec,
            |bencher, batch_vec| {
                bencher.iter(|| {
                    let enc = tok.encode_batch(black_box(batch_vec.clone()), true);
                    black_box(enc)
                });
            },
        );
    }
    group.finish();
}

fn benches(c: &mut Criterion) {
    let bpe = build_bpe();
    bench_batch(c, "bytelevel_bpe", bpe);

    let wp = build_wordpiece();
    bench_batch(c, "wordpiece", wp);
}

criterion_group!(benches_group, benches);
criterion_main!(benches_group);
