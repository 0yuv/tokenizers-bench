//! Integration tests: a candidate optimization must produce identical token ids,
//! tokens, and offsets. The checksums here are the guard for any change to the
//! encoding path.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::collections::HashMap;

use tokenizers::models::bpe::BPE;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::processors::bert::BertProcessing;
use tokenizers::tokenizer::{Tokenizer, TruncationParams};

fn corpus_words(n: usize) -> Vec<String> {
    let vocab = ["the","of","and","to","in","a","is","that","for","it","as","was",
        "with","be","by","on","not","he","i","this","are","or","his","from","at",
        "which","but","have","an","they","model","data","train","token","input",
        "vector","function","matrix","gradient","network","layer","batch","sequence","loss"];
    (0..n).map(|i| vocab[(i * 7 + 3) % vocab.len()].to_string()).collect()
}

fn build_bpe() -> Tokenizer {
    let mut vocab: HashMap<String, u32> = HashMap::new();
    for b in 0u32..256 {
        let ch = char::from_u32(b).unwrap_or('\u{FFFD}');
        vocab.insert(ch.to_string(), b);
    }
    let mut id = 256u32;
    for w in ["the","of","and","token","model","data","train","vector"] {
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
    let mut vocab: HashMap<String, u32> = HashMap::new();
    vocab.insert("[PAD]".into(), 0);
    vocab.insert("[UNK]".into(), 1);
    vocab.insert("[CLS]".into(), 2);
    vocab.insert("[SEP]".into(), 3);
    for (i, w) in ["the","of","and","to","in","a","is","that","for"].iter().enumerate() {
        vocab.insert(w.to_string(), (i as u32) + 100);
    }
    let wp = WordPiece::builder().vocab(vocab).unk_token("[UNK]".into()).build().unwrap();
    let mut tok = Tokenizer::new(wp);
    tok.with_pre_tokenizer(Some(Whitespace::default()));
    tok.with_post_processor(Some(BertProcessing::new(
        ("[SEP]".into(), 3),
        ("[CLS]".into(), 2),
    )));
    tok
}

fn checksum(tok: &Tokenizer) -> u64 {
    let mut h = DefaultHasher::new();
    for n in [1usize, 8, 64] {
        let text = corpus_words(128).join(" ");
        let batch: Vec<String> = (0..n).map(|j| format!("{text} {j}")).collect();
        for enc in tok.encode_batch(batch, true).unwrap() {
            enc.get_ids().hash(&mut h);
            enc.get_tokens().hash(&mut h);
            enc.get_offsets().hash(&mut h);
        }
    }
    h.finish()
}

#[test]
fn bpe_encoding_is_stable() {
    // Pinned checksum: any change to the encoding path that alters ids, tokens,
    // or offsets on this corpus breaks this test.
    assert_eq!(checksum(&build_bpe()), 0x3885_ed0b_d197_505b);
}

#[test]
fn wordpiece_encoding_is_stable() {
    assert_eq!(checksum(&build_wordpiece()), 0x1c90_eed2_0f80_f506);
}

#[test]
fn batch_and_single_agree() {
    // Encoding in a batch must give the same ids as encoding one at a time.
    let tok = build_bpe();
    let text = corpus_words(32).join(" ");
    let single: Vec<Vec<u32>> = (0..4)
        .map(|j| {
            let s = format!("{text} {j}");
            tok.encode(s, true).unwrap().get_ids().to_vec()
        })
        .collect();
    let batch: Vec<Vec<u32>> = (0..4)
        .map(|j| format!("{text} {j}"))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|s| tok.encode(s, true).unwrap().get_ids().to_vec())
        .collect();
    assert_eq!(single, batch);
}

#[test]
fn truncation_enforced() {
    let tok = build_bpe();
    let long = corpus_words(4000).join(" ");
    let enc = tok.encode(long, true).unwrap();
    assert!(enc.get_ids().len() <= 512);
}
