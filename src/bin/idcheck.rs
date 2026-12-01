// Print a stable checksum of token ids for a fixed corpus, for both tokenizers.
// Used to prove an optimization produces identical output.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use tokenizers::tokenizer::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::processors::bert::BertProcessing;

fn corpus_words(n: usize) -> Vec<String> {
    let vocab = ["the","of","and","to","in","a","is","that","for","it","as","was",
        "with","be","by","on","not","he","i","this","are","or","his","from","at",
        "which","but","have","an","they","model","data","train","token","input",
        "vector","function","matrix","gradient","network","layer","batch","sequence","loss"];
    (0..n).map(|i| vocab[(i*7+3)%vocab.len()].to_string()).collect()
}

fn build_bpe() -> Tokenizer {
    let mut vocab: std::collections::HashMap<String,u32> = std::collections::HashMap::new();
    for b in 0u32..256 { let ch = char::from_u32(b).unwrap_or('\u{FFFD}'); vocab.insert(ch.to_string(), b); }
    let mut id = 256u32;
    for w in ["the","of","and","token","model","data","train","vector"] { vocab.insert(w.to_string(), id); id+=1; }
    let bpe = BPE::builder().vocab_and_merges(vocab, Vec::<(String,String)>::new()).build().unwrap();
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::default()));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.with_truncation(Some(tokenizers::tokenizer::TruncationParams{max_length:512, ..Default::default()})).unwrap();
    tok
}

fn build_wordpiece() -> Tokenizer {
    let mut vocab: std::collections::HashMap<String,u32> = std::collections::HashMap::new();
    vocab.insert("[PAD]".into(),0); vocab.insert("[UNK]".into(),1);
    vocab.insert("[CLS]".into(),2); vocab.insert("[SEP]".into(),3);
    for (i,w) in ["the","of","and","to","in","a","is","that","for"].iter().enumerate() { vocab.insert(w.to_string(), (i as u32)+100); }
    let wp = WordPiece::builder().vocab(vocab).unk_token("[UNK]".into()).build().unwrap();
    let mut tok = Tokenizer::new(wp);
    tok.with_pre_tokenizer(Some(Whitespace::default()));
    tok.with_post_processor(Some(BertProcessing::new(("[SEP]".into(),3),("[CLS]".into(),2))));
    tok
}

fn checksum(tok: &Tokenizer) -> u64 {
    let mut h = DefaultHasher::new();
    for n in [1usize,8,64] {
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

fn main() {
    println!("bpe      {:016x}", checksum(&build_bpe()));
    println!("wordpiece {:016x}", checksum(&build_wordpiece()));
}
