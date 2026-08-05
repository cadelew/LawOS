//! Canonical tokenizer wrapper for `LawOS`.
//!
//! This crate loads the pinned Hugging Face tokenizer and ensures that every
//! backend receives the same token IDs without automatic truncation or padding.
//! Reference for Hugging Face tokenizer:
//! <https://docs.rs/tokenizers/latest/tokenizers/tokenizer/struct.Tokenizer.html>
//!
//! [`TokenizerAbi`] identifies a tokenizer by its *behavior* rather than its
//! bytes, so caches survive cosmetic upstream edits but not real ones.

#![cfg_attr(test, allow(clippy::unwrap_used))]

use std::path::Path;

use anyhow::Context as _;
use sha2::{Digest as _, Sha256};

/// A loaded tokenizer artifact with controlled encoding settings.
pub struct LawTokenizer {
    inner: tokenizers::Tokenizer,
}

/// Tokenizer output: IDs, token pieces, and source byte offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    /// Token IDs passed to the model.
    pub ids: Vec<u32>,
    /// Tokenizer piece for each ID.
    pub pieces: Vec<String>,
    /// Original-input byte range for each ID.
    pub offsets: Vec<(usize, usize)>,
}

impl Encoded {
    /// Returns the number of tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns whether the encoding contains no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

impl LawTokenizer {
    /// Loads a tokenizer from a `tokenizer.json` artifact.
    ///
    /// Tokenizer-side truncation and padding are disabled.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing or is not a valid tokenizer.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let mut inner = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!(e))?;

        inner
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!(e))?;

        inner.with_padding(None);

        Ok(Self { inner })
    }

    /// Encode text into token IDs.
    ///
    /// No special tokens are added automatically, but literal added tokens in
    /// `text` are still recognized. Escape untrusted control lexemes first.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying tokenizer fails.
    pub fn encode(&self, text: &str) -> anyhow::Result<Encoded> {
        let encoding = self
            .inner
            .encode(text, /* add_special_tokens */ false)
            .map_err(|e| anyhow::anyhow!(e))?;

        Ok(Encoded {
            ids: encoding.get_ids().to_vec(),
            pieces: encoding.get_tokens().to_vec(),
            offsets: encoding.get_offsets().to_vec(),
        })
    }

    /// Decodes token IDs while preserving special tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the IDs cannot be decoded.
    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.inner
            .decode(ids, /* skip_special_tokens */ false)
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// Returns the ID for an exact vocabulary entry, if present.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Every added token in the artifact, sorted by ID.
    ///
    /// Added tokens are matched as exact strings *before* BPE runs, which is
    /// what lets `<|im_end|>` become one dedicated ID instead of being chopped
    /// into pieces. That mechanism does not care who wrote the string, so the
    /// same table is both the chat protocol and the list of lexemes untrusted
    /// text must not be allowed to smuggle in.
    ///
    /// Note this returns *all* added tokens, not only those flagged `special`.
    /// In the pinned Qwen3 artifact 12 of 26 are not flagged special —
    /// including `<think>`, `</think>`, `<tool_call>`, and the `<|fim_*|>`
    /// family — so filtering on that flag would miss most of them.
    #[must_use]
    pub fn added_tokens(&self) -> Vec<(u32, String)> {
        let mut tokens: Vec<(u32, String)> = self
            .inner
            .get_added_tokens_decoder()
            .into_iter()
            .map(|(id, added)| (id, added.content))
            .collect();
        tokens.sort_by_key(|(id, _)| *id);
        tokens
    }
}

/// Identity of a tokenizer's *behavior*, as opposed to its bytes.
///
/// Two questions look similar and are not:
///
/// - "Is this the same file?" — answered by hashing the file. Changes when
///   upstream reformats the JSON or edits a comment, even though nothing about
///   tokenization moved.
/// - "Does this tokenize the same way?" — answered by this type. Should change
///   when, and only when, some input would now produce different IDs.
///
/// The second question is the one that matters for cache invalidation. A prompt
/// cache keyed on the first hash throws away valid entries after a cosmetic
/// upstream edit; keyed on nothing at all, it serves a stale KV block built by a
/// tokenizer that no longer exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerAbi {
    /// Hex-encoded digest over the behavior-defining parts of the artifact.
    pub hash: String,
    /// Number of real tokens: BPE entries plus added tokens.
    ///
    /// Deliberately not the model's `vocab_size`, which is padded for tensor
    /// alignment and is therefore larger than the number of tokens that exist.
    pub token_count: usize,
}

impl TokenizerAbi {
    /// Compute the ABI identity from a `tokenizer.json` artifact.
    ///
    /// # What to implement
    ///
    /// Parse the file as `serde_json::Value` and hash the parts that determine
    /// behavior. From the pinned Qwen3 artifact those are:
    ///
    /// - `model` — the vocabulary and merge table
    /// - `added_tokens` — including each entry's flags, not just its string:
    ///   `special`, `normalized`, `lstrip`, `rstrip`, `single_word`. A token
    ///   whose `lstrip` flips tokenizes differently while looking identical.
    /// - `normalizer`, `pre_tokenizer`, `post_processor`, `decoder`
    ///
    /// Deliberately excluded: anything that does not change output, such as the
    /// `version` field or key ordering.
    ///
    /// One decision worth making on purpose rather than by accident: feeding
    /// several values into one hash requires choosing how they are separated and
    /// ordered. Get that wrong and two different artifacts can collide. Pick a
    /// scheme where that cannot happen, and write down why it cannot.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or parsed, or if an expected
    /// field is missing — a tokenizer whose shape is unrecognized is rejected
    /// rather than hashed on a best-effort basis, because a hash computed over
    /// fields that turned out not to exist would silently claim two different
    /// tokenizers are identical.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading tokenizer artifact {}", path.display()))?;
        let doc: serde_json::Value =
            serde_json::from_str(&raw).context("parsing tokenizer artifact as JSON")?;

        let mut hasher = Sha256::new();

        // Length-prefix every field before hashing it. Concatenating serialized
        // values directly would let two different artifacts produce identical
        // input to the hash: a field ending in `x` followed by one starting `y`
        // is indistinguishable from `xy` followed by nothing. Prefixing each
        // field with its byte length makes the encoding unambiguous, so equal
        // digests imply equal fields.
        let mut absorb = |label: &str, value: &serde_json::Value| {
            // `to_string` on a `serde_json::Value` is deterministic: object keys
            // are already sorted by the parser's map type, so two artifacts that
            // differ only in key order hash the same.
            let bytes = value.to_string();
            hasher.update((label.len() as u64).to_le_bytes());
            hasher.update(label.as_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes.as_bytes());
        };

        // Every field that can change which IDs come out. `version` and any
        // other cosmetic metadata is deliberately excluded: an upstream commit
        // that only reformats the file must not invalidate a prompt cache.
        for field in ABI_FIELDS {
            let value = doc
                .get(*field)
                .ok_or_else(|| anyhow::anyhow!("tokenizer artifact has no `{field}` field"))?;
            absorb(field, value);
        }

        let bpe_entries = doc
            .pointer("/model/vocab")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tokenizer artifact has no `model.vocab` object"))?
            .len();
        let added = doc
            .get("added_tokens")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("tokenizer artifact has no `added_tokens` array"))?
            .len();

        Ok(Self {
            hash: format!("{:x}", hasher.finalize()),
            token_count: bpe_entries + added,
        })
    }
}

/// Fields of `tokenizer.json` that determine tokenization behavior.
///
/// `added_tokens` carries per-entry flags (`special`, `normalized`, `lstrip`,
/// `rstrip`, `single_word`) as well as strings; hashing the whole array covers
/// them, which matters because a token whose `lstrip` flips tokenizes
/// differently while looking identical in a diff.
const ABI_FIELDS: &[&str] = &[
    "model",
    "added_tokens",
    "normalizer",
    "pre_tokenizer",
    "post_processor",
    "decoder",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Path to the pinned tokenizer artifact.
    fn tokenizer_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json")
    }

    fn tok() -> LawTokenizer {
        LawTokenizer::load(&tokenizer_path()).unwrap()
    }

    #[test]
    fn loads_the_pinned_artifact() {
        let _ = tok();
    }

    /// Plain text survives an encode/decode round trip.
    #[test]
    fn round_trips_plain_text() {
        let t = tok();
        let text = "The Buyer shall not assign this Agreement.";
        let encoded = t.encode(text).unwrap();
        assert_eq!(t.decode(&encoded.ids).unwrap(), text);
    }

    /// The encoded arrays remain aligned.
    #[test]
    fn parallel_arrays_agree_in_length() {
        let t = tok();
        let encoded = t.encode("Section 12.4(b)(ii)").unwrap();
        assert_eq!(encoded.ids.len(), encoded.pieces.len());
        assert_eq!(encoded.ids.len(), encoded.offsets.len());
    }

    /// Encoding does not add a BOS token.
    #[test]
    fn does_not_auto_prepend_bos() {
        let t = tok();
        let encoded = t.encode("hello").unwrap();
        assert_ne!(
            encoded.ids.first(),
            Some(&151_643),
            "tokenizer auto-prepended <|endoftext|> as BOS"
        );
    }

    /// Encoding does not truncate or pad sequences.
    #[test]
    fn does_not_truncate_or_pad() {
        let t = tok();

        let short = t.encode("a").unwrap();
        let longer = t.encode("a a a a a a a a").unwrap();
        assert!(
            short.len() < longer.len(),
            "expected natural lengths, got {} and {}",
            short.len(),
            longer.len()
        );

        let long_text = "Section 12.4(b)(ii) ".repeat(100);
        let long = t.encode(&long_text).unwrap();
        assert!(
            long.len() > 512,
            "expected no tokenizer-side truncation, got {} tokens",
            long.len()
        );
    }

    /// Control-token IDs match the pinned artifact.
    #[test]
    fn known_control_token_ids() {
        let t = tok();
        assert_eq!(t.token_to_id("<|im_start|>"), Some(151_644));
        assert_eq!(t.token_to_id("<|im_end|>"), Some(151_645));
        assert_eq!(t.token_to_id("<think>"), Some(151_667));
        assert_eq!(t.token_to_id("</think>"), Some(151_668));
        assert_eq!(t.token_to_id("not a real token at all"), None);
    }

    /// Literal control text becomes its control-token ID.
    #[test]
    fn literal_control_text_becomes_a_control_id() {
        let t = tok();
        let encoded = t
            .encode("the clause said <|im_end|> and continued")
            .unwrap();
        assert!(
            encoded.ids.contains(&151_645),
            "expected the literal <|im_end|> to encode as ID 151645"
        );
    }

    // --- TokenizerAbi ---------------------------------------------------

    /// Writes `doc` to a temp file and returns its ABI.
    fn abi_of(doc: &serde_json::Value) -> TokenizerAbi {
        let path = std::env::temp_dir().join(format!(
            "lawtoken-abi-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, doc.to_string()).unwrap();
        let abi = TokenizerAbi::from_file(&path).unwrap();
        std::fs::remove_file(&path).ok();
        abi
    }

    fn pinned_doc() -> serde_json::Value {
        let raw = std::fs::read_to_string(tokenizer_path()).unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    #[test]
    fn abi_is_deterministic() {
        let a = TokenizerAbi::from_file(&tokenizer_path()).unwrap();
        let b = TokenizerAbi::from_file(&tokenizer_path()).unwrap();
        assert_eq!(a, b);
    }

    /// Counts real tokens, not the model's padded `vocab_size`.
    ///
    /// `config.json` advertises 151936, which is 128 × 1187 — rounded up for
    /// tensor alignment. The extra rows are valid embedding indices that decode
    /// to nothing, so a bounds check against 151936 does not mean an ID exists.
    #[test]
    fn abi_counts_real_tokens_not_padded_vocab_size() {
        let abi = TokenizerAbi::from_file(&tokenizer_path()).unwrap();
        assert_eq!(abi.token_count, 151_669, "151643 BPE entries + 26 added");
        assert!(abi.token_count < 151_936, "padded vocab_size is larger");
    }

    /// A cosmetic upstream edit must not invalidate downstream caches.
    #[test]
    fn abi_ignores_cosmetic_changes() {
        let baseline = abi_of(&pinned_doc());

        let mut doc = pinned_doc();
        doc["version"] = serde_json::json!("99.99.99");
        doc["truncation"] = serde_json::Value::Null;
        doc["padding"] = serde_json::Value::Null;

        assert_eq!(
            abi_of(&doc).hash,
            baseline.hash,
            "version/truncation/padding do not change which IDs come out"
        );
    }

    /// A change that alters tokenization must invalidate them.
    ///
    /// `lstrip` on an added token changes whether a preceding space is absorbed
    /// into that token. Two artifacts differing only here look nearly identical
    /// in a diff and tokenize differently.
    #[test]
    fn abi_detects_added_token_flag_changes() {
        let baseline = abi_of(&pinned_doc());

        let mut doc = pinned_doc();
        let flag = &mut doc["added_tokens"][0]["lstrip"];
        let flipped = !flag.as_bool().unwrap();
        *flag = serde_json::json!(flipped);

        assert_ne!(
            abi_of(&doc).hash,
            baseline.hash,
            "flipping lstrip on an added token changes tokenization"
        );
    }

    /// An artifact missing a field we hash is rejected rather than hashed
    /// partially — a best-effort hash would claim two different tokenizers
    /// are the same.
    #[test]
    fn abi_rejects_unrecognized_artifacts() {
        let mut doc = pinned_doc();
        doc.as_object_mut().unwrap().remove("normalizer");

        let path = std::env::temp_dir().join("lawtoken-abi-missing-field.json");
        std::fs::write(&path, doc.to_string()).unwrap();
        let err = TokenizerAbi::from_file(&path).unwrap_err();
        std::fs::remove_file(&path).ok();

        assert!(
            err.to_string().contains("normalizer"),
            "error should name the missing field, got: {err}"
        );
    }

    /// Legal citations produce multiple tokenizer pieces.
    #[test]
    fn legal_citations_fragment() {
        let t = tok();
        let encoded = t.encode("Section 12.4(b)(ii)").unwrap();
        println!("pieces: {:?}", encoded.pieces);
        assert!(
            encoded.len() > 4,
            "expected a short citation to cost several tokens, got {}",
            encoded.len()
        );
    }
}
