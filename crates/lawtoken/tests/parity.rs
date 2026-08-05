//! Parity against the Hugging Face reference tokenizer.
//!
//! # What this is proving
//!
//! `lawtoken` and the Python `tokenizers` library are supposed to be running the
//! same tokenizer, because they load the same `tokenizer.json`. "Supposed to" is
//! doing a lot of work in that sentence: the pipeline described by that file
//! (normalizer, pre-tokenizer, model, post-processor, decoder) is executed by
//! code that has to agree, at versions that differ.
//!
//! If they disagree on even one fixture, then "the Qwen3 tokenizer" is not a
//! single thing, and every prompt, cache key, benchmark, and training label that
//! assumed it was becomes suspect.
//!
//! Note on strength: the Python `tokenizers` package is bindings over the same
//! Rust crate this crate uses, so this catches version drift rather than an
//! independent reimplementation. The genuinely independent implementation is
//! llama.cpp's, and this harness is what it gets pointed at later.
//!
//! Regenerate the answer key with:
//!
//! ```sh
//! ./.venv/bin/python scripts/gen-parity-fixtures.py
//! ```

#![allow(clippy::unwrap_used)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use lawtoken::LawTokenizer;

/// One fixture from `expected.json`, as produced by the Python reference.
#[derive(Debug, serde::Deserialize)]
struct Fixture {
    name: String,
    text: String,
    ids: Vec<u32>,
    tokens: Vec<String>,
    offsets: Vec<[usize; 2]>,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tokenizer() -> LawTokenizer {
    LawTokenizer::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json"),
    )
    .unwrap()
}

fn load_fixtures() -> Vec<Fixture> {
    let path = fixtures_dir().join("expected.json");
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "could not read {}: {e}\n\
             run: ./.venv/bin/python scripts/gen-parity-fixtures.py",
            path.display()
        )
    });
    serde_json::from_str(&raw).unwrap()
}

/// Collects failures across all fixtures so a whole category of divergence is
/// visible at once, then fails with every one of them.
///
/// Bailing on the first mismatch hides the shape of the problem: a normalizer
/// difference usually takes out every Unicode fixture simultaneously, and five
/// related failures name the cause where one names nothing.
fn report(failures: &[String], checked: usize, what: &str) {
    assert!(checked > 0, "no fixtures loaded");
    if failures.is_empty() {
        return;
    }
    let mut msg = format!(
        "\n{} of {checked} fixtures diverged from the reference on {what}:\n",
        failures.len()
    );
    for f in failures {
        let _ = write!(msg, "\n{f}");
    }
    panic!("{msg}");
}

/// The headline test: every fixture must produce identical IDs.
#[test]
fn token_ids_match_reference() {
    let t = tokenizer();
    let fixtures = load_fixtures();
    let mut failures = Vec::new();

    for f in &fixtures {
        let got = t.encode(&f.text).unwrap();
        if got.ids != f.ids {
            failures.push(format!(
                "  [{}] {:?}\n    expected {} ids: {:?}\n      pieces: {:?}\n    actual   {} ids: {:?}\n      pieces: {:?}",
                f.name,
                f.text,
                f.ids.len(),
                f.ids,
                f.tokens,
                got.ids.len(),
                got.ids,
                got.pieces,
            ));
        }
    }

    report(&failures, fixtures.len(), "token ids");
}

/// Pieces should match too. Weaker than IDs — this is a debugging aid that makes
/// an ID divergence readable.
#[test]
fn token_pieces_match_reference() {
    let t = tokenizer();
    let fixtures = load_fixtures();
    let mut failures = Vec::new();

    for f in &fixtures {
        let got = t.encode(&f.text).unwrap();
        if got.pieces != f.tokens {
            failures.push(format!(
                "  [{}] {:?}\n    expected: {:?}\n    actual:   {:?}",
                f.name, f.text, f.tokens, got.pieces
            ));
        }
    }

    report(&failures, fixtures.len(), "token pieces");
}

/// Offsets map tokens back to source text. If these diverge, citations break
/// even when the IDs agree.
#[test]
fn offsets_match_reference() {
    let t = tokenizer();
    let fixtures = load_fixtures();
    let mut failures = Vec::new();

    for f in &fixtures {
        let got = t.encode(&f.text).unwrap();
        let expected: Vec<(usize, usize)> = f.offsets.iter().map(|o| (o[0], o[1])).collect();
        if got.offsets != expected {
            failures.push(format!(
                "  [{}] {:?}\n    expected: {:?}\n    actual:   {:?}",
                f.name, f.text, expected, got.offsets
            ));
        }
    }

    report(&failures, fixtures.len(), "offsets");
}

/// Decoding the reference IDs must reproduce the original text.
///
/// The pipeline's normalizer is NFC, so input that is not already NFC is
/// rewritten before encoding and no decode can undo that. The fixtures that fail
/// here are exactly the inputs where "quote the contract exactly" cannot be
/// served by a token round trip — a constraint the evidence layer inherits.
///
/// The list is narrower than it looks, and the reason is worth stating: **NFC is
/// canonical-only**. It composes decomposed sequences (`e` + combining acute
/// becomes `é`, destroying the original bytes) but leaves *compatibility*
/// characters alone. Soft hyphens and the `ﬃ` ligature survive untouched —
/// NFKC would fold them, NFC does not. Good news for fidelity: contract
/// typography mostly survives, and only decomposed accents are destroyed.
///
/// Rather than asserting nothing fails, this asserts the failures are *the ones
/// we know about*, in both directions. A new entry is a real finding; a fixture
/// that stops being lossy means this reasoning went stale.
#[test]
fn decode_round_trips_except_for_known_normalization() {
    /// Fixtures whose text is altered by NFC normalization before encoding.
    const KNOWN_LOSSY: &[&str] = &["accent_nfd"];

    let t = tokenizer();
    let fixtures = load_fixtures();
    let mut unexpected = Vec::new();
    let mut recovered = Vec::new();

    for f in &fixtures {
        let decoded = t.decode(&f.ids).unwrap();
        let lossy = decoded != f.text;
        let known = KNOWN_LOSSY.contains(&f.name.as_str());

        match (lossy, known) {
            (true, false) => unexpected.push(format!(
                "  [{}] decode did not reproduce the input\n    in:  {:?}\n    out: {:?}",
                f.name, f.text, decoded
            )),
            (false, true) => recovered.push(f.name.clone()),
            _ => {}
        }
    }

    assert!(
        recovered.is_empty(),
        "these were expected to be lossy but round-tripped cleanly, \
         so KNOWN_LOSSY is stale: {recovered:?}"
    );
    report(&unexpected, fixtures.len(), "decode round trip");
}
