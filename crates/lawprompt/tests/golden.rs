//! Byte-exact agreement with the pinned Qwen3 chat template.
//!
//! The template in `tokenizer_config.json` is the executable specification. This
//! renders the same conversations through Jinja (see
//! `scripts/gen-prompt-fixtures.py`) and requires `lawprompt` to produce
//! identical bytes.
//!
//! Matching *bytes* rather than "close enough" is the point. A missing newline
//! after a role marker, or the empty `<think></think>` block omitted, produces a
//! prompt shaped differently from anything the model was tuned on. It will still
//! answer, plausibly, and nothing will report a problem.
//!
//! Regenerate with:
//!
//! ```sh
//! ./.venv/bin/python scripts/gen-prompt-fixtures.py
//! ```

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use lawprompt::{PromptCompiler, PromptRequest, Trusted, Untrusted};
use lawtoken::LawTokenizer;

#[derive(Debug, serde::Deserialize)]
struct Expected {
    name: String,
    rendered: String,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn compiler() -> PromptCompiler {
    let tokenizer = LawTokenizer::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json"),
    )
    .unwrap();
    PromptCompiler::new(tokenizer).unwrap()
}

fn expected(name: &str) -> String {
    let raw = std::fs::read_to_string(fixtures_dir().join("expected.json")).unwrap_or_else(|e| {
        panic!("run ./.venv/bin/python scripts/gen-prompt-fixtures.py first: {e}")
    });
    let all: Vec<Expected> = serde_json::from_str(&raw).unwrap();
    all.into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("no fixture named {name}"))
        .rendered
}

/// Shows the first differing byte, which is far more useful than two long
/// strings side by side when the difference is one newline.
fn assert_bytes_eq(actual: &str, want: &str, label: &str) {
    if actual == want {
        return;
    }
    let at = actual
        .bytes()
        .zip(want.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| actual.len().min(want.len()));
    panic!(
        "{label}: rendered bytes differ at offset {at}\n\
         expected: {:?}\n\
         actual:   {:?}\n\
         expected from {at}: {:?}\n\
         actual   from {at}: {:?}",
        want,
        actual,
        &want[at.min(want.len())..],
        &actual[at.min(actual.len())..],
    );
}

/// The layout the product actually uses: system, question, no evidence.
#[test]
fn matches_template_for_system_and_question() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new("May Buyer assign the agreement without consent?"),
    };
    let (rendered, _, _) = c.render(&request);
    assert_bytes_eq(
        &rendered,
        &expected("system_user_nonthinking"),
        "system_user_nonthinking",
    );
}

/// Empty question. The template does not special-case it and neither may we.
#[test]
fn matches_template_for_empty_question() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new(""),
    };
    let (rendered, _, _) = c.render(&request);
    assert_bytes_eq(&rendered, &expected("empty_question"), "empty_question");
}

/// Newlines inside the user turn must survive untouched.
#[test]
fn matches_template_for_multiline_question() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new("line one\nline two\n\nline four"),
    };
    let (rendered, _, _) = c.render(&request);
    assert_bytes_eq(&rendered, &expected("multiline_user"), "multiline_user");
}

/// Contract typography must not be normalized, re-encoded, or escaped.
#[test]
fn matches_template_for_unicode_typography() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new(
            "the \u{201c}Agreement\u{201d} \u{2014} including \u{a7}\u{a7} 4.2(a)(iii) \u{2014} governs",
        ),
    };
    let (rendered, _, _) = c.render(&request);
    assert_bytes_eq(
        &rendered,
        &expected("unicode_typography"),
        "unicode_typography",
    );
}

/// The generation prefix must carry the empty thinking block.
///
/// This is the detail that is invisible in the model card and only present in
/// the Jinja: `enable_thinking=false` emits `<think>\n\n</think>\n\n` rather
/// than omitting the markers.
#[test]
fn generation_prefix_includes_empty_thinking_block() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("s"),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new("q"),
    };
    let (rendered, _, _) = c.render(&request);
    assert!(
        rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "generation prefix wrong, got tail: {:?}",
        &rendered[rendered.len().saturating_sub(60)..]
    );
}

/// Evidence frames sit inside the user turn, so adding them must not disturb the
/// surrounding control syntax.
#[test]
fn evidence_frames_preserve_turn_structure() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![lawprompt::EvidenceFrame {
            node_id: "node-0042".into(),
            document: "msa-v3".into(),
            section: "12.4".into(),
            page: Some(37),
            text: Untrusted::new(
                "Neither party may assign this Agreement without the prior written consent of the other party.",
            ),
        }],
        final_instruction: None,
        question: Untrusted::new("May Buyer assign the agreement without consent?"),
    };
    let (rendered, _, _) = c.render(&request);
    assert_bytes_eq(&rendered, &expected("evidence_frame"), "evidence_frame");
}

/// The rendered prompt must tokenize to exactly the control IDs we expect, in
/// order, with no extras.
#[test]
fn control_tokens_appear_exactly_where_expected() {
    const IM_START: u32 = 151_644;
    const IM_END: u32 = 151_645;
    const THINK: u32 = 151_667;
    const THINK_END: u32 = 151_668;

    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![],
        final_instruction: None,
        question: Untrusted::new("May Buyer assign the agreement without consent?"),
    };
    let compiled = c.compile(&request).unwrap();

    let control: Vec<u32> = compiled
        .ids
        .iter()
        .copied()
        .filter(|id| matches!(*id, IM_START | IM_END | THINK | THINK_END))
        .collect();

    assert_eq!(
        control,
        vec![
            IM_START, IM_END, // system turn
            IM_START, IM_END, // user turn
            IM_START, THINK, THINK_END, // assistant prefix
        ],
    );
}

/// Segment ranges must tile the prompt with no gaps and no overlaps.
///
/// The control-token assertion in `compile` looks up a byte offset's segment, so
/// a gap would silently classify part of the prompt as untrusted-by-default and
/// an overlap would make the answer order-dependent.
#[test]
fn segment_ranges_tile_the_prompt() {
    let c = compiler();
    let request = PromptRequest {
        system: Trusted::new("You analyze only the supplied agreement."),
        evidence: vec![lawprompt::EvidenceFrame {
            node_id: "node-1".into(),
            document: "doc".into(),
            section: "1.1".into(),
            page: Some(1),
            text: Untrusted::new("Some provision text."),
        }],
        final_instruction: None,
        question: Untrusted::new("A question?"),
    };
    let (rendered, segments, _) = c.render(&request);

    let mut cursor = 0usize;
    for s in &segments {
        assert_eq!(s.range.0, cursor, "gap or overlap before {:?}", s.segment);
        assert!(s.range.1 >= s.range.0, "inverted range on {:?}", s.segment);
        cursor = s.range.1;
    }
    assert_eq!(
        cursor,
        rendered.len(),
        "segments do not reach end of prompt"
    );
}
