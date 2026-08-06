//! Checking what the model said against what the document says.
//!
//! # Three ways a plausible answer is wrong
//!
//! 1. **The section does not exist.** The model writes `Section 99.9`. Easy to
//!    catch and the least likely of the three.
//! 2. **The section exists but was never shown.** Subtler and far more common: a
//!    real address the model produced from its own training rather than from the
//!    evidence. It survives any check that only asks "is this a real section?".
//! 3. **The quote is not in the text.** A paraphrase presented as a quotation, or
//!    a quotation with a negation quietly dropped.
//!
//! # Why quotes are compared through NFC and folded whitespace
//!
//! Unit 2 established that decoding does not reproduce source bytes: NFC composes
//! decomposed accents, so `re\u{301}sume\u{301}` in the contract comes back as
//! `résumé`. And the extractor's line breaks are not semantic — a clause wrapped
//! across three source lines is one sentence. Byte equality would reject correct
//! quotations for both reasons.
//!
//! It is still exact in the way that matters: a quote differing by one word fails,
//! and the word that matters is usually `not`.

use lawdoc::{LawDocument, NodeId};
use lawprompt::{CompiledPrompt, EscapeRecord, ReservedLexemes};
use unicode_normalization::UnicodeNormalization;

use crate::compile::EvidencePackage;

/// One citation extracted from an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    /// The address as the model wrote it.
    pub section: String,
    /// Quoted supporting text, if the answer gave any.
    pub quote: Option<String>,
}

/// What checking a claim produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The section was shown to the model and the quote is in it.
    Supported {
        /// The node cited.
        node: NodeId,
    },
    /// No such provision in this document revision.
    UnknownSection,
    /// A real provision, but not one this package contained.
    ///
    /// The model produced an address it was not given. Whether it guessed or
    /// recalled it from training, the citation is not evidence.
    OutsideEvidence {
        /// The node it names.
        node: NodeId,
    },
    /// The provision was shown, but does not contain the quoted text.
    QuoteNotFound {
        /// The node cited.
        node: NodeId,
    },
}

impl Verdict {
    /// Whether this claim may be repeated to a user.
    #[must_use]
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { .. })
    }
}

/// Verdict produced when only the exact evidence excerpts sent over the daemon
/// protocol are available, rather than the complete parsed document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExcerptVerdict {
    /// Exactly one excerpt had the address and contained the quote.
    Supported {
        /// Position of the supporting excerpt in the submitted evidence list.
        evidence_index: usize,
    },
    /// No submitted excerpt had the cited address.
    UnknownSection,
    /// Multiple excerpts had the address, so resolving it would be ambiguous.
    AmbiguousSection,
    /// The address was submitted, but its text did not contain the quote.
    QuoteNotFound,
}

impl ExcerptVerdict {
    /// Whether the citation is supported by exactly one submitted excerpt.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { .. })
    }
}

/// Check claims against the exact ordered evidence excerpts emitted by a daemon.
///
/// Address matching is exact and duplicates are rejected as ambiguous. Quotes
/// use the same NFC and whitespace-folded comparison as full-document
/// verification.
#[must_use]
pub fn verify_excerpts(
    excerpts: &[(&str, &str, Option<&str>)],
    claims: &[Claim],
) -> Vec<(Claim, ExcerptVerdict)> {
    claims
        .iter()
        .map(|claim| {
            let matching: Vec<_> = excerpts
                .iter()
                .enumerate()
                .filter(|(_, (address, _, _))| *address == claim.section)
                .collect();
            let verdict = match matching.as_slice() {
                [] => ExcerptVerdict::UnknownSection,
                [(index, (_, text, prompt_text))] => {
                    let quote = claim.quote.as_deref().unwrap_or_default();
                    let quote = comparable(quote);
                    let source_contains = comparable(text).contains(&quote);
                    let prompt_contains = prompt_text
                        .is_some_and(|prompt_text| comparable(prompt_text).contains(&quote));
                    if !quote.is_empty() && (source_contains || prompt_contains) {
                        ExcerptVerdict::Supported {
                            evidence_index: *index,
                        }
                    } else {
                        ExcerptVerdict::QuoteNotFound
                    }
                }
                _ => ExcerptVerdict::AmbiguousSection,
            };
            (claim.clone(), verdict)
        })
        .collect()
}

/// Check every claim against the package that was actually sent.
///
/// `prompt` supplies the escape records. The model saw escaped text, so a quote
/// it copied back may contain escape sequences that the contract does not; those
/// are reversed by recorded range before comparison — never by pattern, since a
/// document may legitimately contain the escape sequence itself.
#[must_use]
pub fn verify(
    document: &LawDocument,
    package: &EvidencePackage,
    prompt: Option<&CompiledPrompt>,
    claims: &[Claim],
) -> Vec<(Claim, Verdict)> {
    let included: Vec<NodeId> = package.included().collect();

    claims
        .iter()
        .map(|claim| {
            let verdict = check(document, &included, prompt, claim);
            (claim.clone(), verdict)
        })
        .collect()
}

fn check(
    document: &LawDocument,
    included: &[NodeId],
    prompt: Option<&CompiledPrompt>,
    claim: &Claim,
) -> Verdict {
    let Some(node) = document.by_address(&claim.section) else {
        return Verdict::UnknownSection;
    };
    if !included.contains(&node.id) {
        return Verdict::OutsideEvidence { node: node.id };
    }

    let Some(quote) = &claim.quote else {
        return Verdict::Supported { node: node.id };
    };

    let restored = restore(quote, prompt);

    if comparable(&restored).is_empty() {
        return Verdict::Supported { node: node.id };
    }
    if comparable(&node.text).contains(&comparable(&restored)) {
        Verdict::Supported { node: node.id }
    } else {
        Verdict::QuoteNotFound { node: node.id }
    }
}

/// Reverse the escaping the model saw, for a quote taken from the prompt.
///
/// [`CompiledPrompt::escapes`] indexes the *whole rendered prompt*, while a quote
/// is a fragment of it. Handing those records straight to
/// [`ReservedLexemes::unescape`] slices the fragment with whole-prompt offsets —
/// which panics, loudly and immediately, rather than producing a wrong answer.
///
/// So the quote is located in the rendering and the records that fall inside it
/// are rebased. Still by range, never by pattern: Unit 3 established that
/// searching for the escape sequence is ambiguous when a document legitimately
/// contains one, and this is the same argument one level up.
fn restore(quote: &str, prompt: Option<&CompiledPrompt>) -> String {
    let Some(prompt) = prompt else {
        return quote.to_string();
    };
    let Some(at) = prompt.rendered.find(quote) else {
        // Not a fragment of what was sent. Nothing to reverse, and the comparison
        // below will judge it on its own terms.
        return quote.to_string();
    };
    let end = at + quote.len();

    let local: Vec<EscapeRecord> = prompt
        .escapes
        .iter()
        .filter(|record| record.escaped.0 >= at && record.escaped.1 <= end)
        .map(|record| EscapeRecord {
            original: record.original,
            escaped: (record.escaped.0 - at, record.escaped.1 - at),
            lexeme: record.lexeme.clone(),
        })
        .collect();

    ReservedLexemes::unescape(quote, &local)
}

/// The form two pieces of text are compared in.
///
/// NFC because the document may hold decomposed accents the model returns
/// composed; folded whitespace because the extractor's line breaks carry no
/// meaning. Case is preserved: `Party` and `party` are different things in a
/// contract, and a quotation that changes one is not the same quotation.
fn comparable(text: &str) -> String {
    text.nfc()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Pull citations out of an answer.
///
/// Recognizes `Section 12.4(b)` and a following quotation on the same line. This
/// is a convenience for the CLI, not a contract: structured output is what a
/// production path should parse, and this exists so the verifier can be exercised
/// against free text today.
#[must_use]
pub fn claims_in(answer: &str) -> Vec<Claim> {
    let mut out = Vec::new();
    for line in answer.lines() {
        let mut words = line.split_whitespace().peekable();
        while let Some(word) = words.next() {
            let keyword = word.trim_matches(|c: char| !c.is_alphanumeric());
            if !matches!(
                keyword.to_lowercase().as_str(),
                "section" | "article" | "clause"
            ) {
                continue;
            }
            let Some(address) = words.peek() else {
                continue;
            };
            let address = address
                .trim_end_matches([',', ';', ':', '.'])
                .trim_matches(|c: char| c == '"' || c == '\u{201c}' || c == '\u{201d}');
            if address.is_empty() {
                continue;
            }
            out.push(Claim {
                section: address.to_string(),
                quote: quoted_span(line),
            });
        }
    }
    out
}

/// The first double-quoted span on a line, straight or curly.
fn quoted_span(line: &str) -> Option<String> {
    for (open, close) in [('"', '"'), ('\u{201c}', '\u{201d}')] {
        if let Some(start) = line.find(open) {
            let rest = &line[start + open.len_utf8()..];
            if let Some(end) = rest.find(close) {
                let quote = &rest[..end];
                if !quote.trim().is_empty() {
                    return Some(quote.to_string());
                }
            }
        }
    }
    None
}
