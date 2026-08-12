//! Building supervised training data out of the pipeline that will serve it.
//!
//! # Why this is in Rust rather than in the training package
//!
//! The prompt a model is trained on has to be the prompt the product sends, byte
//! for byte. `lawprompt` owns the canonical rendering — the pinned Qwen3
//! template, the escaping of untrusted document text, the frame syntax — and it
//! owns it precisely because two implementations of "the same" template drift.
//! Generating targets in Python with a Hugging Face chat template would produce a
//! second renderer, and the adapter would be tuned on a prompt that never reaches
//! inference.
//!
//! That is the same error as profiling a shape the product does not produce, one
//! layer up, and it is harder to detect: the loss curve looks fine either way.
//!
//! So Rust emits JSONL and Python only consumes it. Plan §5 already draws this
//! line by making `lawtrain` an offline package downstream of the daemon.
//!
//! # Every exported example is checked by the production verifier
//!
//! A target is written only after [`lawevidence::verify`] returns
//! [`Verdict::Supported`] for every citation in it, against the very package the
//! prompt carries. Nothing here can teach the model to cite a section it was not
//! shown, or to quote text that is not in the provision — those are the two
//! failure modes `verify` exists to catch, and a training set that contains them
//! is a training set that manufactures them.
//!
//! Examples that fail are counted and reported rather than silently dropped: the
//! drop rate is a measurement of the retrieval path, not noise.
//!
//! # Status assignment, and why absences become refusals
//!
//! CUAD marks some categories genuinely absent. It is tempting to target those
//! with `not_present`, since the ground truth says so. That would be training the
//! model to make an assertion the evidence in front of it does not license:
//! focused retrieval produces [`CoverageMode::Focused`] packages, which may show
//! that something exists and may never show that nothing does.
//!
//! So a ground-truth absence under focused coverage targets
//! `insufficient_evidence` — which is the correct answer for that package, and
//! is the rule the architecture is built around. `not_present` is reserved for
//! exhaustive coverage and is therefore rare to nonexistent in this export.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use lawdoc::{CleanOptions, CleanedText, LawDocument, LegalGraph};
use laweval::corpus::{Corpus, Labelled};
use laweval::metrics::is_covered;
use lawevidence::compile::{CompileOptions, CoverageMode};
use lawevidence::schema::{AnswerStatus, Citation, StructuredAnswer};
use lawevidence::verify::{Verdict, verify};
use lawevidence::{AnswerOptions, Answered};
use lawprompt::PromptCompiler;
use lawsearch::Index;
use lawsearch::analyze::AnalyzeOptions;
use serde::Serialize;
use sha2::{Digest as _, Sha256};

/// Format version of a JSONL record. Bump on any incompatible field change.
const SCHEMA_VERSION: u32 = 1;

/// Everything the exporter needs from the command line.
pub struct ExportOptions {
    /// Contracts to draw from.
    pub limit: usize,
    /// Where the JSONL goes.
    pub out: PathBuf,
    /// Highest-ranked candidates admitted as expansion seeds.
    pub max_seeds: usize,
    /// Longest quote written into a target, in characters.
    pub max_quote_chars: usize,
    /// Also write the canonical token IDs. Large, and usually unnecessary.
    pub with_token_ids: bool,
}

/// One training example.
///
/// `prompt` is the canonical rendering and `completion` is the structured target.
/// Everything else is provenance, which plan §7.7 requires of every example: a
/// source identifier, a content hash, and its split membership.
#[derive(Debug, Serialize)]
struct Record {
    schema_version: u32,
    /// `train`, `validation`, or `test`.
    split: &'static str,
    /// CUAD's contract title.
    document: String,
    /// Grouping key the split was assigned on. See [`family_of`].
    document_family: String,
    /// Hash of the contract bytes this example was built from.
    document_sha256: String,
    /// CUAD category.
    category: String,
    /// The question as asked, from CUAD's `Details:` clause.
    question: String,
    /// Exact rendered prompt bytes. The model input.
    prompt: String,
    /// Hash of `prompt`, so a training run can prove which bytes it used.
    prompt_sha256: String,
    /// Canonical token count, for the tokenizer-parity assertion in `lawtrain`.
    prompt_tokens: usize,
    /// Canonical token IDs, when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_ids: Option<Vec<u32>>,
    /// The structured target, as the single-line JSON the model must emit.
    completion: String,
    /// `completion`'s status, lifted out for filtering and class balance.
    status: &'static str,
    /// What the package licensed the answer to say.
    coverage: &'static str,
    /// CUAD's labelled byte ranges in the raw contract, for auditing.
    label_spans: Vec<(usize, usize)>,
    /// Whether the package held a rule whose exception did not fit.
    requires_review: bool,
}

/// What the run produced, and what it threw away.
#[derive(Debug, Default)]
pub struct ExportStats {
    /// Questions the pipeline was run on.
    pub considered: usize,
    /// Records written.
    pub written: usize,
    /// Targets whose status is `answered`.
    pub answered: usize,
    /// Targets whose status is `insufficient_evidence`.
    pub insufficient: usize,
    /// Ground-truth absences, which become refusals under focused coverage.
    pub ground_truth_absences: usize,
    /// Citations the verifier rejected, whatever the reason.
    pub citations_rejected: usize,
    /// Rejected because the address did not resolve to any provision.
    ///
    /// Non-zero means an address this crate *printed* cannot be *parsed* back by
    /// `by_address`, which is a round-trip bug in the address vocabulary rather
    /// than anything to do with the corpus.
    pub rejected_unknown_section: usize,
    /// Rejected because the provision was real but not in the package.
    ///
    /// Non-zero means the label was located against a node the package does not
    /// contain, so the raw/cleaned coordinate mapping disagrees with `is_covered`.
    pub rejected_outside_evidence: usize,
    /// Rejected because the quoted text is not in the provision.
    ///
    /// The expected residue: cleaning and node-text reconstruction do not agree
    /// byte for byte on every provision.
    pub rejected_quote_not_found: usize,
    /// Examples that intended to answer but lost every citation to the verifier.
    pub downgraded_to_insufficient: usize,
    /// Byte-identical (prompt, completion) pairs seen more than once.
    pub duplicates_dropped: usize,
}

/// Run the pipeline over the labelled corpus and write training examples.
///
/// # Errors
///
/// Propagates corpus loading, prompt compilation, and file IO failures.
pub fn export(
    corpus_labels: &Path,
    text_dir: &Path,
    compiler: &PromptCompiler,
    options: &ExportOptions,
) -> Result<ExportStats> {
    let corpus = Corpus::load(corpus_labels).map_err(|error| anyhow::anyhow!("{error}"))?;
    let analyze_options = AnalyzeOptions::default();

    if let Some(parent) = options.out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let file = File::create(&options.out)
        .with_context(|| format!("creating {}", options.out.display()))?;
    let mut writer = BufWriter::new(file);

    let mut stats = ExportStats::default();
    let mut seen: HashSet<String> = HashSet::new();

    for document_labels in corpus.documents.iter().take(options.limit) {
        let Ok(raw) = corpus.text(text_dir, &document_labels.title) else {
            continue;
        };
        let document_sha256 = hash(raw.as_bytes());
        let family = family_of(&document_labels.title);
        let split = split_for(&family);

        let cleaned = lawdoc::clean(&raw, &CleanOptions::default());
        let document = lawdoc::parse_cleaned(&cleaned);
        let graph = LegalGraph::build(&document);
        let index = Index::build(&document, &analyze_options);

        for (category, label) in &document_labels.categories {
            let spans = label.ranges();
            if spans.is_empty() && !label.impossible {
                continue;
            }
            stats.considered += 1;
            if label.impossible {
                stats.ground_truth_absences += 1;
            }

            let question = question_for(category, label);
            let answer_options = AnswerOptions {
                compile: CompileOptions::default(),
                analyze: analyze_options.clone(),
                max_seeds: options.max_seeds,
                ..AnswerOptions::default()
            };
            let answered = lawevidence::answer(
                &document,
                &graph,
                &index,
                &question,
                compiler,
                &answer_options,
            )
            .map_err(|error| anyhow::anyhow!("{error}"))?;

            let target = build_target(
                &document,
                &cleaned,
                &answered,
                &spans,
                label.impossible,
                options.max_quote_chars,
                &mut stats,
            );
            let completion = target
                .to_json()
                .map_err(|error| anyhow::anyhow!("building a target for {category}: {error}"))?;

            let fingerprint = hash(
                [answered.prompt.rendered.as_bytes(), completion.as_bytes()]
                    .concat()
                    .as_slice(),
            );
            if !seen.insert(fingerprint) {
                stats.duplicates_dropped += 1;
                continue;
            }

            match target.status {
                AnswerStatus::Answered => stats.answered += 1,
                AnswerStatus::InsufficientEvidence | AnswerStatus::NotPresent => {
                    stats.insufficient += 1;
                }
            }

            let record = Record {
                schema_version: SCHEMA_VERSION,
                split,
                document: document_labels.title.clone(),
                document_family: family.clone(),
                document_sha256: document_sha256.clone(),
                category: category.clone(),
                question,
                prompt_sha256: hash(answered.prompt.rendered.as_bytes()),
                prompt_tokens: answered.prompt.token_count(),
                prompt_ids: options.with_token_ids.then(|| answered.prompt.ids.clone()),
                prompt: answered.prompt.rendered.clone(),
                completion,
                status: target.status.as_str(),
                coverage: coverage_name(answered.package.coverage),
                label_spans: spans,
                requires_review: answered.package.requires_review(),
            };
            serde_json::to_writer(&mut writer, &record)?;
            writer.write_all(b"\n")?;
            stats.written += 1;
        }
    }

    writer.flush()?;
    Ok(stats)
}

/// One included provision, in both coordinate systems it has to be seen in.
struct Provision {
    section: String,
    /// Range in the cleaned text, which is what the model was shown.
    cleaned_span: (usize, usize),
    /// The same provision in the original document, which is what CUAD annotates.
    raw_span: (usize, usize),
}

/// Decide what this example's answer should be, and prove every citation in it.
#[allow(clippy::too_many_arguments)]
fn build_target(
    document: &LawDocument,
    cleaned: &CleanedText,
    answered: &Answered,
    label_spans: &[(usize, usize)],
    impossible: bool,
    max_quote_chars: usize,
    stats: &mut ExportStats,
) -> StructuredAnswer {
    // A ground-truth absence under focused coverage is still a refusal. The
    // package did not examine the whole contract, so it cannot license absence
    // no matter what the label file knows.
    if impossible {
        return match answered.package.coverage {
            CoverageMode::Exhaustive => StructuredAnswer::not_present(),
            CoverageMode::Focused | CoverageMode::InsufficientCoverage => {
                StructuredAnswer::insufficient()
            }
        };
    }

    // Provisions in both coordinate systems at once. The label has to be
    // *located* in raw coordinates, because that is what CUAD annotates, but the
    // quote has to be *taken* in cleaned coordinates, because that is the text the
    // model was shown. Slicing the raw document instead reproduces the running
    // headers and broken hyphens that cleaning removed, and the resulting quote is
    // not a substring of the provision it came from — which the verifier catches,
    // correctly, by rejecting it.
    let included: Vec<Provision> = answered
        .package
        .included()
        .filter_map(|node_id| {
            let node = document.node(node_id)?;
            let section = node.address.to_string();
            // Only cite a provision whose address finds its way back to it.
            //
            // Measured over 60 CUAD contracts, 12.7% of nodes fail this: 386
            // duplicate addresses within a single agreement, 58 with no address
            // at all, 45 bare enumerators like `(B)` that do not parse. A
            // citation to any of them is rejected by `verify` as
            // `UnknownSection` however correct it is, so writing one into a
            // target would train the model to produce answers its own verifier
            // throws away.
            //
            // This is a workaround for an address-vocabulary bug, not a design
            // choice. It costs recall in the training set and nothing else; the
            // provisions it skips simply become refusals.
            (document.by_address(&section).map(|found| found.id) == Some(node_id)).then(|| {
                Provision {
                    section,
                    cleaned_span: node.span,
                    raw_span: cleaned.raw_span(node.span),
                }
            })
        })
        .collect();
    let retrieved: Vec<(usize, usize)> = included.iter().map(|node| node.raw_span).collect();

    let mut citations = Vec::new();
    for &label in label_spans {
        // The same whole-containment rule the evaluation harness scores on. A
        // partially delivered clause reads as an answer while omitting the
        // condition on it, and a target built from one teaches exactly that.
        if !is_covered(label, &retrieved) {
            continue;
        }
        let label_cleaned = cleaned.cleaned_span(label);
        for provision in &included {
            let start = label_cleaned.0.max(provision.cleaned_span.0);
            let end = label_cleaned.1.min(provision.cleaned_span.1);
            if start >= end {
                continue;
            }
            if let Some(quote) = quote_from(&cleaned.text, start, end, max_quote_chars) {
                citations.push(Citation {
                    section: provision.section.clone(),
                    quote,
                });
            }
        }
    }

    if citations.is_empty() {
        return StructuredAnswer::insufficient();
    }

    // The production check, against the package this prompt actually carries.
    let intended = citations.len();
    let mut proven = Vec::with_capacity(intended);
    for ((_, verdict), citation) in verify(
        document,
        &answered.package,
        Some(&answered.prompt),
        &StructuredAnswer::answered(
            citations
                .first()
                .map_or_else(String::new, |citation| citation.quote.clone()),
            citations.clone(),
        )
        .claims(),
    )
    .into_iter()
    .zip(citations)
    {
        match verdict {
            Verdict::Supported { .. } => proven.push(citation),
            Verdict::UnknownSection => stats.rejected_unknown_section += 1,
            Verdict::OutsideEvidence { .. } => stats.rejected_outside_evidence += 1,
            Verdict::QuoteNotFound { .. } => stats.rejected_quote_not_found += 1,
        }
    }

    stats.citations_rejected += intended - proven.len();
    if proven.is_empty() {
        stats.downgraded_to_insufficient += 1;
        return StructuredAnswer::insufficient();
    }
    let answer = proven
        .first()
        .map_or_else(String::new, |citation| citation.quote.clone());
    StructuredAnswer::answered(answer, proven)
}

/// A quote for the overlap of a label and a provision.
///
/// `text` is the cleaned document, so a slice of it is a slice of what the model
/// was shown. Returns `None` when the overlap holds no words. Offsets come from
/// arithmetic on two independently produced spans, so they are snapped outward to
/// character boundaries rather than trusted: slicing a `str` mid-codepoint panics,
/// and this runs over a corpus with decomposed accents and non-breaking spaces in
/// it.
///
/// # Whitespace is folded, and that is safe
///
/// PDF extraction leaves runs of spaces and hard-wrapped lines inside a single
/// sentence: `"the  Distributor  (on behalf of\n itself and each of its\n
/// affiliates) agrees not to"`. Writing that into a target teaches the model to
/// reproduce one extractor's column layout as if it were part of the contract,
/// and every downstream string comparison then has to tolerate it.
///
/// Folding costs nothing, because [`crate::export`]'s check and the runtime one
/// are the same function: `verify` compares through `comparable`, which folds
/// whitespace on both sides. A folded quote is still exactly as verifiable as the
/// ragged one, and it is what the answer should have said.
fn quote_from(text: &str, start: usize, end: usize, max_chars: usize) -> Option<String> {
    let start = floor_boundary(text, start.min(text.len()));
    let end = ceil_boundary(text, end.min(text.len()));
    if start >= end {
        return None;
    }
    let text = text
        .get(start..end)?
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let text = text.as_str();
    if text.is_empty() {
        return None;
    }

    // Truncation keeps the target verifiable: a prefix of a substring is still a
    // substring, so a shortened quote still passes `verify`. It is cut at
    // whitespace so the citation reads as language rather than as a fragment.
    if text.chars().count() <= max_chars {
        return Some(text.to_string());
    }
    let cut: String = text.chars().take(max_chars).collect();
    let trimmed = match cut.rfind(char::is_whitespace) {
        Some(at) if at > 0 => &cut[..at],
        _ => cut.as_str(),
    };
    let trimmed = trimmed.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn floor_boundary(text: &str, mut index: usize) -> usize {
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_boundary(text: &str, mut index: usize) -> usize {
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

/// The grouping key a split is assigned on.
///
/// Plan §7.7 requires splitting by source document family rather than at random,
/// because near-duplicate contracts leak a test answer into training. CUAD's
/// filenames lead with the filing entity —
/// `ArmstrongFlooringInc_20190401_8-K_EX-10.1_...` — so the segment before the
/// first underscore groups every filing by one company.
///
/// This is a proxy, not a solution. It does not catch two companies filing the
/// same law firm's template, which is the other real near-duplicate source and
/// needs content shingling to find. Recorded on every example so a stricter
/// grouping can be applied later without re-running the pipeline.
fn family_of(title: &str) -> String {
    title
        .split('_')
        .next()
        .unwrap_or(title)
        .trim()
        .to_lowercase()
}

/// Assign a family to a split, deterministically and without a random seed.
///
/// A content hash rather than a counter, so adding contracts to the corpus does
/// not reshuffle the membership of the ones already there — which would quietly
/// move held-out documents into training between two runs and invalidate every
/// comparison across them.
fn split_for(family: &str) -> &'static str {
    let digest = Sha256::digest(family.as_bytes());
    match digest[0] % 10 {
        0 => "test",
        1 => "validation",
        _ => "train",
    }
}

fn coverage_name(mode: CoverageMode) -> &'static str {
    match mode {
        CoverageMode::Focused => "focused",
        CoverageMode::Exhaustive => "exhaustive",
        CoverageMode::InsufficientCoverage => "insufficient_coverage",
    }
}

fn question_for(category: &str, label: &Labelled) -> String {
    if label.question.trim().is_empty() {
        return format!("What does this agreement say about {category}?");
    }
    label.question.clone()
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::{family_of, quote_from, split_for};

    /// The split must not move when the corpus grows.
    #[test]
    fn splits_are_stable_and_content_addressed() {
        let first = split_for("armstrongflooringinc");
        assert_eq!(first, split_for("armstrongflooringinc"));
        assert!(matches!(first, "train" | "validation" | "test"));
    }

    /// Every filing by one entity must land in the same split.
    #[test]
    fn one_entity_is_one_family() {
        let a = family_of("ArmstrongFlooringInc_20190401_8-K_EX-10.1_Intellectual Property.txt");
        let b = family_of("ArmstrongFlooringInc_20200115_10-K_EX-10.9_Supply Agreement.txt");
        assert_eq!(a, b);
        assert_eq!(split_for(&a), split_for(&b));
    }

    /// Extractor column layout must not survive into a target.
    #[test]
    fn quotes_fold_extraction_whitespace() {
        let ragged = "the  Distributor  (on behalf of\n   itself and each of its\n affiliates)";
        let quote = quote_from(ragged, 0, ragged.len(), 400).expect("some text");
        assert_eq!(
            quote,
            "the Distributor (on behalf of itself and each of its affiliates)",
        );
    }

    /// Slicing on arithmetic offsets must not panic mid-codepoint.
    ///
    /// CUAD contracts contain decomposed accents and non-breaking spaces, and the
    /// offsets here come from intersecting two independently produced spans, so
    /// landing inside a multi-byte character is expected rather than exotic.
    #[test]
    fn quotes_snap_to_character_boundaries() {
        let text = "the Parties agree — résumé — as follows";
        let em_dash = text.find('—').expect("present");
        // Deliberately inside the em dash's three bytes.
        let quote = quote_from(text, em_dash + 1, text.len(), 400).expect("some text");
        assert!(
            text.contains(&quote),
            "{quote:?} is not a slice of the source"
        );
    }

    /// A truncated quote must remain a substring, or it stops verifying.
    #[test]
    fn truncation_preserves_containment() {
        let text = "Neither party shall assign this Agreement without the prior written consent";
        let quote = quote_from(text, 0, text.len(), 20).expect("some text");
        assert!(quote.chars().count() <= 20);
        assert!(
            text.contains(&quote),
            "{quote:?} is not a slice of the source"
        );
        assert!(!quote.ends_with(char::is_whitespace));
    }

    /// An overlap that is only whitespace is not a citation.
    #[test]
    fn empty_overlaps_produce_no_quote() {
        assert!(quote_from("a    b", 1, 5, 400).is_none());
        assert!(quote_from("abc", 2, 2, 400).is_none());
        assert!(quote_from("abc", 9, 20, 400).is_none());
    }
}
