//! Deterministic final-answer scoring for a frozen legal evaluation suite.
//!
//! This module deliberately does not use an LLM judge. Primary tournament
//! decisions must be reproducible from human-adjudicated assertions, exact raw
//! source spans, and the production citation verifier. A model judge may be
//! reported as a secondary diagnostic, but it cannot move the winner.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use lawos_protocol::{AnswerResult, AnswerStatus, CitationVerdict, GenerationFinishReason};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use unicode_normalization::UnicodeNormalization as _;
use unicode_segmentation::UnicodeSegmentation as _;

/// Current on-disk quality-suite schema.
pub const QUALITY_SUITE_SCHEMA_VERSION: u16 = 1;

/// A complete immutable evaluation suite.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QualitySuite {
    /// Schema version, currently [`QUALITY_SUITE_SCHEMA_VERSION`].
    pub schema_version: u16,
    /// Stable human-readable suite revision, such as `lawos-contract-qa-v1`.
    pub suite_id: String,
    /// Provenance and annotation policy for audit and reproduction.
    pub provenance: SuiteProvenance,
    /// Cases in stable order. Execution may randomize them with a recorded seed.
    pub cases: Vec<QualityCase>,
}

/// How the suite was created and adjudicated.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SuiteProvenance {
    /// Dataset or collection from which the documents came.
    pub source: String,
    /// License or usage note for the source material.
    pub license: String,
    /// Versioned annotation instructions.
    pub annotation_protocol: String,
    /// Number of independent annotators per scored case.
    pub annotators_per_case: u16,
    /// How disagreements were settled.
    pub adjudication: String,
}

/// A split that prevents prompt and system tuning on the final test set.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationSplit {
    /// Safe for harness development and debugging.
    Development,
    /// Safe for prompt, budget, and generation-setting selection.
    Validation,
    /// Read only for preregistered final tournament runs.
    Test,
}

/// One contract question and its human-adjudicated objective expectations.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QualityCase {
    /// Stable case identity.
    pub id: String,
    /// Development, validation, or held-out test membership.
    pub split: EvaluationSplit,
    /// Source document path, relative to the suite file when not absolute.
    pub source_path: PathBuf,
    /// SHA-256 of the exact source bytes.
    pub source_sha256: String,
    /// User question sent through the production prompt path.
    pub question: String,
    /// Expected evidence-grounded status.
    pub expected_status: AnswerStatus,
    /// Raw byte ranges accepted as authoritative support.
    #[serde(default)]
    pub gold_spans: Vec<GoldSpan>,
    /// Atomic, deterministic requirements for the user-facing answer text.
    #[serde(default)]
    pub assertions: Vec<AnswerAssertion>,
    /// Diagnostic categories such as `number`, `negation`, or `cross_reference`.
    #[serde(default)]
    pub tags: BTreeSet<String>,
}

/// One half-open raw byte range in the source document.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GoldSpan {
    /// Inclusive starting byte.
    pub start: usize,
    /// Exclusive ending byte.
    pub end: usize,
}

/// The legal failure class an assertion targets.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionKind {
    /// General exact claim or phrase preservation.
    ExactText,
    /// Currency, percentage, date, duration, threshold, or other number.
    Number,
    /// Polarity, exception, prohibition, or another negation-sensitive claim.
    Negation,
}

/// Which verified output text an assertion may inspect.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionScope {
    /// Human-adjudicated claim text must appear in the user-facing answer.
    #[default]
    Answer,
    /// Provisional source anchors may also appear in a supported citation quote.
    AnswerOrCitations,
}

/// A human-adjudicated atomic expectation.
///
/// At least one `accepted` phrase must occur and no `forbidden` phrase may
/// occur after NFKC, case, whitespace, and common-dash normalization. Phrases
/// should include enough context to avoid ambiguous matches; for example,
/// `"30 days"`, not merely `"30"`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerAssertion {
    /// Stable identity within the case.
    pub id: String,
    /// Failure class used for slice reporting.
    pub kind: AssertionKind,
    /// Answer-only for gold labels; silver source anchors may include citations.
    #[serde(default)]
    pub scope: AssertionScope,
    /// Semantically equivalent phrases, any one of which earns the assertion.
    pub accepted: Vec<String>,
    /// Known contradictory or distractor phrases, none of which may occur.
    #[serde(default)]
    pub forbidden: Vec<String>,
}

/// Objective scores for one completed or failed production request.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CaseScore {
    /// A verified answer reached the client.
    pub completed: bool,
    /// Generation ended normally instead of at the output limit.
    pub ended_normally: bool,
    /// Fraction of adjudicated spans delivered in the evidence event.
    pub retrieval_recall: Option<f64>,
    /// Fraction of delivered evidence spans overlapping adjudicated support.
    pub retrieval_precision: Option<f64>,
    /// Output status matched the adjudicated status.
    pub status_correct: bool,
    /// Fraction of emitted citations accepted by the production verifier.
    pub citation_support: f64,
    /// Fraction of supported cited spans that overlap adjudicated support.
    pub citation_precision: f64,
    /// Fraction of adjudicated support spans covered by supported citations.
    pub citation_recall: f64,
    /// Fraction of all atomic answer assertions satisfied.
    pub assertion_accuracy: f64,
    /// Exact-number assertion accuracy, absent when the case has none.
    pub number_accuracy: Option<f64>,
    /// Negation assertion accuracy, absent when the case has none.
    pub negation_accuracy: Option<f64>,
    /// Transparent equal-weight quality summary; hard gates remain separate.
    pub quality_score: f64,
    /// Assertion IDs that failed, for error analysis.
    pub failed_assertions: Vec<String>,
}

/// A loaded suite plus the digest used to freeze it.
#[derive(Debug)]
pub struct VerifiedSuite {
    /// Parsed suite.
    pub suite: QualitySuite,
    /// SHA-256 of the exact serialized suite file.
    pub sha256: String,
    /// Directory against which relative source paths resolve.
    pub root: PathBuf,
}

/// Suite loading or integrity failure.
#[derive(Debug, thiserror::Error)]
pub enum QualityError {
    /// Reading the suite or one of its sources failed.
    #[error("reading {path}: {source}")]
    Read {
        /// File that could not be read.
        path: String,
        /// Underlying I/O failure.
        source: std::io::Error,
    },
    /// The suite JSON did not match the strict schema.
    #[error("parsing quality suite: {0}")]
    Parse(#[from] serde_json::Error),
    /// An unsupported schema was supplied.
    #[error("unsupported quality suite schema {0}; expected {QUALITY_SUITE_SCHEMA_VERSION}")]
    UnsupportedSchema(u16),
    /// A case ID occurred more than once.
    #[error("duplicate quality case id {0}")]
    DuplicateCase(String),
    /// A source did not match its frozen digest.
    #[error("source digest mismatch for {case_id}: expected {expected}, found {actual}")]
    SourceDigest {
        /// Case whose source changed.
        case_id: String,
        /// Frozen digest.
        expected: String,
        /// Digest computed now.
        actual: String,
    },
    /// A case or assertion was structurally invalid.
    #[error("invalid quality case {case_id}: {message}")]
    InvalidCase {
        /// Offending case.
        case_id: String,
        /// Stable diagnostic.
        message: String,
    },
}

impl VerifiedSuite {
    /// Load a suite and verify every source digest and structural invariant.
    ///
    /// # Errors
    ///
    /// Returns [`QualityError`] for I/O, schema, duplicate, annotation, or
    /// content-integrity failures.
    pub fn load(path: &Path) -> Result<Self, QualityError> {
        let bytes = fs::read(path).map_err(|source| QualityError::Read {
            path: path.display().to_string(),
            source,
        })?;
        let sha256 = digest(&bytes);
        let suite: QualitySuite = serde_json::from_slice(&bytes)?;
        if suite.schema_version != QUALITY_SUITE_SCHEMA_VERSION {
            return Err(QualityError::UnsupportedSchema(suite.schema_version));
        }
        let root = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        validate_suite(&suite, &root)?;
        Ok(Self {
            suite,
            sha256,
            root,
        })
    }

    /// Resolve a case's source path against the suite directory.
    #[must_use]
    pub fn source_path(&self, case: &QualityCase) -> PathBuf {
        if case.source_path.is_absolute() {
            case.source_path.clone()
        } else {
            self.root.join(&case.source_path)
        }
    }
}

/// Score one production answer without any stochastic judge.
#[must_use]
pub fn score(
    case: &QualityCase,
    result: Option<&AnswerResult>,
    retrieved_spans: &[(usize, usize)],
) -> CaseScore {
    score_inner(case, result, retrieved_spans, None)
}

/// Score one production answer and resolve verified quotes to exact raw bytes.
///
/// The production citation locator identifies the containing evidence node.
/// Tournament precision is stricter: when the verified quote can be mapped into
/// the frozen source, only the quoted bytes receive credit. If cleaning prevents
/// that mapping, the containing node remains the conservative fallback.
#[must_use]
pub fn score_with_source(
    case: &QualityCase,
    result: Option<&AnswerResult>,
    retrieved_spans: &[(usize, usize)],
    source: &str,
) -> CaseScore {
    score_inner(case, result, retrieved_spans, Some(source))
}

fn score_inner(
    case: &QualityCase,
    result: Option<&AnswerResult>,
    retrieved_spans: &[(usize, usize)],
    source_text: Option<&str>,
) -> CaseScore {
    let gold: Vec<(usize, usize)> = case
        .gold_spans
        .iter()
        .map(|span| (span.start, span.end))
        .collect();
    let retrieval_recall = (!gold.is_empty()).then(|| byte_span_metrics(retrieved_spans, &gold).1);
    let retrieval_precision =
        (!gold.is_empty()).then(|| byte_span_metrics(retrieved_spans, &gold).0);
    let Some(result) = result else {
        return CaseScore {
            retrieval_recall,
            retrieval_precision,
            ..CaseScore::default()
        };
    };
    let status_correct = result.answer.status == case.expected_status;
    let ended_normally = result.finish_reason == GenerationFinishReason::EndOfGeneration;
    let citations = &result.verification;
    let supported = citations
        .iter()
        .filter(|item| item.verdict.is_supported())
        .count();
    let citation_support = ratio(supported, citations.len(), citations.is_empty());

    let predicted: Vec<(usize, usize)> = citations
        .iter()
        .filter(|item| matches!(item.verdict, CitationVerdict::Supported { .. }))
        .filter_map(|item| item.source.as_ref().map(|source| (item, source)))
        .flat_map(|(verification, citation_source)| {
            source_text.map_or_else(
                || vec![(citation_source.raw_start, citation_source.raw_end)],
                |source_text| {
                    exact_quote_ranges(
                        source_text,
                        citation_source.raw_start,
                        citation_source.raw_end,
                        &verification.citation.quote,
                    )
                },
            )
        })
        .collect();
    let (citation_precision, citation_recall) = span_hit_metrics(&predicted, &gold);

    let assertion_scores = score_assertions(case, result, status_correct);
    let assertion_accuracy = assertion_scores.accuracy;
    let number_accuracy = assertion_scores.number;
    let negation_accuracy = assertion_scores.negation;
    let failed_assertions = assertion_scores.failed;
    let completed = true;
    let quality_score = [
        f64::from(status_correct),
        citation_support,
        citation_precision,
        citation_recall,
        assertion_accuracy,
    ]
    .iter()
    .sum::<f64>()
        / 5.0;

    CaseScore {
        completed,
        ended_normally,
        retrieval_recall,
        retrieval_precision,
        status_correct,
        citation_support,
        citation_precision,
        citation_recall,
        assertion_accuracy,
        number_accuracy,
        negation_accuracy,
        quality_score,
        failed_assertions,
    }
}

struct AssertionScores {
    accuracy: f64,
    number: Option<f64>,
    negation: Option<f64>,
    failed: Vec<String>,
}

fn score_assertions(
    case: &QualityCase,
    result: &AnswerResult,
    status_correct: bool,
) -> AssertionScores {
    let text = result.answer.answer.as_deref().unwrap_or_default();
    let supported_quotes = result
        .verification
        .iter()
        .filter(|item| item.verdict.is_supported())
        .map(|item| item.citation.quote.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let answer_or_citations = format!("{text}\n{supported_quotes}");
    let assertions: Vec<(&AnswerAssertion, bool)> = case
        .assertions
        .iter()
        .map(|assertion| {
            let searchable = match assertion.scope {
                AssertionScope::Answer => text,
                AssertionScope::AnswerOrCitations => &answer_or_citations,
            };
            (assertion, assertion_passes(assertion, searchable))
        })
        .collect();
    let passed = assertions.iter().filter(|(_, passed)| *passed).count();
    let accuracy = if assertions.is_empty() {
        f64::from(status_correct)
    } else {
        ratio(passed, assertions.len(), false)
    };
    let number = accuracy_for(&assertions, AssertionKind::Number);
    let negation = accuracy_for(&assertions, AssertionKind::Negation);
    let failed = assertions
        .iter()
        .filter(|(_, passed)| !passed)
        .map(|(assertion, _)| assertion.id.clone())
        .collect();
    AssertionScores {
        accuracy,
        number,
        negation,
        failed,
    }
}

fn exact_quote_ranges(
    source: &str,
    raw_start: usize,
    raw_end: usize,
    quote: &str,
) -> Vec<(usize, usize)> {
    let Some(node) = source.get(raw_start..raw_end) else {
        return vec![(raw_start, raw_end)];
    };
    let ranges = comparable_ranges(node, quote);
    if ranges.is_empty() {
        vec![(raw_start, raw_end)]
    } else {
        ranges
            .into_iter()
            .map(|(start, end)| (raw_start + start, raw_start + end))
            .collect()
    }
}

/// Locate every whitespace-folded NFC quote match while retaining raw bytes.
fn comparable_ranges(source: &str, quote: &str) -> Vec<(usize, usize)> {
    let needle = comparable(quote);
    if needle.is_empty() {
        return Vec::new();
    }
    let (haystack, byte_map) = comparable_with_byte_map(source);
    haystack
        .match_indices(&needle)
        .filter_map(|(start, matched)| {
            let end = start + matched.len();
            Some((byte_map.get(start)?.0, byte_map.get(end.checked_sub(1)?)?.1))
        })
        .collect()
}

fn comparable_with_byte_map(source: &str) -> (String, Vec<(usize, usize)>) {
    let mut comparable = String::new();
    let mut byte_map = Vec::new();
    let mut pending_whitespace: Option<(usize, usize)> = None;

    for (start, grapheme) in source.grapheme_indices(true) {
        let end = start + grapheme.len();
        if grapheme.chars().all(char::is_whitespace) {
            pending_whitespace =
                Some(pending_whitespace.map_or((start, end), |(first, _)| (first, end)));
            continue;
        }
        if !comparable.is_empty()
            && let Some(span) = pending_whitespace.take()
        {
            comparable.push(' ');
            byte_map.push(span);
        } else {
            pending_whitespace = None;
        }
        let normalized: String = grapheme.nfc().collect();
        comparable.push_str(&normalized);
        byte_map.extend(std::iter::repeat_n((start, end), normalized.len()));
    }
    (comparable, byte_map)
}

fn comparable(text: &str) -> String {
    text.nfc()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn validate_suite(suite: &QualitySuite, root: &Path) -> Result<(), QualityError> {
    let mut ids = BTreeSet::new();
    for case in &suite.cases {
        if case.id.trim().is_empty() || !ids.insert(case.id.clone()) {
            return if case.id.trim().is_empty() {
                Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: "case id is empty".to_owned(),
                })
            } else {
                Err(QualityError::DuplicateCase(case.id.clone()))
            };
        }
        if case.question.trim().is_empty() {
            return Err(QualityError::InvalidCase {
                case_id: case.id.clone(),
                message: "question is empty".to_owned(),
            });
        }
        if case.expected_status == AnswerStatus::Answered && case.gold_spans.is_empty() {
            return Err(QualityError::InvalidCase {
                case_id: case.id.clone(),
                message: "answered case has no gold support spans".to_owned(),
            });
        }
        let mut span_coordinates = BTreeSet::new();
        for span in &case.gold_spans {
            if span.start >= span.end {
                return Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: format!("invalid gold span {}..{}", span.start, span.end),
                });
            }
            if !span_coordinates.insert((span.start, span.end)) {
                return Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: format!("duplicate gold span {}..{}", span.start, span.end),
                });
            }
        }
        let mut assertion_ids = BTreeSet::new();
        for assertion in &case.assertions {
            if assertion.id.trim().is_empty()
                || !assertion_ids.insert(assertion.id.clone())
                || assertion.accepted.is_empty()
                || assertion
                    .accepted
                    .iter()
                    .any(|phrase| phrase.trim().is_empty())
                || assertion
                    .forbidden
                    .iter()
                    .any(|phrase| phrase.trim().is_empty())
            {
                return Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: "assertion ids must be unique and phrases must be nonempty".to_owned(),
                });
            }
        }
        let source_path = if case.source_path.is_absolute() {
            case.source_path.clone()
        } else {
            root.join(&case.source_path)
        };
        let bytes = fs::read(&source_path).map_err(|source| QualityError::Read {
            path: source_path.display().to_string(),
            source,
        })?;
        let actual = digest(&bytes);
        if actual != strip_sha256_prefix(&case.source_sha256) {
            return Err(QualityError::SourceDigest {
                case_id: case.id.clone(),
                expected: case.source_sha256.clone(),
                actual,
            });
        }
        for span in &case.gold_spans {
            let Some(excerpt) = bytes.get(span.start..span.end) else {
                return Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: format!(
                        "gold span {}..{} exceeds source bytes",
                        span.start, span.end
                    ),
                });
            };
            if std::str::from_utf8(excerpt).map_or(true, |text| text.trim().is_empty()) {
                return Err(QualityError::InvalidCase {
                    case_id: case.id.clone(),
                    message: format!(
                        "gold span {}..{} is not visible UTF-8 source text",
                        span.start, span.end
                    ),
                });
            }
        }
    }
    Ok(())
}

fn assertion_passes(assertion: &AnswerAssertion, text: &str) -> bool {
    let text = normalize(text);
    assertion
        .accepted
        .iter()
        .map(|phrase| normalize(phrase))
        .any(|phrase| phrase_occurs(&text, &phrase))
        && !assertion
            .forbidden
            .iter()
            .map(|phrase| normalize(phrase))
            .any(|phrase| phrase_occurs(&text, &phrase))
}

fn phrase_occurs(text: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    text.match_indices(phrase).any(|(start, matched)| {
        let end = start + matched.len();
        let left_ok = !phrase.starts_with(char::is_alphanumeric)
            || text[..start]
                .chars()
                .next_back()
                .is_none_or(|character| !character.is_alphanumeric());
        let right_ok = !phrase.ends_with(char::is_alphanumeric)
            || text[end..]
                .chars()
                .next()
                .is_none_or(|character| !character.is_alphanumeric());
        left_ok && right_ok
    })
}

fn normalize(text: &str) -> String {
    text.nfkc()
        .flat_map(char::to_lowercase)
        .map(|character| match character {
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            other => other,
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn accuracy_for(assertions: &[(&AnswerAssertion, bool)], kind: AssertionKind) -> Option<f64> {
    let selected: Vec<bool> = assertions
        .iter()
        .filter(|(assertion, _)| assertion.kind == kind)
        .map(|(_, passed)| *passed)
        .collect();
    (!selected.is_empty()).then(|| {
        let passed = selected.iter().filter(|passed| **passed).count();
        ratio(passed, selected.len(), false)
    })
}

fn ratio(numerator: usize, denominator: usize, empty_is_one: bool) -> f64 {
    if denominator == 0 {
        return f64::from(empty_is_one);
    }
    let numerator = u32::try_from(numerator).unwrap_or(u32::MAX);
    let denominator = u32::try_from(denominator).unwrap_or(u32::MAX);
    f64::from(numerator) / f64::from(denominator)
}

fn byte_span_metrics(predicted: &[(usize, usize)], gold: &[(usize, usize)]) -> (f64, f64) {
    let predicted = union_ranges(predicted);
    let gold = union_ranges(gold);
    let predicted_bytes = predicted.iter().map(|(start, end)| end - start).sum();
    let gold_bytes = gold.iter().map(|(start, end)| end - start).sum();
    let mut intersection_bytes = 0usize;
    let (mut predicted_index, mut gold_index) = (0usize, 0usize);
    while predicted_index < predicted.len() && gold_index < gold.len() {
        let predicted_span = predicted[predicted_index];
        let gold_span = gold[gold_index];
        intersection_bytes += predicted_span
            .1
            .min(gold_span.1)
            .saturating_sub(predicted_span.0.max(gold_span.0));
        if predicted_span.1 <= gold_span.1 {
            predicted_index += 1;
        } else {
            gold_index += 1;
        }
    }
    (
        ratio(
            intersection_bytes,
            predicted_bytes,
            predicted_bytes == 0 && gold_bytes == 0,
        ),
        ratio(
            intersection_bytes,
            gold_bytes,
            predicted_bytes == 0 && gold_bytes == 0,
        ),
    )
}

fn span_hit_metrics(predicted: &[(usize, usize)], gold: &[(usize, usize)]) -> (f64, f64) {
    let overlaps = |left: &(usize, usize), right: &(usize, usize)| {
        left.0 < left.1 && right.0 < right.1 && left.0 < right.1 && right.0 < left.1
    };
    let predicted_hits = predicted
        .iter()
        .filter(|candidate| gold.iter().any(|target| overlaps(candidate, target)))
        .count();
    let gold_hits = gold
        .iter()
        .filter(|target| {
            predicted
                .iter()
                .any(|candidate| overlaps(candidate, target))
        })
        .count();
    (
        ratio(
            predicted_hits,
            predicted.len(),
            predicted.is_empty() && gold.is_empty(),
        ),
        ratio(
            gold_hits,
            gold.len(),
            predicted.is_empty() && gold.is_empty(),
        ),
    )
}

fn union_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut ranges: Vec<_> = ranges
        .iter()
        .copied()
        .filter(|(start, end)| start < end)
        .collect();
    ranges.sort_unstable();
    let mut union: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = union.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            union.push((start, end));
        }
    }
    union
}

fn strip_sha256_prefix(value: &str) -> &str {
    value.strip_prefix("sha256:").unwrap_or(value)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use lawos_protocol::{
        AnswerResult, AnswerStatus, Citation, CitationSource, CitationVerdict,
        CitationVerification, DocumentId, GenerationFinishReason, StructuredAnswer,
    };

    use super::{
        AnswerAssertion, AssertionKind, AssertionScope, EvaluationSplit, GoldSpan, QualityCase,
        comparable_ranges, score, score_with_source,
    };

    fn case() -> QualityCase {
        QualityCase {
            id: "assignment-negation-number".to_owned(),
            split: EvaluationSplit::Test,
            source_path: "contract.txt".into(),
            source_sha256: "unused".to_owned(),
            question: "May the party assign without consent?".to_owned(),
            expected_status: AnswerStatus::Answered,
            gold_spans: vec![GoldSpan { start: 10, end: 40 }],
            assertions: vec![
                AnswerAssertion {
                    id: "negation".to_owned(),
                    kind: AssertionKind::Negation,
                    scope: AssertionScope::Answer,
                    accepted: vec!["may not assign".to_owned()],
                    forbidden: vec!["may assign without consent".to_owned()],
                },
                AnswerAssertion {
                    id: "notice".to_owned(),
                    kind: AssertionKind::Number,
                    scope: AssertionScope::Answer,
                    accepted: vec!["30 days".to_owned()],
                    forbidden: vec!["60 days".to_owned()],
                },
            ],
            tags: BTreeSet::new(),
        }
    }

    fn result(answer: &str, quote: &str) -> AnswerResult {
        let citation = Citation {
            section: "§ 4.2".to_owned(),
            quote: quote.to_owned(),
        };
        AnswerResult {
            answer: StructuredAnswer {
                status: AnswerStatus::Answered,
                answer: Some(answer.to_owned()),
                citations: vec![citation.clone()],
            },
            verification: vec![CitationVerification {
                citation,
                verdict: CitationVerdict::Supported { evidence_index: 0 },
                source: Some(CitationSource {
                    document_id: DocumentId("sha256:document".to_owned()),
                    node_id: "node".to_owned(),
                    span_id: "span".to_owned(),
                    raw_start: 10,
                    raw_end: 40,
                    page: None,
                    pdf_rect: None,
                }),
            }],
            finish_reason: GenerationFinishReason::EndOfGeneration,
        }
    }

    #[test]
    fn exact_numbers_negation_and_gold_spans_all_score() {
        let result = result(
            "The party may not assign and must give 30 days notice.",
            "may not assign without prior consent",
        );
        let score = score(&case(), Some(&result), &[(10, 40)]);
        assert!(score.status_correct);
        assert!((score.citation_support - 1.0).abs() < f64::EPSILON);
        assert!((score.citation_precision - 1.0).abs() < f64::EPSILON);
        assert!((score.citation_recall - 1.0).abs() < f64::EPSILON);
        assert!(
            score
                .retrieval_recall
                .is_some_and(|value| (value - 1.0).abs() < f64::EPSILON)
        );
        assert_eq!(score.number_accuracy, Some(1.0));
        assert_eq!(score.negation_accuracy, Some(1.0));
        assert!((score.quality_score - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn plausible_number_and_negation_errors_are_not_smoothed_away() {
        let result = result(
            "The party may assign without consent after 60 days.",
            "may not assign without prior consent",
        );
        let score = score(&case(), Some(&result), &[(10, 40)]);
        assert_eq!(score.number_accuracy, Some(0.0));
        assert_eq!(score.negation_accuracy, Some(0.0));
        assert_eq!(score.failed_assertions, ["negation", "notice"]);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn rejected_output_scores_zero_instead_of_disappearing() {
        let score = score(&case(), None, &[]);
        assert!(!score.completed);
        assert!(score.quality_score.abs() < f64::EPSILON);
        assert_eq!(score.retrieval_recall, Some(0.0));
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn retrieval_is_scored_before_model_success() {
        let result = result(
            "The party may not assign and must give 30 days notice.",
            "may not assign without prior consent",
        );
        let score = score(&case(), Some(&result), &[(100, 150)]);
        assert_eq!(score.retrieval_recall, Some(0.0));
        assert!(score.status_correct);
    }

    #[test]
    fn broad_retrieval_is_not_mistaken_for_precise_retrieval() {
        let result = result(
            "The party may not assign and must give 30 days notice.",
            "may not assign without prior consent",
        );
        let score = score(&case(), Some(&result), &[(0, 100)]);
        assert_eq!(score.retrieval_recall, Some(1.0));
        assert_eq!(score.retrieval_precision, Some(0.3));
    }

    #[test]
    fn verified_quote_precision_uses_exact_raw_bytes_not_the_whole_node() {
        let source = "preamble--may not\nassign without consent--trailer";
        let quote = "may not assign without consent";
        let start = source.find("may not").expect("source phrase");
        let end = source.find("--trailer").expect("source suffix");
        let mut case = case();
        case.gold_spans = vec![GoldSpan { start, end }];
        let mut result = result(
            "The party may not assign and must give 30 days notice.",
            quote,
        );
        let locator = result.verification[0]
            .source
            .as_mut()
            .expect("supported source locator");
        locator.raw_start = 0;
        locator.raw_end = source.len();

        let score = score_with_source(&case, Some(&result), &[(0, source.len())], source);
        assert!((score.citation_precision - 1.0).abs() < f64::EPSILON);
        assert!((score.citation_recall - 1.0).abs() < f64::EPSILON);
        assert!(score.retrieval_precision.is_some_and(|value| value < 1.0));
    }

    #[test]
    fn citation_context_around_a_narrow_gold_value_is_not_false_imprecision() {
        let source = "Effective Date: July 1, 2019\nOther terms follow.";
        let gold_text = "July 1, 2019";
        let start = source.find(gold_text).expect("gold date");
        let mut case = case();
        case.gold_spans = vec![GoldSpan {
            start,
            end: start + gold_text.len(),
        }];
        let mut result = result(
            "July 1, 2019. The party may not assign and must give 30 days notice.",
            "Effective Date: July 1, 2019",
        );
        let locator = result.verification[0]
            .source
            .as_mut()
            .expect("supported source locator");
        locator.raw_start = 0;
        locator.raw_end = source.len();

        let score = score_with_source(&case, Some(&result), &[(0, source.len())], source);
        assert!((score.citation_precision - 1.0).abs() < f64::EPSILON);
        assert!((score.citation_recall - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn quote_locator_preserves_decomposed_unicode_raw_boundaries() {
        let source = "a re\u{301}sume\u{301} ends";
        let start = source.find('r').expect("decomposed word");
        let end = source.find(" ends").expect("suffix");
        assert_eq!(comparable_ranges(source, "résumé"), [(start, end)]);
    }

    #[test]
    fn silver_source_anchor_may_use_only_a_supported_citation() {
        let mut case = case();
        case.assertions = vec![AnswerAssertion {
            id: "source-anchor".to_owned(),
            kind: AssertionKind::ExactText,
            scope: AssertionScope::AnswerOrCitations,
            accepted: vec!["may not assign without prior consent".to_owned()],
            forbidden: Vec::new(),
        }];
        let result = result(
            "Consent is required.",
            "may not assign without prior consent",
        );
        let citation_scoped = score(&case, Some(&result), &[(10, 40)]);
        assert!((citation_scoped.assertion_accuracy - 1.0).abs() < f64::EPSILON);

        case.assertions[0].scope = AssertionScope::Answer;
        let score = score(&case, Some(&result), &[(10, 40)]);
        assert!(score.assertion_accuracy.abs() < f64::EPSILON);
    }

    #[test]
    fn short_polarity_phrases_match_words_not_substrings() {
        let assertion = AnswerAssertion {
            id: "polarity".to_owned(),
            kind: AssertionKind::Negation,
            scope: AssertionScope::Answer,
            accepted: vec!["yes".to_owned()],
            forbidden: vec!["no".to_owned()],
        };
        assert!(super::assertion_passes(
            &assertion,
            "Yes, assignment is not allowed."
        ));
        assert!(!super::assertion_passes(
            &assertion,
            "No, assignment is allowed."
        ));
    }

    #[test]
    fn wrong_answer_on_an_assertion_free_absence_case_gets_no_free_credit() {
        let mut absence = case();
        absence.expected_status = AnswerStatus::NotPresent;
        absence.gold_spans.clear();
        absence.assertions.clear();
        let result = result("Yes.", "may not assign without prior consent");
        let score = score(&absence, Some(&result), &[(10, 40)]);
        assert!(!score.status_correct);
        assert!(score.assertion_accuracy.abs() < f64::EPSILON);
    }
}
