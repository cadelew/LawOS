//! Measuring the retrieval pipeline against a labelled corpus and a naive
//! baseline.
//!
//! # What this crate refuses to assert
//!
//! Answer quality. The only model available locally is Qwen3-0.6B, and a suite
//! that asserted its answers were good would be measuring a 0.6B model's mood.
//! Every automated assertion here is mechanical — labels are placed correctly,
//! the baseline and the pipeline see the same bytes, recall is reported per
//! category, an absence question is never answered from a targeted search.
//! Quality is *reported* and read by a human.
//!
//! # The comparison
//!
//! ```text
//! same cleaned bytes ──┬── fixed 512-token chunks ──> BM25 ──> spans
//!                      └── section-first + graph    ──> package ──> spans
//! ```
//!
//! Both are scored on complete-evidence recall against CUAD's lawyer-marked
//! spans, and on prefill tokens. Winning on recall while spending more prefill is
//! not winning: the architecture's claim is that structure buys *both*.

pub mod baseline;
pub mod corpus;
pub mod metrics;
pub mod quality;

pub use baseline::{Chunk, ChunkOptions, chunk};
pub use corpus::{Corpus, CorpusError, LabelledDocument, Span};
pub use metrics::{CategoryScore, Report, is_covered};

use std::time::Duration;

/// Where the time went for one question.
///
/// Stages are reported separately because a single end-to-end number cannot
/// support any claim about *why* something is fast (plan §8.6). Retrieval that
/// halves prefill but doubles routing has not helped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Classifying the question.
    pub route: Duration,
    /// Finding candidate provisions.
    pub retrieval: Duration,
    /// Following the graph.
    pub expansion: Duration,
    /// Assembling and measuring the package.
    pub compilation: Duration,
}

impl StageTimings {
    /// Time to first authoritative evidence: everything before the model.
    #[must_use]
    pub fn time_to_first_evidence(&self) -> Duration {
        self.route + self.retrieval + self.expansion + self.compilation
    }
}

/// The cache state a measurement was taken under.
///
/// Recorded per run because a warm cache the baseline never received is the
/// easiest way to produce a speedup that does not exist (plan §16.6). A number
/// without this field attached is not comparable to anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheState {
    /// Indexes built for this run, nothing reused.
    Cold,
    /// Indexes reused from a previous question on the same document.
    Warm,
}
