//! The naive fixed-chunk retriever the pipeline has to beat.
//!
//! Cut the document into overlapping windows of a fixed token count, score them
//! with the same BM25, return the best. No structure, no addresses, no graph.
//! This is what a contract question-answering system looks like when nobody has
//! thought about legal documents, and it is the only comparison that makes
//! "section-first segmentation was worth building" a falsifiable claim rather
//! than an assertion.
//!
//! # Fairness is the whole point
//!
//! The baseline gets the same cleaned bytes, the same tokenizer, the same
//! analyzer, and the same scoring parameters. A baseline denied any of those is
//! not a baseline, it is a straw man, and the resulting number means nothing
//! (plan §14.5).

use lawsearch::analyze::{AnalyzeOptions, analyze};

/// One fixed-size window of the document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Byte range in the cleaned text.
    pub span: (usize, usize),
    /// The window's text.
    pub text: String,
}

/// Chunker configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkOptions {
    /// Terms per window.
    pub size: usize,
    /// Terms shared with the previous window.
    ///
    /// Overlap exists so a provision straddling a boundary is not cut in half by
    /// both windows — the failure that makes naive chunking bad at exactly the
    /// long clauses that matter.
    pub overlap: usize,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            size: 512,
            overlap: 64,
        }
    }
}

/// Cut text into overlapping windows on term boundaries.
///
/// Boundaries land on terms rather than bytes so a window never splits a word,
/// and the byte span is taken from the analyzer's own offsets so it stays exact.
#[must_use]
pub fn chunk(text: &str, options: &ChunkOptions, analyze_options: &AnalyzeOptions) -> Vec<Chunk> {
    let terms = analyze(text, analyze_options).terms;
    if terms.is_empty() {
        return Vec::new();
    }
    let size = options.size.max(1);
    let stride = size.saturating_sub(options.overlap).max(1);

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < terms.len() {
        let end = (start + size).min(terms.len());
        let from = terms[start].span.start;
        let to = terms[end - 1].span.end;
        chunks.push(Chunk {
            span: (from, to),
            text: text[from..to].to_string(),
        });
        if end == terms.len() {
            break;
        }
        start += stride;
    }
    chunks
}
