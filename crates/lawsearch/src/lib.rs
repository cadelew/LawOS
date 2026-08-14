//! Lexical retrieval over the legal document tree.
//!
//! # Why lexical first
//!
//! Contract questions are unusually often *exact*: a party name, a notice
//! period, a dollar figure, a defined term, a section number, a formula like
//! `prior written consent`. Embeddings are good at paraphrase and mediocre at
//! precisely these, and they cost an encoder on the critical path. BM25 is fast,
//! inspectable, and a required baseline — a semantic retriever that cannot beat
//! it has not earned its latency (plan §8.8).
//!
//! # Why this is hand-written
//!
//! Using a search engine here would mean learning its API rather than
//! information retrieval, and would hide the one property that matters most on
//! this corpus: BM25's `N` is a count of documents, and here the "documents" are
//! the nodes of a single contract. See [`bm25`].
//!
//! `tantivy` is present as a **dev-dependency only**, playing the role llama.cpp
//! played in Unit 4: an independent implementation to diff against. That test
//! found a real divergence on its first run precisely because it shared no code.
//!
//! # Shape
//!
//! ```text
//! LawDocument ──analyze──> terms ──> Index ──┬── bm25::score ──┐
//!                                            └── phrase::phrase ┼─> candidate::fuse
//! LawDocument ──DenseEncoder────────> DenseIndex ───────────────┤
//! LawDocument::by_address / ::definition ─────────────────────┘
//! ```
//!
//! Direct address and defined-term lookup are not reimplemented here.
//! [`lawdoc::LawDocument::by_address`] and [`lawdoc::LawDocument::definition`]
//! already are those maps, and a question naming a section should never touch an
//! index at all.

pub mod analyze;
pub mod bm25;
pub mod candidate;
pub mod index;
pub mod late_interaction;
pub mod phrase;
pub mod semantic;

pub use analyze::{Analysis, AnalyzeOptions, AnalyzeWarning, Term, analyze};
pub use bm25::{Bm25Params, Scored};
pub use candidate::{FusionParams, RetrievalCandidate, TermMatch};
pub use index::{Index, Posting, Revision};
pub use late_interaction::{LateInteractionEncoder, LateInteractionIndex, TokenMatrix};
pub use phrase::PhraseHit;
pub use semantic::{DenseEncoder, DenseIndex, SemanticError, SemanticHit};

use lawdoc::LawDocument;

/// Why a search could not run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SearchError {
    /// The index was built from a different document revision.
    ///
    /// [`lawdoc::NodeId`] is a `Vec` index, so after a recompile the same id
    /// names a different provision. Answering anyway would return real-looking
    /// citations pointing at the wrong clauses, which is worse than an error.
    #[error("index revision {index} does not match document revision {document}")]
    RevisionMismatch {
        /// Revision the index was built from.
        index: Revision,
        /// Revision of the document being queried.
        document: Revision,
    },
    /// Dense index construction or execution failed.
    #[error(transparent)]
    Semantic(#[from] SemanticError),
}

/// Run a lexical query against a document.
///
/// Verifies the index and document agree on revision before doing anything else.
///
/// # Errors
///
/// [`SearchError::RevisionMismatch`] when the index is stale.
pub fn search(
    index: &Index,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    // Before anything else. Every node id below is an index into *this*
    // document's node vector, so a mismatch does not degrade the answer, it
    // silently reassigns every citation to a different provision.
    let document_revision = Revision::of(document);
    if index.revision() != document_revision {
        return Err(SearchError::RevisionMismatch {
            index: index.revision(),
            document: document_revision,
        });
    }

    let analysis = analyze(query, options);

    // Direct lookup first, and without touching the index: a question naming a
    // section or a defined term should never pay for retrieval. Reuses the maps
    // `lawdoc` already derives rather than duplicating them here.
    let direct = direct_matches(document, query, &analysis);

    let phrases = phrase::phrase(index, &analysis);
    let lexical = bm25::score(index, &analysis, options, &Bm25Params::default());

    let mut candidates = candidate::fuse(&direct, &phrases, &lexical, &FusionParams::default());
    attach_term_matches(index, &analysis, options, &mut candidates);
    Ok(candidates)
}

/// Run a one-vector semantic query without lexical scores.
///
/// Direct legal-address and defined-term lookup remains active because it is a
/// deterministic primitive rather than a competing retrieval model.
///
/// # Errors
///
/// Rejects stale documents, incompatible encoder identities, and backend or
/// vector-validation failures.
pub fn search_semantic(
    index: &DenseIndex,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
    encoder: &mut (impl DenseEncoder + ?Sized),
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    let analysis = analyze(query, options);
    let direct = direct_matches(document, query, &analysis);
    let semantic = index.search(document, query, encoder)?;
    Ok(candidate::fuse_hybrid(
        &direct,
        &[],
        &[],
        &semantic,
        &FusionParams::default(),
    ))
}

/// Run BM25, phrase, and one-vector semantic retrieval, fused by rank.
///
/// # Errors
///
/// Rejects stale lexical or dense indexes, incompatible encoder identities,
/// and backend or vector-validation failures.
pub fn search_hybrid(
    lexical_index: &Index,
    dense_index: &DenseIndex,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
    encoder: &mut (impl DenseEncoder + ?Sized),
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    search_hybrid_with_params(
        lexical_index,
        dense_index,
        document,
        query,
        options,
        encoder,
        &FusionParams::default(),
    )
}

/// Run parameterized BM25, phrase, and one-vector semantic rank fusion.
///
/// This is the explicit evaluation boundary for fusion-policy ablations. It
/// preserves the same retrieval and provenance as [`search_hybrid`] while
/// allowing lexical/semantic weights and the consensus bonus to vary.
///
/// # Errors
///
/// Rejects stale lexical or dense indexes, incompatible encoder identities,
/// and backend or vector-validation failures.
#[allow(clippy::too_many_arguments)]
pub fn search_hybrid_with_params(
    lexical_index: &Index,
    dense_index: &DenseIndex,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
    encoder: &mut (impl DenseEncoder + ?Sized),
    params: &FusionParams,
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    let document_revision = Revision::of(document);
    if lexical_index.revision() != document_revision {
        return Err(SearchError::RevisionMismatch {
            index: lexical_index.revision(),
            document: document_revision,
        });
    }

    let analysis = analyze(query, options);
    let direct = direct_matches(document, query, &analysis);
    let phrases = phrase::phrase(lexical_index, &analysis);
    let lexical = bm25::score(lexical_index, &analysis, options, &Bm25Params::default());
    let semantic = dense_index.search(document, query, encoder)?;
    let mut candidates = candidate::fuse_hybrid(&direct, &phrases, &lexical, &semantic, params);
    attach_term_matches(lexical_index, &analysis, options, &mut candidates);
    Ok(candidates)
}

/// Run ColBERT-style late-interaction retrieval without lexical scores.
///
/// # Errors
///
/// Rejects stale documents, incompatible encoder identities, and backend or
/// token-vector validation failures.
pub fn search_late_interaction(
    index: &LateInteractionIndex,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
    encoder: &mut impl LateInteractionEncoder,
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    let analysis = analyze(query, options);
    let direct = direct_matches(document, query, &analysis);
    let semantic = index.search(document, query, encoder)?;
    Ok(candidate::fuse_hybrid(
        &direct,
        &[],
        &[],
        &semantic,
        &FusionParams::default(),
    ))
}

/// Run BM25, phrase, and ColBERT-style retrieval fused by reciprocal rank.
///
/// # Errors
///
/// Rejects stale lexical or late-interaction indexes, incompatible encoder
/// identities, and backend or token-vector validation failures.
pub fn search_hybrid_late_interaction(
    lexical_index: &Index,
    late_index: &LateInteractionIndex,
    document: &LawDocument,
    query: &str,
    options: &AnalyzeOptions,
    encoder: &mut impl LateInteractionEncoder,
) -> Result<Vec<RetrievalCandidate>, SearchError> {
    let document_revision = Revision::of(document);
    if lexical_index.revision() != document_revision {
        return Err(SearchError::RevisionMismatch {
            index: lexical_index.revision(),
            document: document_revision,
        });
    }

    let analysis = analyze(query, options);
    let direct = direct_matches(document, query, &analysis);
    let phrases = phrase::phrase(lexical_index, &analysis);
    let lexical = bm25::score(lexical_index, &analysis, options, &Bm25Params::default());
    let semantic = late_index.search(document, query, encoder)?;
    let mut candidates = candidate::fuse_hybrid(
        &direct,
        &phrases,
        &lexical,
        &semantic,
        &FusionParams::default(),
    );
    attach_term_matches(lexical_index, &analysis, options, &mut candidates);
    Ok(candidates)
}

fn direct_matches(document: &LawDocument, query: &str, analysis: &Analysis) -> Vec<lawdoc::NodeId> {
    let mut direct = Vec::new();
    for term in &analysis.terms {
        if let Some(node) = document.by_address(&term.surface) {
            direct.push(node.id);
        }
    }
    if let Some(node) = document.definition(query.trim()) {
        direct.push(node.id);
    }
    direct.sort_unstable();
    direct.dedup();
    direct
}

/// Record which query terms each candidate actually matched.
///
/// Provenance, not scoring. Unit 8's benchmark has to be able to say which
/// retriever surfaced each piece of evidence and on what basis, or "hybrid
/// retrieval helped" is not a falsifiable claim.
fn attach_term_matches(
    index: &Index,
    analysis: &Analysis,
    options: &AnalyzeOptions,
    candidates: &mut [RetrievalCandidate],
) {
    let mut wanted: Vec<&str> = analysis
        .scoring_terms(options)
        .map(|term| term.folded.as_str())
        .collect();
    wanted.sort_unstable();
    wanted.dedup();

    for candidate in candidates {
        for folded in &wanted {
            if let Some(posting) = index
                .postings(folded)
                .iter()
                .find(|posting| posting.node == candidate.node_id)
            {
                candidate.matched_terms.push(TermMatch {
                    folded: (*folded).to_string(),
                    occurrences: posting.term_frequency(),
                    capitalized: posting.capitalized.iter().any(|&seen| seen),
                });
            }
        }
    }
}
