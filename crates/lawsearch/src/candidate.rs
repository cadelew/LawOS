//! Candidates, provenance, and fusion.
//!
//! Direct address lookup, phrase search, and BM25 return scores on three
//! unrelated scales, so they are combined by *rank* rather than by value —
//! reciprocal-rank fusion (plan §8.10):
//!
//! ```text
//! fused(node) = sum over retrievers of weight(retriever) / (constant + rank(node))
//! ```
//!
//! Every candidate keeps the provenance of how it was found. That is not
//! bookkeeping: Unit 8's benchmark has to be able to say which retriever
//! surfaced each piece of evidence, or "hybrid retrieval helped" is an
//! unfalsifiable claim.

use std::collections::BTreeMap;

use lawdoc::NodeId;

use crate::bm25::Scored;
use crate::phrase::PhraseHit;
use crate::semantic::SemanticHit;

/// One query term's contribution to a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermMatch {
    /// The folded term.
    pub folded: String,
    /// How many times it occurs in the node.
    pub occurrences: u32,
    /// Whether any occurrence was capitalized.
    ///
    /// A capitalized match on a capitalized query term is much stronger evidence
    /// than a lowercase one: it is probably the defined term rather than the
    /// ordinary English word.
    pub capitalized: bool,
}

/// Why a node is a candidate, and how strongly.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalCandidate {
    /// The node.
    pub node_id: NodeId,
    /// The query named this node's address or defined term outright.
    pub direct_match: bool,
    /// Best phrase score, when phrase search contributed.
    pub phrase_score: Option<f32>,
    /// Rank in the BM25 result list, from zero.
    pub bm25_rank: Option<u32>,
    /// Rank in the one-vector semantic result list, from zero.
    pub semantic_rank: Option<u32>,
    /// Cosine similarity reported by the semantic retriever.
    ///
    /// This is provenance rather than a fusion weight. Dense similarity and
    /// BM25 scores are not calibrated to the same scale, so fusion uses the
    /// rank and preserves the raw value only for analysis.
    pub semantic_score: Option<f32>,
    /// Combined score. Comparable only against other candidates for this query.
    pub fused_score: f32,
    /// Per-term detail, sorted by folded term.
    pub matched_terms: Vec<TermMatch>,
}

/// Fusion tuning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusionParams {
    /// The `k` in `1 / (k + rank)`. Damps the influence of top ranks.
    pub rrf_constant: f32,
    /// Multiplier applied to phrase and BM25 reciprocal-rank contributions.
    pub lexical_weight: f32,
    /// Multiplier applied to semantic reciprocal-rank contributions.
    pub semantic_weight: f32,
    /// Added when the query named the node directly.
    pub direct_bonus: f32,
    /// Added when more than one retriever found the node independently.
    pub consensus_bonus: f32,
}

impl Default for FusionParams {
    fn default() -> Self {
        Self {
            rrf_constant: 60.0,
            lexical_weight: 1.0,
            semantic_weight: 1.0,
            direct_bonus: 1.0,
            consensus_bonus: 0.1,
        }
    }
}

/// Combine retriever outputs into one ranked candidate list.
///
/// Deterministic for a pinned index and query: accumulation runs in node order
/// through a [`BTreeMap`], and ties break by ascending node.
#[must_use]
pub fn fuse(
    direct: &[NodeId],
    phrases: &[PhraseHit],
    lexical: &[Scored],
    params: &FusionParams,
) -> Vec<RetrievalCandidate> {
    fuse_hybrid(direct, phrases, lexical, &[], params)
}

/// Combine direct, phrase, lexical, and one-vector semantic results.
///
/// The semantic contribution uses reciprocal rank exactly like BM25. Raw
/// cosine similarity remains attached to the candidate for provenance but is
/// never added to a lexical score whose scale has unrelated meaning.
#[must_use]
pub fn fuse_hybrid(
    direct: &[NodeId],
    phrases: &[PhraseHit],
    lexical: &[Scored],
    semantic: &[SemanticHit],
    params: &FusionParams,
) -> Vec<RetrievalCandidate> {
    let mut candidates: BTreeMap<NodeId, RetrievalCandidate> = BTreeMap::new();

    // A named section or defined term is not a guess, so it does not go through
    // rank fusion at all — it gets a flat bonus that outweighs any ranked hit.
    for &node in direct {
        let candidate = entry(&mut candidates, node);
        candidate.direct_match = true;
        candidate.fused_score += params.direct_bonus;
    }

    // Phrase hits are ranked by count: more occurrences of an exact phrase is
    // stronger evidence than one.
    let mut counts: BTreeMap<NodeId, u32> = BTreeMap::new();
    for hit in phrases {
        *counts.entry(hit.node).or_insert(0) += 1;
    }
    let mut by_count: Vec<(NodeId, u32)> = counts.into_iter().collect();
    by_count.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (rank, (node, count)) in by_count.into_iter().enumerate() {
        let contribution = params.lexical_weight * reciprocal(params.rrf_constant, rank);
        let candidate = entry(&mut candidates, node);
        candidate.phrase_score = Some(count as f32);
        candidate.fused_score += contribution;
    }

    for (rank, scored) in lexical.iter().enumerate() {
        let contribution = params.lexical_weight * reciprocal(params.rrf_constant, rank);
        let candidate = entry(&mut candidates, scored.node);
        candidate.bm25_rank = Some(u32::try_from(rank).unwrap_or(u32::MAX));
        candidate.fused_score += contribution;
    }

    for (rank, scored) in semantic.iter().enumerate() {
        let contribution = params.semantic_weight * reciprocal(params.rrf_constant, rank);
        let candidate = entry(&mut candidates, scored.node);
        candidate.semantic_rank = Some(u32::try_from(rank).unwrap_or(u32::MAX));
        candidate.semantic_score = Some(scored.score);
        candidate.fused_score += contribution;
    }

    // Agreement between independent retrievers is worth more than either alone.
    for candidate in candidates.values_mut() {
        let retrievers = u8::from(candidate.direct_match)
            + u8::from(candidate.phrase_score.is_some())
            + u8::from(candidate.bm25_rank.is_some())
            + u8::from(candidate.semantic_rank.is_some());
        if retrievers > 1 {
            candidate.fused_score += params.consensus_bonus * f32::from(retrievers - 1);
        }
    }

    let mut out: Vec<RetrievalCandidate> = candidates.into_values().collect();
    out.sort_by(|a, b| {
        b.fused_score
            .total_cmp(&a.fused_score)
            .then(a.node_id.cmp(&b.node_id))
    });
    out
}

/// The candidate for `node`, created empty if this is its first retriever.
fn entry(
    candidates: &mut BTreeMap<NodeId, RetrievalCandidate>,
    node: NodeId,
) -> &mut RetrievalCandidate {
    candidates
        .entry(node)
        .or_insert_with(|| RetrievalCandidate {
            node_id: node,
            direct_match: false,
            phrase_score: None,
            bm25_rank: None,
            semantic_rank: None,
            semantic_score: None,
            fused_score: 0.0,
            matched_terms: Vec::new(),
        })
}

/// The reciprocal-rank contribution of a zero-based rank.
fn reciprocal(constant: f32, rank: usize) -> f32 {
    let rank = u32::try_from(rank).unwrap_or(u32::MAX);
    1.0 / (constant + rank as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retriever_weights_change_rank_without_discarding_provenance() {
        let lexical = [
            Scored {
                node: NodeId(0),
                score: 2.0,
            },
            Scored {
                node: NodeId(1),
                score: 1.0,
            },
        ];
        let semantic = [
            SemanticHit {
                node: NodeId(1),
                score: 0.9,
            },
            SemanticHit {
                node: NodeId(0),
                score: 0.8,
            },
        ];
        let semantic_heavy = FusionParams {
            lexical_weight: 0.25,
            semantic_weight: 1.0,
            consensus_bonus: 0.0,
            ..FusionParams::default()
        };
        let candidates = fuse_hybrid(&[], &[], &lexical, &semantic, &semantic_heavy);

        assert_eq!(candidates[0].node_id, NodeId(1));
        assert_eq!(candidates[0].bm25_rank, Some(1));
        assert_eq!(candidates[0].semantic_rank, Some(0));

        let lexical_heavy = FusionParams {
            lexical_weight: 1.0,
            semantic_weight: 0.25,
            ..semantic_heavy
        };
        let candidates = fuse_hybrid(&[], &[], &lexical, &semantic, &lexical_heavy);
        assert_eq!(candidates[0].node_id, NodeId(0));
    }
}
