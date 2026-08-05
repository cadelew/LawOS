//! Positional exact-phrase search.
//!
//! Quotations, defined terms, party names, and formulaic language — `prior
//! written consent`, `time is of the essence` — are the queries where a lexical
//! index is not merely competitive with a semantic one but strictly better, and
//! they need positions rather than a bag of words.
//!
//! # Two ways this goes wrong silently
//!
//! **Across nodes.** Term positions restart per node. Intersecting postings
//! without checking that the candidate positions come from the *same* node
//! produces confident matches for phrases that exist nowhere in the document.
//!
//! **Across a stopword gap.** If stopped terms do not consume a position, then
//! `may not assign` and `may assign` have identical position sequences and the
//! phrase search cannot tell them apart. [`crate::analyze`] assigns positions to
//! every term for exactly this reason.

use std::ops::Range;

use lawdoc::NodeId;

use crate::analyze::Analysis;
use crate::index::Index;

/// One occurrence of a phrase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhraseHit {
    /// The node containing it.
    pub node: NodeId,
    /// Byte range in the cleaned source, spanning first term to last.
    ///
    /// Must be contiguous and contained in one node. A hit whose span does not
    /// slice out the phrase is a false positive that reads as a true one.
    pub span: Range<usize>,
    /// Position of the first term within the node.
    pub start_position: u32,
}

/// Find every exact occurrence of the analyzed phrase.
///
/// Results in ascending `(node, start_position)` order.
#[must_use]
pub fn phrase(index: &Index, query: &Analysis) -> Vec<PhraseHit> {
    matches_within(index, query, 1)
}

/// Find occurrences where consecutive query terms are at most `window` positions
/// apart.
///
/// `window` of 1 is [`phrase`]: strictly adjacent.
#[must_use]
pub fn proximity(index: &Index, query: &Analysis, window: u32) -> Vec<PhraseHit> {
    matches_within(index, query, window.max(1))
}

/// Shared engine for [`phrase`] and [`proximity`].
///
/// Walks the first term's postings and, for each occurrence, requires every later
/// term to appear within `gap` positions of the previous one **in the same
/// node**. The node check is not incidental: positions restart per node, so
/// intersecting posting lists without it manufactures matches out of the last
/// word of one section and the first of the next.
fn matches_within(index: &Index, query: &Analysis, gap: u32) -> Vec<PhraseHit> {
    // Stopwords are kept. They hold positions, and dropping them here is what
    // makes `may not assign` match text reading `may assign`.
    let wanted: Vec<&str> = query
        .terms
        .iter()
        .map(|term| term.folded.as_str())
        .collect();
    let Some((head, rest)) = wanted.split_first() else {
        return Vec::new();
    };

    let mut hits = Vec::new();
    for posting in index.postings(head) {
        let node = posting.node;
        for (slot, &start_position) in posting.positions.iter().enumerate() {
            let mut position = start_position;
            let Some(first_span) = posting.spans.get(slot) else {
                continue;
            };
            let mut end = first_span.end;
            let mut complete = true;

            for folded in rest {
                let Some(next) = next_occurrence(index, folded, node, position, gap) else {
                    complete = false;
                    break;
                };
                position = next.0;
                end = next.1;
            }

            if complete {
                hits.push(PhraseHit {
                    node,
                    span: first_span.start..end,
                    start_position,
                });
            }
        }
    }

    hits.sort_by_key(|hit| (hit.node, hit.start_position));
    hits
}

/// The first occurrence of `folded` in `node` within `gap` positions after
/// `after`, as `(position, span_end)`.
fn next_occurrence(
    index: &Index,
    folded: &str,
    node: NodeId,
    after: u32,
    gap: u32,
) -> Option<(u32, usize)> {
    let posting = index
        .postings(folded)
        .iter()
        .find(|posting| posting.node == node)?;
    posting
        .positions
        .iter()
        .enumerate()
        .find(|&(_, &position)| position > after && position - after <= gap)
        .and_then(|(slot, &position)| Some((position, posting.spans.get(slot)?.end)))
}
