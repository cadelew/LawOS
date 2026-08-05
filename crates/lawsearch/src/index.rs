//! The inverted index, and the statistics BM25 needs.
//!
//! # What gets indexed
//!
//! A node's own [`text`](lawdoc::DocumentNode::text), never
//! [`text_with_descendants`](lawdoc::LawDocument::text_with_descendants).
//! Indexing expanded text counts every subsection again inside its parent, which
//! inflates `avgdl`, inflates every ancestor's term frequency, and lets a
//! section outrank the subsection that actually contains the answer. Retrieval
//! returns the leaf; Unit 7's `PARENT_OF` expansion is what puts the parent's
//! context back.
//!
//! # Why postings carry byte spans
//!
//! An evidence citation has to be showable against the original document. A
//! posting therefore stores where each occurrence sits in the *cleaned source*,
//! obtained through [`lawdoc::DocumentNode::cleaned_span`] — not an offset into
//! the node's rebuilt text, which is a different coordinate system.

use std::collections::HashMap;
use std::ops::Range;

use lawdoc::{LawDocument, NodeId, NodeType};
use sha2::{Digest, Sha256};

use crate::analyze::{AnalyzeOptions, AnalyzeWarning};

/// A stable byte tag per node kind, for hashing.
///
/// Explicit rather than derived from the enum's discriminant, so reordering the
/// variants in `lawdoc` cannot silently change every revision in existence.
fn node_type_tag(node_type: NodeType) -> u8 {
    match node_type {
        NodeType::Root => 0,
        NodeType::Article => 1,
        NodeType::Section => 2,
        NodeType::Subsection => 3,
        NodeType::Definition => 4,
        NodeType::Exhibit => 5,
        NodeType::Preamble => 6,
    }
}

/// A content hash identifying one document build.
///
/// A query is pinned to one immutable revision from authorization through
/// result commit (plan §8.17). Node IDs are `Vec` indices, so the same `NodeId`
/// means a different provision after a recompile — querying a stale index has to
/// be an error, not a silently wrong answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Revision(pub [u8; 32]);

impl Revision {
    /// Hash a document's structure and text.
    ///
    /// Covers address, kind, and text of every node in document order, with
    /// explicit length prefixes so that moving a byte from one field to the next
    /// cannot produce the same digest. Deliberately not normalized: two contracts
    /// differing by one word — `shall` against `shall not` — must not share a
    /// revision.
    #[must_use]
    pub fn of(document: &LawDocument) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"lawsearch.revision.v1");
        for node in document.iter_nodes() {
            let address = node.address.to_string();
            hasher.update(
                u64::try_from(address.len())
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
            hasher.update(address.as_bytes());
            hasher.update([node_type_tag(node.node_type)]);
            hasher.update(
                u64::try_from(node.text.len())
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
            hasher.update(node.text.as_bytes());
        }
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&hasher.finalize());
        Self(bytes)
    }
}

impl std::fmt::Display for Revision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for byte in &self.0[..6] {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// The `N` and `avgdl` BM25 needs, over one candidate pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorpusStats {
    /// Number of nodes in the pool.
    pub node_count: usize,
    /// Their mean scoring-term length. Never zero; it is a divisor.
    pub avgdl: f32,
}

/// Where one term occurs within one node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Posting {
    /// The node.
    pub node: NodeId,
    /// Term positions within that node, ascending.
    pub positions: Vec<u32>,
    /// Byte ranges in the cleaned source, parallel to `positions`.
    pub spans: Vec<Range<usize>>,
    /// Whether each occurrence was capitalized, parallel to `positions`.
    pub capitalized: Vec<bool>,
}

impl Posting {
    /// Number of occurrences in this node.
    #[must_use]
    pub fn term_frequency(&self) -> u32 {
        u32::try_from(self.positions.len()).unwrap_or(u32::MAX)
    }
}

/// An inverted index over one document revision.
#[derive(Debug, Clone)]
pub struct Index {
    /// Folded term to its postings, ordered by node id.
    terms: HashMap<String, Vec<Posting>>,
    /// Scoring-term count per node, by node id.
    lengths: Vec<u32>,
    /// Node kind, by node id. Retrieval policy differs by kind; see
    /// [`crate::bm25::Bm25Params::include_definitions`].
    kinds: Vec<NodeType>,
    /// The revision this index was built from.
    revision: Revision,
    /// Anything the analyzer flagged while indexing.
    warnings: Vec<AnalyzeWarning>,
}

impl Index {
    /// Build an index over every node with text.
    #[must_use]
    pub fn build(document: &LawDocument, options: &AnalyzeOptions) -> Self {
        let mut terms: HashMap<String, Vec<Posting>> = HashMap::new();
        let mut lengths = vec![0u32; document.nodes.len()];
        let mut kinds = vec![NodeType::Root; document.nodes.len()];
        let mut warnings = Vec::new();

        for node in document.iter_nodes() {
            let analysis = crate::analyze::analyze(&node.text, options);
            warnings.extend(analysis.warnings.iter().cloned());

            let mut scoring = 0u32;
            for term in &analysis.terms {
                if options.stoplist.contains(&term.folded.as_str()) {
                    continue;
                }
                scoring += 1;

                // Node-text offsets are meaningless outside the node: its text is
                // rebuilt from trimmed lines. `cleaned_span` is what turns a term
                // position into a byte range a citation can be shown from.
                let (start, end) = node.cleaned_span((term.span.start, term.span.end));

                let postings = terms.entry(term.folded.clone()).or_default();
                // Postings stay ordered by node, and one node appears once, so
                // the last entry is this node's whenever it already exists.
                let posting = match postings.last_mut() {
                    Some(existing) if existing.node == node.id => existing,
                    _ => {
                        postings.push(Posting {
                            node: node.id,
                            positions: Vec::new(),
                            spans: Vec::new(),
                            capitalized: Vec::new(),
                        });
                        postings.last_mut().unwrap_or_else(|| unreachable!())
                    }
                };
                posting.positions.push(term.position);
                posting.spans.push(start..end);
                posting.capitalized.push(term.was_capitalized);
            }
            lengths[node.id.0] = scoring;
            kinds[node.id.0] = node.node_type;
        }

        Self {
            terms,
            lengths,
            kinds,
            revision: Revision::of(document),
            warnings,
        }
    }

    /// The kind of an indexed node.
    #[must_use]
    pub fn node_type(&self, node: NodeId) -> NodeType {
        self.kinds.get(node.0).copied().unwrap_or(NodeType::Root)
    }

    /// The revision this index was built from.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.revision
    }

    /// Postings for a folded term, empty when absent.
    #[must_use]
    pub fn postings(&self, folded: &str) -> &[Posting] {
        self.terms.get(folded).map_or(&[], Vec::as_slice)
    }

    /// How many nodes contain a folded term.
    #[must_use]
    pub fn doc_freq(&self, folded: &str) -> usize {
        self.postings(folded).len()
    }

    /// Number of indexed nodes.
    ///
    /// This is BM25's `N`, and it is the *nodes of one contract* rather than a
    /// corpus of documents — which is why [`crate::bm25::idf`] cannot use the
    /// textbook Robertson formula unmodified.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.lengths.iter().filter(|&&len| len > 0).count()
    }

    /// Scoring-term count for one node.
    #[must_use]
    pub fn node_len(&self, node: NodeId) -> u32 {
        self.lengths.get(node.0).copied().unwrap_or(0)
    }

    /// Mean node length across every indexed node. BM25's `avgdl`.
    ///
    /// Averaged over nodes that actually carry scoring terms. Empty nodes — a
    /// heading with no body — would otherwise drag the mean down and make every
    /// real node look long, penalising exactly the provisions worth retrieving.
    /// Returns `1.0` rather than `0.0` for a document with nothing in it, since
    /// the value is a divisor.
    #[must_use]
    pub fn avgdl(&self) -> f32 {
        self.corpus(true).avgdl
    }

    /// Corpus statistics over the pool a query will actually score.
    ///
    /// `N` and `avgdl` have to describe the *searched* corpus, not the indexed
    /// one. On the Armstrong agreement 34 of 46 nodes are definitions, which
    /// [`crate::bm25::Bm25Params::include_definitions`] excludes from candidacy;
    /// leaving them in the statistics computes `avgdl` over a population of
    /// short definition entries and then applies it to long operative clauses,
    /// so every candidate looks over-long and length normalization pushes in one
    /// direction for all of them.
    #[must_use]
    pub fn corpus(&self, include_definitions: bool) -> CorpusStats {
        let mut count = 0usize;
        let mut total = 0u64;
        for (id, &len) in self.lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if !include_definitions && self.kinds.get(id) == Some(&NodeType::Definition) {
                continue;
            }
            count += 1;
            total += u64::from(len);
        }
        if count == 0 {
            return CorpusStats {
                node_count: 0,
                avgdl: 1.0,
            };
        }
        let mean = total as f64 / count as f64;
        CorpusStats {
            node_count: count,
            avgdl: if mean > 0.0 { mean as f32 } else { 1.0 },
        }
    }

    /// Every folded term in the index, sorted.
    ///
    /// Sorted rather than in map order so anything iterating the vocabulary —
    /// including the differential harness — is reproducible.
    #[must_use]
    pub fn vocabulary(&self) -> Vec<&str> {
        let mut terms: Vec<&str> = self.terms.keys().map(String::as_str).collect();
        terms.sort_unstable();
        terms
    }

    /// Warnings raised while indexing.
    #[must_use]
    pub fn warnings(&self) -> &[AnalyzeWarning] {
        &self.warnings
    }
}
