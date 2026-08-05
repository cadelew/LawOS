//! The document intermediate representation.
//!
//! A compiled contract is a tree of [`DocumentNode`]s, each carrying its legal
//! address, its text, and the byte range of the source it came from. That last
//! part is what makes a citation checkable: an answer points at a node, the node
//! points at source bytes, and the bytes can be shown to a human.

use std::collections::HashMap;

use crate::address::LegalAddress;

/// Index of a node within [`LawDocument::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "node-{:04}", self.0)
    }
}

/// What kind of structural unit a node is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeType {
    /// The whole document.
    Root,
    /// `ARTICLE IV`.
    Article,
    /// `12.4 Assignment.`
    Section,
    /// `(b)` or `(ii)` beneath a section.
    Subsection,
    /// A defined-term entry: `"Affiliate" means …`.
    Definition,
    /// An exhibit or schedule.
    Exhibit,
    /// Text before any heading: title block, recitals, preamble.
    Preamble,
}

/// A structural unit of the document.
#[derive(Debug, Clone)]
pub struct DocumentNode {
    /// This node's index.
    pub id: NodeId,
    /// What kind of unit this is.
    pub node_type: NodeType,
    /// Full path address, e.g. `12.4(b)(ii)`.
    pub address: LegalAddress,
    /// Parent node, `None` only for the root.
    pub parent: Option<NodeId>,
    /// Direct children, in document order.
    pub children: Vec<NodeId>,
    /// Heading text, when the node had one: `Assignment`.
    pub heading: Option<String>,
    /// The node's own text, excluding descendants.
    pub text: String,
    /// Byte range in the *cleaned* source that produced this node.
    ///
    /// Cleaned rather than raw, because boilerplate removal and hyphenation
    /// repair shift offsets. [`crate::clean::CleanedText`] maps back to raw.
    pub span: (usize, usize),
    /// Ascending `(text_offset, cleaned_offset)` checkpoints, one per line that
    /// contributed to [`DocumentNode::text`].
    ///
    /// [`DocumentNode::text`] is *rebuilt* from its source lines, not sliced out
    /// of them: each line is trimmed and the results are rejoined. So offset `i`
    /// in `text` is not offset `span.0 + i` in the cleaned source, and the drift
    /// grows with every line. Without this map a term found at a known offset in
    /// `text` cannot be located in the document, which means it cannot be cited.
    ///
    /// Same shape and same reason as [`crate::clean::CleanedText`]'s checkpoints:
    /// within one line the two coordinate systems advance together, so
    /// interpolating from the line start is exact rather than approximate.
    pub source: Vec<(usize, usize)>,
    /// Defined term, when `node_type` is [`NodeType::Definition`].
    pub defined_term: Option<String>,
}

impl DocumentNode {
    /// Whether this node has no children.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Map an offset in [`DocumentNode::text`] to its offset in the cleaned
    /// source.
    ///
    /// Compose with [`crate::clean::CleanedText::to_raw_offset`] to reach the
    /// original document bytes. Those two hops are the whole citation path: a
    /// term found in a node's text has to survive both to be shown to a human.
    ///
    /// Interpolates from the nearest checkpoint at or before `text_offset`.
    /// Within one line the two coordinate systems advance together, so this is
    /// exact rather than approximate — the same argument
    /// [`crate::clean::CleanedText::to_raw_offset`] rests on.
    #[must_use]
    pub fn to_cleaned_offset(&self, text_offset: usize) -> usize {
        let index = self
            .source
            .partition_point(|&(at, _)| at <= text_offset)
            .saturating_sub(1);
        let (checkpoint_text, checkpoint_source) =
            self.source.get(index).copied().unwrap_or((0, self.span.0));
        checkpoint_source + (text_offset - checkpoint_text)
    }

    /// The cleaned-source byte range a range of [`DocumentNode::text`] came from.
    #[must_use]
    pub fn cleaned_span(&self, range: (usize, usize)) -> (usize, usize) {
        (
            self.to_cleaned_offset(range.0),
            self.to_cleaned_offset(range.1),
        )
    }
}

/// A compiled document.
#[derive(Debug, Clone)]
pub struct LawDocument {
    /// All nodes. Index 0 is always the root.
    pub nodes: Vec<DocumentNode>,
    /// Address to node, for direct lookup without search.
    address_index: HashMap<LegalAddress, NodeId>,
    /// Lowercased defined term to its definition node.
    definition_index: HashMap<String, NodeId>,
}

impl LawDocument {
    /// Build from nodes, deriving the lookup indexes.
    ///
    /// When two nodes claim the same address — which real documents do, via
    /// restarted numbering in a later article — the first wins and the second
    /// stays reachable by traversal. Silently overwriting would make the later
    /// duplicate shadow the earlier one, so a lookup for `1.1` would return
    /// whichever happened to be parsed last.
    #[must_use]
    pub fn new(nodes: Vec<DocumentNode>) -> Self {
        let mut address_index = HashMap::new();
        let mut definition_index = HashMap::new();
        for node in &nodes {
            if !node.address.is_root() {
                address_index.entry(node.address.clone()).or_insert(node.id);
            }
            if let Some(term) = &node.defined_term {
                definition_index
                    .entry(term.to_lowercase())
                    .or_insert(node.id);
            }
        }
        Self {
            nodes,
            address_index,
            definition_index,
        }
    }

    /// The root node.
    #[must_use]
    pub fn root(&self) -> &DocumentNode {
        &self.nodes[0]
    }

    /// Look up a node by index.
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&DocumentNode> {
        self.nodes.get(id.0)
    }

    /// Resolve a written address such as `12.4(b)` without search.
    ///
    /// This is the fast path the whole design exists to enable: a question that
    /// names a section should never touch a retrieval index.
    #[must_use]
    pub fn by_address(&self, address: &str) -> Option<&DocumentNode> {
        // Tries every reading of an ambiguous enumerator and returns whichever
        // this document actually contains. `12.4(i)` means roman 1 in most
        // agreements and the ninth letter in one whose list reached `(h)`;
        // nothing in the written form distinguishes them, but the document does.
        LegalAddress::parse_all(address)
            .into_iter()
            .find_map(|candidate| self.address_index.get(&candidate))
            .map(|id| &self.nodes[id.0])
    }

    /// Resolve an already-parsed address.
    ///
    /// [`LawDocument::by_address`] parses a written form and returns the first
    /// reading the document happens to contain, which is what a *query* wants.
    /// Cross-reference resolution needs the opposite: to ask about each reading
    /// separately, so that a citation matching two of them can be reported as
    /// ambiguous rather than silently resolved to whichever was tried first.
    #[must_use]
    pub fn node_at(&self, address: &LegalAddress) -> Option<&DocumentNode> {
        self.address_index.get(address).map(|id| &self.nodes[id.0])
    }

    /// Resolve a defined term, case-insensitively.
    #[must_use]
    pub fn definition(&self, term: &str) -> Option<&DocumentNode> {
        self.definition_index
            .get(&term.to_lowercase())
            .map(|id| &self.nodes[id.0])
    }

    /// Every defined term in the document, sorted.
    #[must_use]
    pub fn defined_terms(&self) -> Vec<&str> {
        let mut terms: Vec<&str> = self
            .nodes
            .iter()
            .filter_map(|n| n.defined_term.as_deref())
            .collect();
        terms.sort_unstable();
        terms.dedup();
        terms
    }

    /// Nodes in document order, excluding the root.
    pub fn iter_nodes(&self) -> impl Iterator<Item = &DocumentNode> {
        self.nodes.iter().skip(1)
    }

    /// A node's ancestors, nearest first.
    #[must_use]
    pub fn ancestors(&self, id: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut current = self.nodes.get(id.0).and_then(|n| n.parent);
        while let Some(parent) = current {
            out.push(parent);
            current = self.nodes.get(parent.0).and_then(|n| n.parent);
        }
        out
    }

    /// A node's text together with all its descendants', in document order.
    ///
    /// A section's meaning includes its subsections; retrieving `12.4` without
    /// `12.4(b)` would hand the model a general rule with its exceptions
    /// removed, which is worse than retrieving nothing.
    #[must_use]
    pub fn text_with_descendants(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.collect_text(id, &mut out);
        out
    }

    fn collect_text(&self, id: NodeId, out: &mut String) {
        let Some(node) = self.nodes.get(id.0) else {
            return;
        };
        if !node.text.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&node.text);
        }
        for &child in &node.children {
            self.collect_text(child, out);
        }
    }
}
