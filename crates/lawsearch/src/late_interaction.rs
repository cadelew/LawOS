//! Exact ColBERT-style late interaction over legal document nodes.
//!
//! Each node retains one normalized vector per encoder token. At query time,
//! every query token selects its best document-token match and those maxima are
//! averaged. Averaging rather than summing does not change ranking for a fixed
//! query and keeps raw provenance scores comparable across query lengths.
//!
//! This is intentionally a flat scan. The first experiment needs to measure
//! whether multi-vector representations improve retrieval before compression,
//! pruning, or an approximate index changes the result.

use lawdoc::{LawDocument, NodeId, NodeType};

use crate::Revision;
use crate::semantic::{SemanticError, SemanticHit, dot, representation, validate_and_normalize};

/// One contextual vector per encoder token.
pub type TokenMatrix = Vec<Vec<f32>>;

/// Backend boundary required by the late-interaction index.
pub trait LateInteractionEncoder {
    /// Immutable identity of weights, tokenizer, truncation, and scoring policy.
    fn model_id(&self) -> &str;

    /// Encode document passages into token-vector matrices in input order.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticError::Backend`] when model execution fails.
    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<TokenMatrix>, SemanticError>;

    /// Encode one query into contextual token vectors.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticError::Backend`] when model execution fails.
    fn encode_query(&mut self, query: &str) -> Result<TokenMatrix, SemanticError>;
}

#[derive(Debug, Clone)]
struct LateInteractionRow {
    node: NodeId,
    tokens: TokenMatrix,
}

/// Exact `MaxSim` index for one immutable document and encoder revision.
#[derive(Debug, Clone)]
pub struct LateInteractionIndex {
    revision: Revision,
    model_id: String,
    dimension: usize,
    token_count: usize,
    rows: Vec<LateInteractionRow>,
}

impl LateInteractionIndex {
    /// Encode every eligible legal node and validate every token vector.
    ///
    /// # Errors
    ///
    /// Rejects backend failures, empty token sequences, malformed vectors, and
    /// inconsistent dimensions before the index can become queryable.
    pub fn build(
        document: &LawDocument,
        encoder: &mut impl LateInteractionEncoder,
    ) -> Result<Self, SemanticError> {
        let inputs: Vec<(NodeId, String)> = document
            .iter_nodes()
            .filter(|node| node.node_type != NodeType::Definition && !node.text.trim().is_empty())
            .map(|node| (node.id, representation(node.heading.as_deref(), &node.text)))
            .collect();
        let texts: Vec<String> = inputs.iter().map(|(_, text)| text.clone()).collect();
        let matrices = encoder.encode_documents(&texts)?;
        if matrices.len() != inputs.len() {
            return Err(SemanticError::VectorCount {
                expected: inputs.len(),
                actual: matrices.len(),
            });
        }

        let mut dimension = None;
        let mut token_count = 0usize;
        let mut rows = Vec::with_capacity(inputs.len());
        for ((node, _), mut tokens) in inputs.into_iter().zip(matrices) {
            validate_matrix(&mut tokens, &mut dimension, Some(node))?;
            token_count = token_count.saturating_add(tokens.len());
            rows.push(LateInteractionRow { node, tokens });
        }

        Ok(Self {
            revision: Revision::of(document),
            model_id: encoder.model_id().to_owned(),
            dimension: dimension.unwrap_or(0),
            token_count,
            rows,
        })
    }

    /// Rank every indexed node by exact mean-MaxSim.
    ///
    /// # Errors
    ///
    /// Rejects stale documents, incompatible encoders, empty query token
    /// sequences, and malformed query vectors.
    pub fn search(
        &self,
        document: &LawDocument,
        query: &str,
        encoder: &mut impl LateInteractionEncoder,
    ) -> Result<Vec<SemanticHit>, SemanticError> {
        let document_revision = Revision::of(document);
        if self.revision != document_revision {
            return Err(SemanticError::RevisionMismatch {
                index: self.revision,
                document: document_revision,
            });
        }
        if self.model_id != encoder.model_id() {
            return Err(SemanticError::ModelMismatch {
                index: self.model_id.clone(),
                query: encoder.model_id().to_owned(),
            });
        }
        if self.rows.is_empty() {
            return Ok(Vec::new());
        }

        let mut query_tokens = encoder.encode_query(query)?;
        let mut dimension = Some(self.dimension);
        validate_matrix(&mut query_tokens, &mut dimension, None)?;

        let mut hits: Vec<SemanticHit> = self
            .rows
            .iter()
            .filter_map(|row| {
                let score = mean_maxsim(&query_tokens, &row.tokens);
                score.is_finite().then_some(SemanticHit {
                    node: row.node,
                    score,
                })
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.node.cmp(&b.node)));
        Ok(hits)
    }

    /// Encoder identity pinned into the index.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Number of floats in each token vector.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of legal nodes represented by the index.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// Total contextual token vectors retained across nodes.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.token_count
    }

    /// Uncompressed vector payload size, excluding allocator overhead.
    #[must_use]
    pub fn vector_bytes(&self) -> usize {
        self.token_count
            .saturating_mul(self.dimension)
            .saturating_mul(std::mem::size_of::<f32>())
    }
}

fn validate_matrix(
    tokens: &mut TokenMatrix,
    dimension: &mut Option<usize>,
    node: Option<NodeId>,
) -> Result<(), SemanticError> {
    if tokens.is_empty() {
        return Err(SemanticError::EmptyTokenSequence { node });
    }
    for values in tokens {
        validate_and_normalize(values, dimension, node)?;
    }
    Ok(())
}

fn mean_maxsim(query: &TokenMatrix, document: &TokenMatrix) -> f32 {
    let total = query
        .iter()
        .map(|query_token| {
            document
                .iter()
                .map(|document_token| dot(query_token, document_token))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .map(f64::from)
        .sum::<f64>();
    let count = u32::try_from(query.len()).unwrap_or(u32::MAX);
    (total / f64::from(count)) as f32
}
