//! One-vector semantic retrieval over legal document nodes.
//!
//! This module owns the index and its invariants, not a particular neural
//! runtime. [`DenseEncoder`] is deliberately small so evaluation can use an
//! ONNX encoder while unit tests use deterministic vectors and a future daemon
//! can mount a pinned encoder package without changing ranking code.
//!
//! One normalized vector is stored per nonempty, non-definition node. Defined
//! terms remain graph expansions rather than primary candidates, matching the
//! lexical policy in [`crate::bm25::Bm25Params::include_definitions`]. Search is
//! an exact cosine scan: contract node counts are small enough that introducing
//! an approximate nearest-neighbour index would add a second variable before
//! the embedding baseline itself has earned promotion.

use lawdoc::{LawDocument, NodeId, NodeType};
use sha2::{Digest, Sha256};

use crate::Revision;

const ARTIFACT_MAGIC: &[u8; 16] = b"LAWDENSEIDX\0\0\0\0\0";
const ARTIFACT_VERSION: u32 = 1;
const CHECKSUM_BYTES: usize = 32;

/// Backend boundary required by the dense index.
///
/// Query and document methods are separate because retrieval encoders may use
/// asymmetric instructions. For example, BGE recommends a query instruction
/// but no passage instruction.
pub trait DenseEncoder {
    /// Immutable identity of the exact encoder configuration.
    fn model_id(&self) -> &str;

    /// Encode document passages in input order.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticError::Backend`] when model execution fails.
    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError>;

    /// Encode one retrieval query.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticError::Backend`] when model execution fails.
    fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError>;
}

/// A cosine-scored semantic hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticHit {
    /// Matching legal node.
    pub node: NodeId,
    /// Cosine similarity against the normalized query vector.
    pub score: f32,
}

#[derive(Debug, Clone)]
struct DenseRow {
    node: NodeId,
    values: Vec<f32>,
}

/// Exact one-vector index for one immutable document and encoder revision.
#[derive(Debug, Clone)]
pub struct DenseIndex {
    revision: Revision,
    model_id: String,
    dimension: usize,
    rows: Vec<DenseRow>,
}

impl DenseIndex {
    /// Encode every eligible legal node and build an exact cosine index.
    ///
    /// Node text is prefixed by its heading when present. Addresses are omitted:
    /// exact legal identifiers remain the responsibility of direct and lexical
    /// lookup rather than being blurred into a semantic representation.
    ///
    /// # Errors
    ///
    /// Rejects backend failures, missing or malformed vectors, and inconsistent
    /// dimensions before a partially valid index can become queryable.
    pub fn build(
        document: &LawDocument,
        encoder: &mut (impl DenseEncoder + ?Sized),
    ) -> Result<Self, SemanticError> {
        let inputs: Vec<(NodeId, String)> = document
            .iter_nodes()
            .filter(|node| node.node_type != NodeType::Definition && !node.text.trim().is_empty())
            .map(|node| (node.id, representation(node.heading.as_deref(), &node.text)))
            .collect();
        let texts: Vec<String> = inputs.iter().map(|(_, text)| text.clone()).collect();
        let vectors = encoder.encode_documents(&texts)?;
        if vectors.len() != inputs.len() {
            return Err(SemanticError::VectorCount {
                expected: inputs.len(),
                actual: vectors.len(),
            });
        }

        let mut dimension = None;
        let mut rows = Vec::with_capacity(inputs.len());
        for ((node, _), mut values) in inputs.into_iter().zip(vectors) {
            validate_and_normalize(&mut values, &mut dimension, Some(node))?;
            rows.push(DenseRow { node, values });
        }

        Ok(Self {
            revision: Revision::of(document),
            model_id: encoder.model_id().to_owned(),
            dimension: dimension.unwrap_or(0),
            rows,
        })
    }

    /// Rank every indexed node by exact cosine similarity.
    ///
    /// # Errors
    ///
    /// Rejects a stale document, a different encoder identity, or an invalid
    /// query vector rather than returning plausible scores for incompatible
    /// artifacts.
    pub fn search(
        &self,
        document: &LawDocument,
        query: &str,
        encoder: &mut (impl DenseEncoder + ?Sized),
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

        let mut query_vector = encoder.encode_query(query)?;
        let mut dimension = Some(self.dimension);
        validate_and_normalize(&mut query_vector, &mut dimension, None)?;

        let mut hits: Vec<SemanticHit> = self
            .rows
            .iter()
            .filter_map(|row| {
                let score = dot(&query_vector, &row.values);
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

    /// Number of floats in each node vector.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of legal nodes represented by the index.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// Uncompressed vector payload size, excluding allocator overhead.
    #[must_use]
    pub fn vector_bytes(&self) -> usize {
        self.rows
            .len()
            .saturating_mul(self.dimension)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Serialize this exact index into the versioned `LawOS` dense-index format.
    ///
    /// The payload includes the document revision, full encoder identity, node
    /// IDs, dimensions, and a SHA-256 checksum. It is deliberately independent
    /// of a neural runtime so a daemon can validate and mount it before opening
    /// an encoder session.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticError::ArtifactMalformed`] if a platform-sized count
    /// cannot be represented by the portable format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SemanticError> {
        let model_len = u32::try_from(self.model_id.len()).map_err(|_| {
            SemanticError::ArtifactMalformed("model identity exceeds u32 length".to_owned())
        })?;
        let dimension = u32::try_from(self.dimension).map_err(|_| {
            SemanticError::ArtifactMalformed("vector dimension exceeds u32".to_owned())
        })?;
        let row_count = u64::try_from(self.rows.len())
            .map_err(|_| SemanticError::ArtifactMalformed("row count exceeds u64".to_owned()))?;
        let vector_values = self.rows.len().checked_mul(self.dimension).ok_or_else(|| {
            SemanticError::ArtifactMalformed("vector payload size overflow".to_owned())
        })?;
        let capacity = ARTIFACT_MAGIC
            .len()
            .checked_add(4 + 32 + 4 + self.model_id.len() + 4 + 8 + CHECKSUM_BYTES)
            .and_then(|size| size.checked_add(self.rows.len().checked_mul(8)?))
            .and_then(|size| size.checked_add(vector_values.checked_mul(4)?))
            .ok_or_else(|| SemanticError::ArtifactMalformed("artifact size overflow".to_owned()))?;
        let mut bytes = Vec::with_capacity(capacity);
        bytes.extend_from_slice(ARTIFACT_MAGIC);
        bytes.extend_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&self.revision.0);
        bytes.extend_from_slice(&model_len.to_le_bytes());
        bytes.extend_from_slice(self.model_id.as_bytes());
        bytes.extend_from_slice(&dimension.to_le_bytes());
        bytes.extend_from_slice(&row_count.to_le_bytes());
        for row in &self.rows {
            let node = u64::try_from(row.node.0)
                .map_err(|_| SemanticError::ArtifactMalformed("node id exceeds u64".to_owned()))?;
            bytes.extend_from_slice(&node.to_le_bytes());
            for value in &row.values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        Ok(bytes)
    }

    /// Validate and mount a serialized dense index for one exact document and
    /// encoder identity.
    ///
    /// # Errors
    ///
    /// Rejects corrupt checksums, unknown versions, stale document revisions,
    /// model mismatches, missing/reordered node rows, malformed dimensions, and
    /// invalid vector values.
    #[allow(clippy::too_many_lines)]
    pub fn from_bytes(
        document: &LawDocument,
        expected_model_id: &str,
        bytes: &[u8],
    ) -> Result<Self, SemanticError> {
        let payload_len = bytes
            .len()
            .checked_sub(CHECKSUM_BYTES)
            .ok_or(SemanticError::ArtifactTruncated)?;
        let (payload, stored_checksum) = bytes.split_at(payload_len);
        if Sha256::digest(payload).as_slice() != stored_checksum {
            return Err(SemanticError::ArtifactChecksum);
        }

        let mut cursor = ArtifactCursor::new(payload);
        if cursor.take(ARTIFACT_MAGIC.len())? != ARTIFACT_MAGIC {
            return Err(SemanticError::ArtifactMagic);
        }
        let version = cursor.u32()?;
        if version != ARTIFACT_VERSION {
            return Err(SemanticError::ArtifactVersion(version));
        }
        let mut revision_bytes = [0u8; 32];
        revision_bytes.copy_from_slice(cursor.take(32)?);
        let revision = Revision(revision_bytes);
        let document_revision = Revision::of(document);
        if revision != document_revision {
            return Err(SemanticError::RevisionMismatch {
                index: revision,
                document: document_revision,
            });
        }

        let model_len = usize::try_from(cursor.u32()?).unwrap_or(usize::MAX);
        let model_id = std::str::from_utf8(cursor.take(model_len)?)
            .map_err(|_| {
                SemanticError::ArtifactMalformed("model identity is not UTF-8".to_owned())
            })?
            .to_owned();
        if model_id != expected_model_id {
            return Err(SemanticError::ModelMismatch {
                index: model_id,
                query: expected_model_id.to_owned(),
            });
        }
        let dimension = usize::try_from(cursor.u32()?).unwrap_or(usize::MAX);
        let row_count = usize::try_from(cursor.u64()?)
            .map_err(|_| SemanticError::ArtifactMalformed("row count exceeds usize".to_owned()))?;
        if row_count > 0 && dimension == 0 {
            return Err(SemanticError::ArtifactMalformed(
                "nonempty index has zero dimension".to_owned(),
            ));
        }
        let expected_nodes: Vec<NodeId> = document
            .iter_nodes()
            .filter(|node| node.node_type != NodeType::Definition && !node.text.trim().is_empty())
            .map(|node| node.id)
            .collect();
        if row_count != expected_nodes.len() {
            return Err(SemanticError::ArtifactMalformed(format!(
                "artifact has {row_count} rows; document requires {}",
                expected_nodes.len()
            )));
        }
        let expected_payload = row_count
            .checked_mul(
                8usize
                    .checked_add(dimension.checked_mul(4).ok_or_else(|| {
                        SemanticError::ArtifactMalformed("vector payload size overflow".to_owned())
                    })?)
                    .ok_or_else(|| {
                        SemanticError::ArtifactMalformed("row size overflow".to_owned())
                    })?,
            )
            .ok_or_else(|| {
                SemanticError::ArtifactMalformed("artifact payload size overflow".to_owned())
            })?;
        if cursor.remaining() != expected_payload {
            return Err(SemanticError::ArtifactMalformed(format!(
                "artifact has {} payload bytes; expected {expected_payload}",
                cursor.remaining()
            )));
        }

        let mut rows = Vec::with_capacity(row_count);
        for expected_node in expected_nodes {
            let node = usize::try_from(cursor.u64()?).map_err(|_| {
                SemanticError::ArtifactMalformed("node id exceeds usize".to_owned())
            })?;
            if node != expected_node.0 {
                return Err(SemanticError::ArtifactMalformed(format!(
                    "artifact node {node} does not match expected node {}",
                    expected_node.0
                )));
            }
            let mut values = Vec::with_capacity(dimension);
            for _ in 0..dimension {
                values.push(f32::from_bits(cursor.u32()?));
            }
            validate_persisted_vector(&values, dimension, expected_node)?;
            rows.push(DenseRow {
                node: expected_node,
                values,
            });
        }
        debug_assert_eq!(cursor.remaining(), 0);
        Ok(Self {
            revision,
            model_id: expected_model_id.to_owned(),
            dimension,
            rows,
        })
    }
}

/// Dense-index construction or query failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SemanticError {
    /// The encoder runtime could not produce embeddings.
    #[error("semantic encoder failed: {0}")]
    Backend(String),
    /// Encoder output count did not match its input count.
    #[error("semantic encoder returned {actual} vectors for {expected} inputs")]
    VectorCount {
        /// Number of texts submitted.
        expected: usize,
        /// Number of vectors returned.
        actual: usize,
    },
    /// A late-interaction encoder produced no token vectors for one input.
    #[error("semantic encoder returned an empty token sequence for {node:?}")]
    EmptyTokenSequence {
        /// Node being indexed, or `None` for the query.
        node: Option<NodeId>,
    },
    /// An encoder produced no values for one input.
    #[error("semantic encoder returned an empty vector for {node:?}")]
    EmptyVector {
        /// Node being indexed, or `None` for the query.
        node: Option<NodeId>,
    },
    /// Vectors from one encoder disagreed on dimensionality.
    #[error("semantic vector dimension {actual} does not match expected {expected} for {node:?}")]
    DimensionMismatch {
        /// Dimension pinned by the first vector or index.
        expected: usize,
        /// Dimension returned for this vector.
        actual: usize,
        /// Node being indexed, or `None` for the query.
        node: Option<NodeId>,
    },
    /// A vector contained NaN or infinity.
    #[error("semantic encoder returned non-finite values for {node:?}")]
    NonFinite {
        /// Node being indexed, or `None` for the query.
        node: Option<NodeId>,
    },
    /// A vector had zero L2 norm and therefore no cosine direction.
    #[error("semantic encoder returned a zero-norm vector for {node:?}")]
    ZeroNorm {
        /// Node being indexed, or `None` for the query.
        node: Option<NodeId>,
    },
    /// Index and document revisions do not match.
    #[error("dense index revision {index} does not match document revision {document}")]
    RevisionMismatch {
        /// Revision used to build the index.
        index: Revision,
        /// Revision of the document being queried.
        document: Revision,
    },
    /// Query and index encoders are not the same immutable configuration.
    #[error("dense index model {index} does not match query model {query}")]
    ModelMismatch {
        /// Encoder identity used to build the index.
        index: String,
        /// Encoder identity used for the query.
        query: String,
    },
    /// The persisted artifact ended before a required field.
    #[error("dense-index artifact is truncated")]
    ArtifactTruncated,
    /// The persisted artifact is not a `LawOS` dense index.
    #[error("dense-index artifact has an invalid magic header")]
    ArtifactMagic,
    /// The persisted artifact uses an unsupported schema version.
    #[error("dense-index artifact version {0} is unsupported")]
    ArtifactVersion(u32),
    /// The artifact checksum does not match its payload.
    #[error("dense-index artifact checksum mismatch")]
    ArtifactChecksum,
    /// A persisted field or payload length violates the format contract.
    #[error("malformed dense-index artifact: {0}")]
    ArtifactMalformed(String),
}

struct ArtifactCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ArtifactCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], SemanticError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(SemanticError::ArtifactTruncated)?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or(SemanticError::ArtifactTruncated)?;
        self.position = end;
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32, SemanticError> {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, SemanticError> {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(bytes))
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }
}

pub(crate) fn representation(heading: Option<&str>, text: &str) -> String {
    match heading.map(str::trim).filter(|heading| !heading.is_empty()) {
        Some(heading) => format!("{heading}\n{text}"),
        None => text.to_owned(),
    }
}

pub(crate) fn validate_and_normalize(
    values: &mut [f32],
    dimension: &mut Option<usize>,
    node: Option<NodeId>,
) -> Result<(), SemanticError> {
    if values.is_empty() {
        return Err(SemanticError::EmptyVector { node });
    }
    if let Some(expected) = *dimension {
        if values.len() != expected {
            return Err(SemanticError::DimensionMismatch {
                expected,
                actual: values.len(),
                node,
            });
        }
    } else {
        *dimension = Some(values.len());
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SemanticError::NonFinite { node });
    }
    let norm = values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= f64::EPSILON {
        return Err(SemanticError::ZeroNorm { node });
    }
    let inverse = (1.0 / norm) as f32;
    for value in values {
        *value *= inverse;
    }
    Ok(())
}

fn validate_persisted_vector(
    values: &[f32],
    dimension: usize,
    node: NodeId,
) -> Result<(), SemanticError> {
    if values.len() != dimension {
        return Err(SemanticError::DimensionMismatch {
            expected: dimension,
            actual: values.len(),
            node: Some(node),
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SemanticError::NonFinite { node: Some(node) });
    }
    let norm = values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= f64::EPSILON {
        return Err(SemanticError::ZeroNorm { node: Some(node) });
    }
    if (norm - 1.0).abs() > 1.0e-4 {
        return Err(SemanticError::ArtifactMalformed(format!(
            "vector for node {} is not normalized (L2 norm {norm})",
            node.0
        )));
    }
    Ok(())
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>() as f32
}
