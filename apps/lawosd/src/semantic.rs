//! Pinned local semantic encoder used by the daemon document service.

use std::path::PathBuf;

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use lawsearch::{DenseEncoder, SemanticError};

const REPOSITORY: &str = "models--Qdrant--bge-base-en-v1.5-onnx-Q";
const UPSTREAM: &str = "Qdrant/bge-base-en-v1.5-onnx-Q";
const MODEL_FILE: &str = "model_optimized.onnx";
const PINNED_REVISION: &str = "738cad1c108e2f23649db9e44b2eab988626493b";
const QUERY_INSTRUCTION: &str = "Represent this sentence for searching relevant passages: ";

/// Quantized BGE-base v1.5 with the exact configuration selected by retrieval
/// evaluation. Documents are embedded as written; queries receive the model's
/// retrieval instruction.
pub struct BgeBaseEncoder {
    model: TextEmbedding,
    model_id: String,
}

impl BgeBaseEncoder {
    /// Load the pinned ONNX encoder and bind its exact acquired snapshot into
    /// the identity used by persisted dense indexes.
    ///
    /// # Errors
    ///
    /// Returns an error when model artifacts cannot be acquired, their revision
    /// cannot be read, or ONNX Runtime cannot initialize the model.
    pub fn load(cache_dir: PathBuf, threads: usize) -> Result<Self> {
        let revision_path = cache_dir.join(REPOSITORY).join("refs/main");
        let options = TextInitOptions::new(EmbeddingModel::BGEBaseENV15Q)
            .with_cache_dir(cache_dir)
            .with_max_length(512)
            .with_intra_threads(threads.max(1))
            .with_show_download_progress(true);
        let model = TextEmbedding::try_new(options).context("loading BGE-base-Q ONNX encoder")?;
        let revision = std::fs::read_to_string(&revision_path)
            .with_context(|| format!("reading model revision from {}", revision_path.display()))?;
        let revision = revision.trim();
        anyhow::ensure!(
            !revision.is_empty(),
            "BGE-base-Q cache has an empty revision"
        );
        anyhow::ensure!(
            revision == PINNED_REVISION,
            "BGE-base-Q resolved to unapproved revision {revision}; expected {PINNED_REVISION}"
        );
        let model_id = format!(
            "{UPSTREAM}@{revision}:{MODEL_FILE}:fastembed-5.17.4:max512:retrieval-query-instruction-v1"
        );
        Ok(Self { model, model_id })
    }
}

impl DenseEncoder for BgeBaseEncoder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError> {
        self.model
            .embed(texts, None)
            .map_err(|error| SemanticError::Backend(error.to_string()))
    }

    fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError> {
        let instructed = format!("{QUERY_INSTRUCTION}{query}");
        let mut vectors = self
            .model
            .embed([instructed], None)
            .map_err(|error| SemanticError::Backend(error.to_string()))?;
        if vectors.len() != 1 {
            return Err(SemanticError::VectorCount {
                expected: 1,
                actual: vectors.len(),
            });
        }
        vectors.pop().ok_or(SemanticError::VectorCount {
            expected: 1,
            actual: 0,
        })
    }
}
