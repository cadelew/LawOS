//! Local ONNX encoder used by the retrieval evaluation command.

use std::fmt;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::ValueEnum;
use fastembed::{
    Bgem3Embedding, Bgem3InitOptions, Bgem3Model, EmbeddingModel, TextEmbedding, TextInitOptions,
};
use lawsearch::{DenseEncoder, LateInteractionEncoder, SemanticError, TokenMatrix};

/// Query instruction recommended by the BGE v1.5 model card.
const QUERY_INSTRUCTION: &str = "Represent this sentence for searching relevant passages: ";

/// One-vector encoder choices kept intentionally within the native ONNX path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DenseModel {
    /// 384-dimensional unquantized control.
    BgeSmall,
    /// 768-dimensional quantized BGE v1.5.
    BgeBaseQ,
    /// 768-dimensional quantized GTE v1.5.
    GteBaseQ,
    /// 1024-dimensional quantized Mixedbread model.
    MxbaiLargeQ,
}

struct DenseModelSpec {
    model: EmbeddingModel,
    repository: &'static str,
    upstream: &'static str,
    model_file: &'static str,
    label: &'static str,
    query_instruction: Option<&'static str>,
}

impl DenseModel {
    fn spec(self) -> DenseModelSpec {
        match self {
            Self::BgeSmall => DenseModelSpec {
                model: EmbeddingModel::BGESmallENV15,
                repository: "models--Xenova--bge-small-en-v1.5",
                upstream: "Xenova/bge-small-en-v1.5",
                model_file: "onnx/model.onnx",
                label: "BGE-small",
                query_instruction: Some(QUERY_INSTRUCTION),
            },
            Self::BgeBaseQ => DenseModelSpec {
                model: EmbeddingModel::BGEBaseENV15Q,
                repository: "models--Qdrant--bge-base-en-v1.5-onnx-Q",
                upstream: "Qdrant/bge-base-en-v1.5-onnx-Q",
                model_file: "model_optimized.onnx",
                label: "BGE-base-Q",
                query_instruction: Some(QUERY_INSTRUCTION),
            },
            Self::GteBaseQ => DenseModelSpec {
                model: EmbeddingModel::GTEBaseENV15Q,
                repository: "models--Alibaba-NLP--gte-base-en-v1.5",
                upstream: "Alibaba-NLP/gte-base-en-v1.5",
                model_file: "onnx/model_quantized.onnx",
                label: "GTE-base-Q",
                query_instruction: None,
            },
            Self::MxbaiLargeQ => DenseModelSpec {
                model: EmbeddingModel::MxbaiEmbedLargeV1Q,
                repository: "models--mixedbread-ai--mxbai-embed-large-v1",
                upstream: "mixedbread-ai/mxbai-embed-large-v1",
                model_file: "onnx/model_quantized.onnx",
                label: "MXBAI-large-Q",
                query_instruction: Some(QUERY_INSTRUCTION),
            },
        }
    }

    /// Stable short label for benchmark reports.
    pub fn label(self) -> &'static str {
        self.spec().label
    }
}

impl fmt::Display for DenseModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self {
            Self::BgeSmall => "bge-small",
            Self::BgeBaseQ => "bge-base-q",
            Self::GteBaseQ => "gte-base-q",
            Self::MxbaiLargeQ => "mxbai-large-q",
        };
        formatter.write_str(value)
    }
}

/// CPU-local one-vector encoder selected for a benchmark run.
pub struct LocalDenseEncoder {
    model: TextEmbedding,
    model_id: String,
    query_instruction: Option<&'static str>,
}

impl LocalDenseEncoder {
    /// Load the encoder, downloading its ONNX artifacts into `cache_dir` on the
    /// first run and reusing them offline thereafter.
    ///
    /// # Errors
    ///
    /// Returns an error when artifacts cannot be acquired or ONNX Runtime
    /// cannot initialize the model.
    pub fn load(choice: DenseModel, cache_dir: PathBuf, threads: usize) -> Result<Self> {
        let spec = choice.spec();
        let revision_path = cache_dir.join(spec.repository).join("refs/main");
        let options = TextInitOptions::new(spec.model)
            .with_cache_dir(cache_dir)
            .with_max_length(512)
            .with_intra_threads(threads.max(1))
            .with_show_download_progress(true);
        let model = TextEmbedding::try_new(options)
            .with_context(|| format!("loading {} ONNX encoder", spec.label))?;
        let revision = std::fs::read_to_string(&revision_path)
            .with_context(|| format!("reading model revision from {}", revision_path.display()))?;
        let revision = revision.trim();
        anyhow::ensure!(
            !revision.is_empty(),
            "{} cache has an empty revision",
            spec.label
        );
        let instruction = if spec.query_instruction.is_some() {
            "retrieval-query-instruction-v1"
        } else {
            "no-query-instruction"
        };
        let model_id = format!(
            "{}@{revision}:{}:fastembed-5.17.4:max512:{instruction}",
            spec.upstream, spec.model_file
        );
        Ok(Self {
            model,
            model_id,
            query_instruction: spec.query_instruction,
        })
    }
}

impl DenseEncoder for LocalDenseEncoder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError> {
        self.model
            .embed(texts, None)
            .map_err(|error| SemanticError::Backend(error.to_string()))
    }

    fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError> {
        let instructed = self.query_instruction.map_or_else(
            || query.to_owned(),
            |instruction| format!("{instruction}{query}"),
        );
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

const BGE_M3_REPOSITORY: &str = "models--gpahal--bge-m3-onnx-int8";
const BGE_M3_CONFIGURATION: &str =
    "model_quantized.onnx:fastembed-5.17.4:max512:mean-maxsim-v1:no-query-instruction";

/// CPU-local BGE-M3 multi-vector encoder for the ColBERT-style experiment.
pub struct BgeM3LateEncoder {
    model: Bgem3Embedding,
    model_id: String,
}

impl BgeM3LateEncoder {
    /// Load the quantized joint encoder and record the exact acquired snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error when artifacts cannot be acquired, their revision is
    /// missing, or ONNX Runtime cannot initialize the model.
    pub fn load(cache_dir: PathBuf, threads: usize) -> Result<Self> {
        let revision_path = cache_dir.join(BGE_M3_REPOSITORY).join("refs/main");
        let options = Bgem3InitOptions::new(Bgem3Model::BGEM3Q)
            .with_cache_dir(cache_dir)
            .with_max_length(512)
            .with_intra_threads(threads.max(1))
            .with_show_download_progress(true);
        let model = Bgem3Embedding::try_new(options).context("loading BGE-M3 INT8 ONNX encoder")?;
        let revision = std::fs::read_to_string(&revision_path)
            .with_context(|| format!("reading model revision from {}", revision_path.display()))?;
        let revision = revision.trim();
        anyhow::ensure!(!revision.is_empty(), "BGE-M3 cache has an empty revision");
        let model_id = format!("gpahal/bge-m3-onnx-int8@{revision}:{BGE_M3_CONFIGURATION}");
        Ok(Self { model, model_id })
    }
}

impl LateInteractionEncoder for BgeM3LateEncoder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<TokenMatrix>, SemanticError> {
        self.model
            .embed(texts, None)
            .map(|output| output.colbert)
            .map_err(|error| SemanticError::Backend(error.to_string()))
    }

    fn encode_query(&mut self, query: &str) -> Result<TokenMatrix, SemanticError> {
        let mut matrices = self
            .model
            .embed([query], None)
            .map(|output| output.colbert)
            .map_err(|error| SemanticError::Backend(error.to_string()))?;
        if matrices.len() != 1 {
            return Err(SemanticError::VectorCount {
                expected: 1,
                actual: matrices.len(),
            });
        }
        matrices.pop().ok_or(SemanticError::VectorCount {
            expected: 1,
            actual: 0,
        })
    }
}
