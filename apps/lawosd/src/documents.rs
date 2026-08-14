//! Daemon-owned immutable document compilation and inference preparation.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lawdoc::{CleanOptions, CleanedText, LawDocument, LegalGraph};
use lawevidence::schema::STRUCTURED_ANSWER_SYSTEM;
use lawevidence::{AnswerOptions, CompileOptions, CoverageMode, evidence_address};
use lawos_protocol::{
    DocumentHandle, DocumentId, EvidenceContext, EvidenceCoverage, EvidenceItem, ExecutionIntent,
    PreparationMetrics, SubmissionControl,
};
use lawprompt::PromptCompiler;
use lawsearch::analyze::AnalyzeOptions;
use lawsearch::{DenseEncoder, DenseIndex, Index, SemanticError};
use lawtoken::LawTokenizer;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::scheduler::SubmissionRequest;

static TEMP_ARTIFACT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Public result of compiling or mounting one immutable source.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DocumentReceipt {
    /// Opaque capability used for later inference requests.
    pub handle: DocumentHandle,
    /// Stable identity derived from the exact source bytes.
    pub document_id: DocumentId,
    /// Number of addressable nodes, excluding the synthetic root.
    pub node_count: usize,
}

struct CompiledDocument {
    document_id: DocumentId,
    _source_name: Option<String>,
    _source: String,
    cleaned: CleanedText,
    document: LawDocument,
    graph: LegalGraph,
    index: Index,
    dense_index: Option<DenseIndex>,
    _dense_cache_hit: bool,
    load_time: Duration,
    prepare_time: Duration,
}

/// Failure before a request is admitted to the inference scheduler.
#[derive(Debug, Error)]
pub enum DocumentError {
    /// A client supplied a handle not issued by this daemon process.
    #[error("unknown document handle {0}")]
    UnknownHandle(String),
    /// The document registry mutex was poisoned.
    #[error("document registry lock poisoned")]
    Poisoned,
    /// The mounted source could not be read as UTF-8 text.
    #[error("reading mounted document: {0}")]
    Read(#[from] std::io::Error),
    /// Filesystem mounting was not enabled for this daemon.
    #[error("document.mount is disabled; configure at least one --document-root")]
    MountDisabled,
    /// The requested path did not belong to an authorized mount root.
    #[error("mounted document is outside the configured document roots")]
    OutsideMountRoots,
    /// Canonical prompt construction refused the request.
    #[error("compiling daemon-owned prompt: {0}")]
    Prompt(#[from] lawprompt::CompileError),
    /// The canonical tokenizer could not be loaded.
    #[error("loading canonical tokenizer: {0}")]
    Tokenizer(#[source] anyhow::Error),
    /// The shared semantic encoder mutex was poisoned.
    #[error("semantic encoder lock poisoned")]
    SemanticPoisoned,
    /// Dense-index construction, validation, or query execution failed.
    #[error(transparent)]
    Semantic(#[from] SemanticError),
    /// A semantic retrieval search failed after document preparation.
    #[error("semantic retrieval failed: {0}")]
    SemanticSearch(#[source] lawsearch::SearchError),
    /// A persisted dense-index cache file could not be read or committed.
    #[error("dense-index cache I/O failed: {0}")]
    DenseCacheIo(#[source] std::io::Error),
}

struct DenseRuntime {
    encoder: Mutex<Box<dyn DenseEncoder + Send>>,
    model_id: String,
    index_cache_dir: PathBuf,
}

/// Thread-safe document registry and canonical prompt compiler owned by `lawosd`.
#[derive(Clone)]
pub struct DocumentService {
    documents: Arc<Mutex<HashMap<DocumentHandle, Arc<CompiledDocument>>>>,
    compiler: Arc<PromptCompiler>,
    answer_options: Arc<AnswerOptions>,
    mount_roots: Arc<Vec<PathBuf>>,
    dense_runtime: Option<Arc<DenseRuntime>>,
}

impl DocumentService {
    /// Creates a service pinned to one canonical tokenizer artifact.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer cannot be loaded or its added-token
    /// vocabulary cannot be safely escaped.
    pub fn load(tokenizer_path: &Path) -> Result<Self, DocumentError> {
        Self::load_with_options(tokenizer_path, AnswerOptions::default())
    }

    /// Creates a service with an explicitly frozen retrieval and evidence budget.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer or prompt escape vocabulary is invalid.
    pub fn load_with_options(
        tokenizer_path: &Path,
        answer_options: AnswerOptions,
    ) -> Result<Self, DocumentError> {
        let tokenizer = LawTokenizer::load(tokenizer_path).map_err(DocumentError::Tokenizer)?;
        let compiler = PromptCompiler::new(tokenizer)?;
        Ok(Self {
            documents: Arc::new(Mutex::new(HashMap::new())),
            compiler: Arc::new(compiler),
            answer_options: Arc::new(answer_options),
            mount_roots: Arc::new(Vec::new()),
            dense_runtime: None,
        })
    }

    /// Restricts `document.mount` to these daemon-visible filesystem roots.
    #[must_use]
    pub fn with_mount_roots(mut self, roots: Vec<PathBuf>) -> Self {
        self.mount_roots = Arc::new(roots);
        self
    }

    /// Enables dense-only semantic retrieval with content-addressed persisted
    /// indexes. Existing direct-address, definition, and exhaustive safety
    /// plans remain owned by the evidence router.
    #[must_use]
    pub fn with_dense_retrieval(
        mut self,
        encoder: impl DenseEncoder + Send + 'static,
        index_cache_dir: PathBuf,
    ) -> Self {
        let model_id = encoder.model_id().to_owned();
        self.dense_runtime = Some(Arc::new(DenseRuntime {
            encoder: Mutex::new(Box::new(encoder)),
            model_id,
            index_cache_dir,
        }));
        self
    }

    /// Compiles uploaded UTF-8 source and returns a content-addressed handle.
    ///
    /// # Errors
    ///
    /// Returns an error when document registry synchronization fails.
    pub fn compile(
        &self,
        source_text: String,
        source_name: Option<String>,
    ) -> Result<DocumentReceipt, DocumentError> {
        self.compile_measured(source_text, source_name, Duration::ZERO)
    }

    /// Reads and compiles a path in the daemon filesystem namespace.
    ///
    /// # Errors
    ///
    /// Returns an error when the path cannot be read as UTF-8 or compilation
    /// cannot commit the document to the registry.
    pub fn mount(&self, path: &Path) -> Result<DocumentReceipt, DocumentError> {
        if self.mount_roots.is_empty() {
            return Err(DocumentError::MountDisabled);
        }
        let load_started = Instant::now();
        let canonical_path = fs::canonicalize(path)?;
        let authorized = self.mount_roots.iter().any(|root| {
            fs::canonicalize(root)
                .is_ok_and(|canonical_root| canonical_path.starts_with(canonical_root))
        });
        if !authorized {
            return Err(DocumentError::OutsideMountRoots);
        }
        let source_text = fs::read_to_string(&canonical_path)?;
        let load_time = load_started.elapsed();
        self.compile_measured(
            source_text,
            Some(canonical_path.to_string_lossy().into_owned()),
            load_time,
        )
    }

    fn compile_measured(
        &self,
        source_text: String,
        source_name: Option<String>,
        load_time: Duration,
    ) -> Result<DocumentReceipt, DocumentError> {
        let digest = source_digest(source_text.as_bytes());
        let handle = DocumentHandle::new(format!("doc_{digest}"));
        let document_id = DocumentId(format!("sha256:{digest}"));

        if let Some(existing) = self
            .documents
            .lock()
            .map_err(|_| DocumentError::Poisoned)?
            .get(&handle)
            .cloned()
        {
            return Ok(receipt(&handle, &existing));
        }

        let prepare_started = Instant::now();
        let cleaned = lawdoc::clean(&source_text, &CleanOptions::default());
        let document = lawdoc::parse_cleaned(&cleaned);
        let graph = LegalGraph::build(&document);
        let index = Index::build(&document, &AnalyzeOptions::default());
        let (dense_index, dense_cache_hit) = if let Some(runtime) = &self.dense_runtime {
            let (dense, cache_hit) = runtime.load_or_build(&document, &document_id)?;
            (Some(dense), cache_hit)
        } else {
            (None, false)
        };
        let compiled = Arc::new(CompiledDocument {
            document_id: document_id.clone(),
            _source_name: source_name,
            _source: source_text,
            cleaned,
            document,
            graph,
            index,
            dense_index,
            _dense_cache_hit: dense_cache_hit,
            load_time,
            prepare_time: prepare_started.elapsed(),
        });
        let result = receipt(&handle, &compiled);
        self.documents
            .lock()
            .map_err(|_| DocumentError::Poisoned)?
            .insert(handle, compiled);
        Ok(result)
    }

    /// Retrieves evidence, compiles and tokenizes the prompt, and returns only
    /// daemon-authored scheduler input.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown handle, poisoned registry, or rejected
    /// canonical prompt compilation.
    pub fn prepare(
        &self,
        handle: &DocumentHandle,
        question: String,
        intent: ExecutionIntent,
        control: SubmissionControl,
    ) -> Result<SubmissionRequest, DocumentError> {
        let started = Instant::now();
        let compiled = self
            .documents
            .lock()
            .map_err(|_| DocumentError::Poisoned)?
            .get(handle)
            .cloned()
            .ok_or_else(|| DocumentError::UnknownHandle(handle.as_str().to_owned()))?;
        let options = AnswerOptions {
            compile: CompileOptions {
                document_id: compiled.document_id.0.clone(),
                system: STRUCTURED_ANSWER_SYSTEM.to_owned(),
                ..self.answer_options.compile.clone()
            },
            ..self.answer_options.as_ref().clone()
        };
        let answered = self.answer(&compiled, &question, &options)?;
        let included: Vec<_> = answered.package.included().collect();
        let qualifier_review_indices = included
            .iter()
            .enumerate()
            .filter_map(|(index, node)| {
                answered.package.unqualified.contains(node).then_some(index)
            })
            .collect();
        let evidence = included
            .into_iter()
            .filter_map(|node_id| {
                let node = compiled.document.node(node_id)?;
                let (raw_start, raw_end) = compiled.cleaned.raw_span(node.span);
                Some(EvidenceItem {
                    address: evidence_address(node),
                    heading: node.heading.clone(),
                    raw_start,
                    raw_end,
                    text: node.text.clone(),
                    prompt_text: Some(self.compiler.reserved().escape(&node.text).0),
                })
            })
            .collect();
        let evidence_context = EvidenceContext {
            coverage: match answered.package.coverage {
                CoverageMode::Focused => EvidenceCoverage::Focused,
                CoverageMode::Exhaustive => EvidenceCoverage::Exhaustive,
                CoverageMode::InsufficientCoverage => EvidenceCoverage::Insufficient,
            },
            // Qualifier omissions are citation-specific. Keeping them out of
            // this package-wide flag prevents an unrelated incomplete clause
            // from rejecting an otherwise clean, supported answer.
            requires_review: answered.package.coverage == CoverageMode::InsufficientCoverage,
            qualifier_review_indices,
        };
        Ok(SubmissionRequest {
            document_id: compiled.document_id.clone(),
            question,
            prompt_ids: answered.prompt.ids,
            evidence,
            evidence_context,
            preparation_metrics: PreparationMetrics {
                document_load_micros: Some(duration_micros(compiled.load_time)),
                document_prepare_micros: Some(duration_micros(compiled.prepare_time)),
                route_micros: Some(duration_micros(answered.timings.route)),
                retrieval_micros: Some(duration_micros(answered.timings.retrieval)),
                expansion_micros: Some(duration_micros(answered.timings.expansion)),
                prompt_compilation_micros: Some(duration_micros(answered.timings.compilation)),
                total_before_submit_micros: Some(duration_micros(started.elapsed())),
            },
            intent,
            control,
        })
    }

    fn answer(
        &self,
        compiled: &CompiledDocument,
        question: &str,
        options: &AnswerOptions,
    ) -> Result<lawevidence::Answered, DocumentError> {
        let (Some(dense_index), Some(runtime)) =
            (compiled.dense_index.as_ref(), self.dense_runtime.as_ref())
        else {
            return lawevidence::answer(
                &compiled.document,
                &compiled.graph,
                &compiled.index,
                question,
                &self.compiler,
                options,
            )
            .map_err(DocumentError::from);
        };
        let mut encoder = runtime
            .encoder
            .lock()
            .map_err(|_| DocumentError::SemanticPoisoned)?;
        lawevidence::answer_with_retriever(
            &compiled.document,
            &compiled.graph,
            question,
            &self.compiler,
            options,
            |query| {
                lawsearch::search_semantic(
                    dense_index,
                    &compiled.document,
                    query,
                    &options.analyze,
                    encoder.as_mut(),
                )
            },
        )
        .map_err(|error| match error {
            lawevidence::AnswerError::Retrieval(error) => DocumentError::SemanticSearch(error),
            lawevidence::AnswerError::Compile(error) => DocumentError::Prompt(error),
        })
    }
}

impl DenseRuntime {
    fn load_or_build(
        &self,
        document: &LawDocument,
        document_id: &DocumentId,
    ) -> Result<(DenseIndex, bool), DocumentError> {
        let path = self.cache_path(document_id);
        if let Some(index) = self.try_load(&path, document)? {
            return Ok((index, true));
        }

        // Serialize builds through the encoder session. Recheck after acquiring
        // the lock because another document-compilation thread may have filled
        // the same content-addressed cache while this thread waited.
        let mut encoder = self
            .encoder
            .lock()
            .map_err(|_| DocumentError::SemanticPoisoned)?;
        if let Some(index) = self.try_load(&path, document)? {
            return Ok((index, true));
        }
        let index = DenseIndex::build(document, encoder.as_mut())?;
        let bytes = index.to_bytes()?;
        atomic_write(&path, &bytes).map_err(DocumentError::DenseCacheIo)?;
        Ok((index, false))
    }

    fn try_load(
        &self,
        path: &Path,
        document: &LawDocument,
    ) -> Result<Option<DenseIndex>, DocumentError> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(DocumentError::DenseCacheIo(error)),
        };
        match DenseIndex::from_bytes(document, &self.model_id, &bytes) {
            Ok(index) => Ok(Some(index)),
            Err(error) => {
                eprintln!(
                    "ignoring invalid dense-index cache {}: {error}; rebuilding",
                    path.display()
                );
                Ok(None)
            }
        }
    }

    fn cache_path(&self, document_id: &DocumentId) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(b"lawos.dense-index-cache-key.v1\0");
        hasher.update(document_id.0.as_bytes());
        hasher.update([0]);
        hasher.update(self.model_id.as_bytes());
        let key = hex_digest(&hasher.finalize());
        self.index_cache_dir.join(format!("{key}.lawdense"))
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "dense-index cache path has no parent",
        )
    })?;
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "dense-index cache path has no UTF-8 file name",
            )
        })?;
    let sequence = TEMP_ARTIFACT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(
        ".{file_name}.tmp-{}-{sequence}",
        std::process::id()
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        fs::File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn receipt(handle: &DocumentHandle, compiled: &CompiledDocument) -> DocumentReceipt {
    DocumentReceipt {
        handle: handle.clone(),
        document_id: compiled.document_id.clone(),
        node_count: compiled.document.iter_nodes().count(),
    }
}

fn source_digest(source: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lawos.document.v1\0");
    hasher.update(source);
    hex_digest(&hasher.finalize())
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(64), |mut digest, byte| {
            write!(digest, "{byte:02x}").unwrap_or_else(|_| unreachable!());
            digest
        })
}

fn duration_micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}
