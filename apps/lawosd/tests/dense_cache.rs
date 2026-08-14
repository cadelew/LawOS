//! Persisted semantic-index restart and corruption regressions.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lawevidence::AnswerOptions;
use lawos_protocol::{ExecutionIntent, IdempotencyKey, SubmissionControl};
use lawosd::documents::DocumentService;
use lawosd::semantic::BgeBaseEncoder;
use lawsearch::{DenseEncoder, SemanticError};

const AGREEMENT: &str = "\
1. SERVICES
The Provider shall perform hosting services.
2. PAYMENT
Invoices are payable within thirty days.
3. CONFIDENTIALITY
Each party shall protect Confidential Information.
4. TRANSFER
Neither party may assign this Agreement without prior written consent.
5. NOTICES
Notices must be delivered by overnight courier.
6. TERM
The initial term is two years.
7. INSURANCE
The Provider shall maintain commercial liability insurance.
8. GOVERNING LAW
This Agreement is governed by Delaware law.
";
const REAL_CONTRACT: &str = include_str!(
    "../../../artifacts/corpus/CUAD_v1/full_contract_txt/CerenceInc_20191002_8-K_EX-10.4_11827494_EX-10.4_Intellectual Property Agreement.txt"
);

static TEMP_SEQUENCE: AtomicUsize = AtomicUsize::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "lawos-dense-cache-test-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create isolated cache directory");
        Self(path)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Calls {
    documents: AtomicUsize,
    queries: AtomicUsize,
}

struct CountingEncoder {
    id: String,
    calls: Arc<Calls>,
}

impl CountingEncoder {
    fn new(id: &str, calls: Arc<Calls>) -> Self {
        Self {
            id: id.to_owned(),
            calls,
        }
    }

    fn vector(text: &str) -> Vec<f32> {
        let folded = text.to_lowercase();
        if folded.contains("assign") || folded.contains("hand this contract over") {
            vec![4.0, 0.0, 0.0]
        } else if folded.contains("confidential") {
            vec![0.0, 4.0, 0.0]
        } else {
            vec![0.0, 0.0, 4.0]
        }
    }
}

impl DenseEncoder for CountingEncoder {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError> {
        self.calls.documents.fetch_add(1, Ordering::Relaxed);
        Ok(texts.iter().map(|text| Self::vector(text)).collect())
    }

    fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError> {
        self.calls.queries.fetch_add(1, Ordering::Relaxed);
        Ok(Self::vector(query))
    }
}

fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/tokenizer/qwen3-8b/tokenizer.json")
}

fn service(cache: &Path, calls: Arc<Calls>) -> DocumentService {
    DocumentService::load_with_options(
        &tokenizer(),
        AnswerOptions {
            max_seeds: 1,
            ..AnswerOptions::default()
        },
    )
    .expect("load document service")
    .with_dense_retrieval(
        CountingEncoder::new("counting-semantic-v1", calls),
        cache.to_path_buf(),
    )
}

fn prepare(service: &DocumentService, key: &str) -> lawosd::scheduler::SubmissionRequest {
    let receipt = service
        .compile(AGREEMENT.to_owned(), Some("agreement.txt".to_owned()))
        .expect("compile agreement");
    service
        .prepare(
            &receipt.handle,
            "Can a party hand this contract over to somebody else?".to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new(key),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 128,
            },
        )
        .expect("prepare semantic evidence")
}

fn artifact(cache: &Path) -> PathBuf {
    let entries: Vec<PathBuf> = fs::read_dir(cache)
        .expect("read cache directory")
        .map(|entry| entry.expect("cache entry").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "lawdense")
        })
        .collect();
    assert_eq!(entries.len(), 1, "one content-addressed artifact expected");
    entries[0].clone()
}

#[test]
fn a_restart_mounts_dense_vectors_without_reencoding_the_document() {
    let cache = TestDirectory::new();
    let calls = Arc::new(Calls::default());
    let first = service(&cache.0, Arc::clone(&calls));
    let request = prepare(&first, "dense-first");
    assert!(
        request
            .evidence
            .iter()
            .any(|item| item.text.contains("may assign this Agreement"))
    );
    assert_eq!(calls.documents.load(Ordering::Relaxed), 1);
    assert_eq!(calls.queries.load(Ordering::Relaxed), 1);
    drop(first);

    let restarted = service(&cache.0, Arc::clone(&calls));
    let request = prepare(&restarted, "dense-restarted");
    assert!(
        request
            .evidence
            .iter()
            .any(|item| item.text.contains("may assign this Agreement"))
    );
    assert_eq!(
        calls.documents.load(Ordering::Relaxed),
        1,
        "restart should mount the persisted vectors"
    );
    assert_eq!(calls.queries.load(Ordering::Relaxed), 2);
}

#[test]
fn a_corrupt_dense_cache_is_rebuilt_atomically() {
    let cache = TestDirectory::new();
    let calls = Arc::new(Calls::default());
    let first = service(&cache.0, Arc::clone(&calls));
    first
        .compile(AGREEMENT.to_owned(), Some("agreement.txt".to_owned()))
        .expect("build initial index");
    drop(first);
    assert_eq!(calls.documents.load(Ordering::Relaxed), 1);

    let path = artifact(&cache.0);
    let mut bytes = fs::read(&path).expect("read dense artifact");
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x80;
    fs::write(&path, bytes).expect("corrupt derived cache artifact");

    let restarted = service(&cache.0, Arc::clone(&calls));
    restarted
        .compile(AGREEMENT.to_owned(), Some("agreement.txt".to_owned()))
        .expect("rebuild corrupt index");
    assert_eq!(calls.documents.load(Ordering::Relaxed), 2);

    let stable = service(&cache.0, Arc::clone(&calls));
    stable
        .compile(AGREEMENT.to_owned(), Some("agreement.txt".to_owned()))
        .expect("mount rebuilt index");
    assert_eq!(
        calls.documents.load(Ordering::Relaxed),
        2,
        "atomically replaced artifact should survive the next restart"
    );
}

#[test]
#[ignore = "profiles the cached local BGE-base-Q model and writes a temporary derived index"]
fn profile_real_bge_base_cold_and_restart_mount() {
    let cache = TestDirectory::new();
    let model_cache =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/models/embeddings/fastembed");

    let cold_encoder = BgeBaseEncoder::load(model_cache.clone(), 4).expect("load BGE-base-Q");
    let cold_service = DocumentService::load(&tokenizer())
        .expect("load cold document service")
        .with_dense_retrieval(cold_encoder, cache.0.clone());
    let cold_started = std::time::Instant::now();
    cold_service
        .compile(REAL_CONTRACT.to_owned(), Some("cerence.txt".to_owned()))
        .expect("build real dense index");
    let cold = cold_started.elapsed();
    drop(cold_service);

    let warm_encoder = BgeBaseEncoder::load(model_cache, 4).expect("reload BGE-base-Q");
    let warm_service = DocumentService::load(&tokenizer())
        .expect("load restarted document service")
        .with_dense_retrieval(warm_encoder, cache.0.clone());
    let warm_started = std::time::Instant::now();
    let receipt = warm_service
        .compile(REAL_CONTRACT.to_owned(), Some("cerence.txt".to_owned()))
        .expect("mount persisted dense index");
    let warm = warm_started.elapsed();
    let prepared = warm_service
        .prepare(
            &receipt.handle,
            "Which state's law governs this agreement?".to_owned(),
            ExecutionIntent::local_contract_qa(),
            SubmissionControl {
                idempotency_key: IdempotencyKey::new("real-bge-restart"),
                queue_deadline_unix_ms: None,
                execution_deadline_unix_ms: None,
                max_output_tokens: 128,
            },
        )
        .expect("query mounted dense index");
    assert!(
        prepared
            .evidence
            .iter()
            .any(|item| item.text.contains("Laws of the State of Delaware")),
        "daemon semantic path should retrieve the governing-law provision"
    );
    let bytes = fs::metadata(artifact(&cache.0))
        .expect("dense artifact metadata")
        .len();
    println!(
        "BGE-base-Q document compile: cold {:.1} ms, restart {:.1} ms, artifact {:.1} KiB",
        cold.as_secs_f64() * 1000.0,
        warm.as_secs_f64() * 1000.0,
        f64::from(u32::try_from(bytes).unwrap_or(u32::MAX)) / 1024.0
    );
    assert!(
        warm < cold,
        "persisted mount should beat document re-encoding"
    );
}
