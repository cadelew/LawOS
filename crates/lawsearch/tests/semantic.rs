//! One-vector indexing, validation, and hybrid provenance.

use lawdoc::{CleanOptions, LawDocument};
use lawsearch::analyze::AnalyzeOptions;
use lawsearch::{
    DenseEncoder, DenseIndex, Index, LateInteractionEncoder, LateInteractionIndex, SemanticError,
    search_hybrid, search_hybrid_late_interaction, search_late_interaction, search_semantic,
};

const AGREEMENT: &str = "\
1.\nDEFINITIONS\n1.1\n\"Affiliate\" means any entity controlled by a Party.\n\
2.\nTRANSFER\n2.1\nAssignment. Neither Party may assign this Agreement without the prior written\n\
consent of the other Party.\n\
2.2\nConfidentiality. Each Party shall keep Confidential Information secret.\n";

fn document(raw: &str) -> LawDocument {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    lawdoc::parse_cleaned(&cleaned)
}

struct ConceptEncoder {
    id: String,
}

impl ConceptEncoder {
    fn new(id: &str) -> Self {
        Self { id: id.to_owned() }
    }

    fn vector(text: &str) -> Vec<f32> {
        let folded = text.to_lowercase();
        if folded.contains("assign") || folded.contains("hand this contract over") {
            vec![4.0, 0.0, 0.0]
        } else if folded.contains("confidential") || folded.contains("secret") {
            vec![0.0, 4.0, 0.0]
        } else {
            vec![0.0, 0.0, 4.0]
        }
    }
}

impl DenseEncoder for ConceptEncoder {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticError> {
        Ok(texts.iter().map(|text| Self::vector(text)).collect())
    }

    fn encode_query(&mut self, query: &str) -> Result<Vec<f32>, SemanticError> {
        Ok(Self::vector(query))
    }
}

struct ConceptLateEncoder {
    id: String,
}

impl ConceptLateEncoder {
    fn new(id: &str) -> Self {
        Self { id: id.to_owned() }
    }

    fn matrix(text: &str) -> Vec<Vec<f32>> {
        let folded = text.to_lowercase();
        let mut tokens = Vec::new();
        if folded.contains("assign") || folded.contains("hand this contract over") {
            tokens.push(vec![3.0, 0.0, 0.0]);
        }
        if folded.contains("consent") || folded.contains("permission") {
            tokens.push(vec![0.0, 3.0, 0.0]);
        }
        if folded.contains("confidential") || folded.contains("secret") {
            tokens.push(vec![0.0, 0.0, 3.0]);
        }
        if tokens.is_empty() {
            tokens.push(vec![1.0, 1.0, 1.0]);
        }
        tokens
    }
}

impl LateInteractionEncoder for ConceptLateEncoder {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn encode_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<Vec<f32>>>, SemanticError> {
        Ok(texts.iter().map(|text| Self::matrix(text)).collect())
    }

    fn encode_query(&mut self, query: &str) -> Result<Vec<Vec<f32>>, SemanticError> {
        Ok(Self::matrix(query))
    }
}

#[test]
fn a_paraphrase_ranks_the_semantic_clause_first() {
    let document = document(AGREEMENT);
    let mut encoder = ConceptEncoder::new("fixture-concepts-v1");
    let index = DenseIndex::build(&document, &mut encoder).expect("build dense index");

    let candidates = search_semantic(
        &index,
        &document,
        "Can the buyer hand this contract over to somebody else?",
        &AnalyzeOptions::default(),
        &mut encoder,
    )
    .expect("semantic search");
    let assignment = document.by_address("2.1").expect("2.1 exists").id;
    assert_eq!(
        candidates.first().map(|candidate| candidate.node_id),
        Some(assignment)
    );
    assert_eq!(
        candidates
            .first()
            .and_then(|candidate| candidate.semantic_rank),
        Some(0)
    );
    assert!(
        candidates
            .first()
            .and_then(|candidate| candidate.bm25_rank)
            .is_none()
    );
}

#[test]
fn hybrid_candidates_preserve_independent_retriever_provenance() {
    let document = document(AGREEMENT);
    let lexical = Index::build(&document, &AnalyzeOptions::default());
    let mut encoder = ConceptEncoder::new("fixture-concepts-v1");
    let dense = DenseIndex::build(&document, &mut encoder).expect("build dense index");

    let candidates = search_hybrid(
        &lexical,
        &dense,
        &document,
        "May a party assign this agreement?",
        &AnalyzeOptions::default(),
        &mut encoder,
    )
    .expect("hybrid search");
    let assignment = document.by_address("2.1").expect("2.1 exists").id;
    let candidate = candidates
        .iter()
        .find(|candidate| candidate.node_id == assignment)
        .expect("assignment candidate");
    assert!(candidate.bm25_rank.is_some());
    assert!(candidate.semantic_rank.is_some());
    assert!(candidate.semantic_score.is_some_and(|score| score > 0.99));
    assert!(!candidate.matched_terms.is_empty());
}

#[test]
fn definitions_do_not_compete_as_primary_dense_candidates() {
    let document = document(AGREEMENT);
    let definitions = document
        .iter_nodes()
        .filter(|node| node.node_type == lawdoc::NodeType::Definition)
        .count();
    assert!(definitions > 0, "fixture should contain a definition");

    let eligible = document
        .iter_nodes()
        .filter(|node| {
            node.node_type != lawdoc::NodeType::Definition && !node.text.trim().is_empty()
        })
        .count();
    let mut encoder = ConceptEncoder::new("fixture-concepts-v1");
    let index = DenseIndex::build(&document, &mut encoder).expect("build dense index");
    assert_eq!(index.node_count(), eligible);
    assert_eq!(index.dimension(), 3);
    assert_eq!(index.vector_bytes(), eligible * 3 * size_of::<f32>());
}

#[test]
fn an_encoder_identity_mismatch_is_rejected() {
    let document = document(AGREEMENT);
    let mut builder = ConceptEncoder::new("fixture-concepts-v1");
    let index = DenseIndex::build(&document, &mut builder).expect("build dense index");
    let mut other = ConceptEncoder::new("fixture-concepts-v2");
    let error = index
        .search(&document, "assignment", &mut other)
        .expect_err("different encoder identity must fail");
    assert!(matches!(error, SemanticError::ModelMismatch { .. }));
}

#[test]
fn a_stale_dense_index_is_rejected() {
    let original = document(AGREEMENT);
    let mut encoder = ConceptEncoder::new("fixture-concepts-v1");
    let index = DenseIndex::build(&original, &mut encoder).expect("build dense index");
    let amended = document(&format!("PREAMBLE\nAdded recital.\n{AGREEMENT}"));
    let error = index
        .search(&amended, "assignment", &mut encoder)
        .expect_err("stale index must fail");
    assert!(matches!(error, SemanticError::RevisionMismatch { .. }));
}

#[test]
fn late_interaction_rewards_a_node_covering_every_query_concept() {
    let document = document(AGREEMENT);
    let mut encoder = ConceptLateEncoder::new("fixture-late-concepts-v1");
    let index = LateInteractionIndex::build(&document, &mut encoder).expect("build late index");

    let candidates = search_late_interaction(
        &index,
        &document,
        "Can assignment happen without permission?",
        &AnalyzeOptions::default(),
        &mut encoder,
    )
    .expect("late-interaction search");
    let assignment = document.by_address("2.1").expect("2.1 exists").id;
    assert_eq!(candidates[0].node_id, assignment);
    assert_eq!(candidates[0].semantic_rank, Some(0));
    assert!(
        candidates[0]
            .semantic_score
            .is_some_and(|score| score > 0.99)
    );
    assert_eq!(index.dimension(), 3);
    assert!(index.token_count() >= index.node_count());
    assert_eq!(
        index.vector_bytes(),
        index.token_count() * index.dimension() * size_of::<f32>()
    );
}

#[test]
fn hybrid_late_interaction_retains_both_retriever_ranks() {
    let document = document(AGREEMENT);
    let lexical = Index::build(&document, &AnalyzeOptions::default());
    let mut encoder = ConceptLateEncoder::new("fixture-late-concepts-v1");
    let late = LateInteractionIndex::build(&document, &mut encoder).expect("build late index");

    let candidates = search_hybrid_late_interaction(
        &lexical,
        &late,
        &document,
        "May a party assign without consent?",
        &AnalyzeOptions::default(),
        &mut encoder,
    )
    .expect("hybrid late search");
    let assignment = document.by_address("2.1").expect("2.1 exists").id;
    let candidate = candidates
        .iter()
        .find(|candidate| candidate.node_id == assignment)
        .expect("assignment candidate");
    assert!(candidate.bm25_rank.is_some());
    assert!(candidate.semantic_rank.is_some());
}

#[test]
fn an_empty_late_interaction_query_is_rejected() {
    struct EmptyQueryEncoder(ConceptLateEncoder);

    impl LateInteractionEncoder for EmptyQueryEncoder {
        fn model_id(&self) -> &str {
            self.0.model_id()
        }

        fn encode_documents(
            &mut self,
            texts: &[String],
        ) -> Result<Vec<Vec<Vec<f32>>>, SemanticError> {
            self.0.encode_documents(texts)
        }

        fn encode_query(&mut self, _query: &str) -> Result<Vec<Vec<f32>>, SemanticError> {
            Ok(Vec::new())
        }
    }

    let document = document(AGREEMENT);
    let mut encoder = EmptyQueryEncoder(ConceptLateEncoder::new("fixture-late-empty-v1"));
    let index = LateInteractionIndex::build(&document, &mut encoder).expect("build late index");
    let error = index
        .search(&document, "assignment", &mut encoder)
        .expect_err("empty query token sequence must fail");
    assert!(matches!(
        error,
        SemanticError::EmptyTokenSequence { node: None }
    ));
}

#[test]
fn a_dense_index_round_trips_without_reencoding_documents() {
    let document = document(AGREEMENT);
    let mut encoder = ConceptEncoder::new("fixture-persisted-v1");
    let built = DenseIndex::build(&document, &mut encoder).expect("build dense index");
    let bytes = built.to_bytes().expect("serialize dense index");
    let mounted =
        DenseIndex::from_bytes(&document, encoder.model_id(), &bytes).expect("mount dense index");

    assert_eq!(mounted.model_id(), built.model_id());
    assert_eq!(mounted.dimension(), built.dimension());
    assert_eq!(mounted.node_count(), built.node_count());
    let built_hits = built
        .search(&document, "assignment", &mut encoder)
        .expect("search built index");
    let mounted_hits = mounted
        .search(&document, "assignment", &mut encoder)
        .expect("search mounted index");
    assert_eq!(mounted_hits, built_hits);
}

#[test]
fn a_corrupt_dense_index_checksum_is_rejected() {
    let document = document(AGREEMENT);
    let mut encoder = ConceptEncoder::new("fixture-corrupt-v1");
    let index = DenseIndex::build(&document, &mut encoder).expect("build dense index");
    let mut bytes = index.to_bytes().expect("serialize dense index");
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x01;

    let error = DenseIndex::from_bytes(&document, encoder.model_id(), &bytes)
        .expect_err("corruption must fail closed");
    assert_eq!(error, SemanticError::ArtifactChecksum);
}

#[test]
fn a_persisted_dense_index_is_bound_to_document_and_model() {
    let original = document(AGREEMENT);
    let mut encoder = ConceptEncoder::new("fixture-bound-v1");
    let index = DenseIndex::build(&original, &mut encoder).expect("build dense index");
    let bytes = index.to_bytes().expect("serialize dense index");

    let model_error = DenseIndex::from_bytes(&original, "fixture-bound-v2", &bytes)
        .expect_err("different model must fail");
    assert!(matches!(model_error, SemanticError::ModelMismatch { .. }));

    let amended = document(&format!("PREAMBLE\nAdded recital.\n{AGREEMENT}"));
    let revision_error = DenseIndex::from_bytes(&amended, encoder.model_id(), &bytes)
        .expect_err("different document must fail");
    assert!(matches!(
        revision_error,
        SemanticError::RevisionMismatch { .. }
    ));
}
