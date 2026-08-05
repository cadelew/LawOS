//! CUAD's labelled contracts, loaded with their offsets already checked.
//!
//! The labels are produced by `scripts/prep-cuad.py`, which converts CUAD's
//! character offsets to byte offsets and verifies each one by slicing it back out
//! of the contract. That conversion is not a formality: measured over the first
//! 60 contracts, **529 of 1604 labels** land at a different byte offset than
//! character offset, the largest by 180 bytes. Reading them as byte offsets would
//! silently misplace a third of the ground truth and blame the pipeline for the
//! resulting miss.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

/// A byte range in a contract.
pub type Span = (usize, usize);

/// What CUAD says about one clause category in one contract.
#[derive(Debug, Clone, Deserialize)]
pub struct Labelled {
    /// The category is genuinely absent from this contract.
    ///
    /// The only ground-truth absences available, and therefore the only honest
    /// test of the rule that a targeted miss may not become a claim of absence.
    pub impossible: bool,
    /// Byte ranges annotators marked as answering the category.
    pub spans: Vec<Vec<usize>>,
    /// The question a user would actually ask, from CUAD's `Details:` clause.
    ///
    /// Evaluating on the category name instead is a measurement error: a
    /// category name is a bag of the exact terms the clause uses, which flatters
    /// any lexical retriever and gives a graph built for multi-hop nothing to
    /// traverse.
    #[serde(default)]
    pub question: String,
}

impl Labelled {
    /// Spans as pairs.
    #[must_use]
    pub fn ranges(&self) -> Vec<Span> {
        self.spans
            .iter()
            .filter_map(|span| match span.as_slice() {
                [start, end] => Some((*start, *end)),
                _ => None,
            })
            .collect()
    }
}

/// One annotated contract.
#[derive(Debug, Clone, Deserialize)]
pub struct LabelledDocument {
    /// CUAD's title, which is also the `.txt` filename stem.
    pub title: String,
    /// Length of the contract in bytes, for bounds checking.
    pub text_bytes: usize,
    /// Categories, keyed by CUAD's name.
    pub categories: BTreeMap<String, Labelled>,
}

/// The labelled corpus.
#[derive(Debug, Clone, Deserialize)]
pub struct Corpus {
    /// Annotated contracts.
    pub documents: Vec<LabelledDocument>,
    /// How many annotations the prep script checked.
    pub labels_checked: usize,
    /// How many it rejected because the span did not slice back out.
    ///
    /// Reported rather than hidden. Silently dropping unmatched annotations
    /// inflates recall by removing the cases the pipeline handles worst.
    pub labels_mismatched: usize,
    /// How many `is_impossible` annotations were seen.
    pub impossible_labels: usize,
}

/// Why the corpus could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum CorpusError {
    /// The labels file is missing.
    #[error("no labels at {0}; run: ./.venv/bin/python scripts/prep-cuad.py --limit 60")]
    Missing(String),
    /// The labels file could not be read or parsed.
    #[error("could not read labels: {0}")]
    Unreadable(String),
}

impl Corpus {
    /// Load labels produced by `scripts/prep-cuad.py`.
    ///
    /// # Errors
    ///
    /// [`CorpusError::Missing`] when the file is absent, with the command that
    /// produces it; [`CorpusError::Unreadable`] on a malformed file.
    pub fn load(path: &Path) -> Result<Self, CorpusError> {
        if !path.exists() {
            return Err(CorpusError::Missing(path.display().to_string()));
        }
        let raw = std::fs::read_to_string(path)
            .map_err(|error| CorpusError::Unreadable(error.to_string()))?;
        serde_json::from_str(&raw).map_err(|error| CorpusError::Unreadable(error.to_string()))
    }

    /// The contract text for one document.
    ///
    /// # Errors
    ///
    /// [`CorpusError::Missing`] when the extracted `.txt` is absent.
    pub fn text(&self, directory: &Path, title: &str) -> Result<String, CorpusError> {
        let path = directory.join(format!("{title}.txt"));
        std::fs::read_to_string(&path).map_err(|_| CorpusError::Missing(path.display().to_string()))
    }

    /// Every `(document, category)` pair with at least one labelled span.
    pub fn answerable(&self) -> impl Iterator<Item = (&LabelledDocument, &str, &Labelled)> {
        self.documents.iter().flat_map(|document| {
            document
                .categories
                .iter()
                .filter(|(_, label)| !label.spans.is_empty())
                .map(move |(name, label)| (document, name.as_str(), label))
        })
    }

    /// Every `(document, category)` pair CUAD marks as genuinely absent.
    pub fn absent(&self) -> impl Iterator<Item = (&LabelledDocument, &str)> {
        self.documents.iter().flat_map(|document| {
            document
                .categories
                .iter()
                .filter(|(_, label)| label.impossible && label.spans.is_empty())
                .map(move |(name, _)| (document, name.as_str()))
        })
    }
}
