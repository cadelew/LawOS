//! Contract structure recovery for `LawOS`.
//!
//! # What this is for
//!
//! Turning contract text into a tree of addressable provisions. Text extraction
//! is a solved, vendored problem; recovering `12.4(b)(ii)` from the result is
//! not, and it is the part the product depends on.
//!
//! # Pipeline
//!
//! ```text
//! raw text  ->  clean  ->  classify lines  ->  build tree  ->  LawDocument
//! ```
//!
//! [`clean`] strips page furniture and repairs hyphenation, recording enough to
//! map any cleaned offset back to a raw one. [`parse`] classifies each line and
//! assembles the tree.
//!
//! # Fidelity
//!
//! Every node carries the byte range it came from, and cleaning is reversible
//! through [`clean::CleanedText::to_raw_offset`]. A citation that cannot be
//! shown against the original document is not a citation.

pub mod address;
pub mod clean;
pub mod graph;
pub mod ir;
pub mod parse;

pub use address::{AddressPart, Enumerator, LegalAddress};
pub use clean::{CleanOptions, CleanedText, RemovalReason, clean};
pub use graph::{Edge, EdgeKind, Extraction, LegalGraph, Target};
pub use ir::{DocumentNode, LawDocument, NodeId, NodeType};
pub use parse::{ParseOptions, parse, parse_cleaned};
