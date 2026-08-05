//! Pure domain model for `LawOS`.
//!
//! This crate owns business vocabulary and invariants. It deliberately excludes
//! async runtimes, databases, transport schemas, filesystem access, and model
//! backends so its behavior stays deterministic and inexpensive to test.

pub mod job;
