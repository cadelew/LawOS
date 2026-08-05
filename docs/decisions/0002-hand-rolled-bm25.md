# ADR 0002: Hand-Roll BM25, Keep Tantivy as a Differential Oracle

- Status: accepted
- Date: 2026-08-01

## Context

Plan §13.1 recommends "Tantivy or another Rust-native Lucene-style engine for
BM25 and positional phrase search". Taking that literally at Unit 6 would have
meant learning tantivy's API rather than information retrieval, and would have
put the scoring function behind a wall at exactly the point where this corpus
breaks its assumptions.

Two properties of the corpus made that wall a problem rather than a convenience:

1. **BM25's `N` is a count of documents, and here the documents are the nodes of
   a single contract.** `N` is in the dozens, and terms like `Agreement`,
   `Party`, and `shall` appear in genuinely every one of them. The textbook
   Robertson IDF returns a *negative* value at `df == N`, which ranks a node
   containing the query term below one that lacks it. Nothing errors; the
   ranking simply inverts for the most common legal vocabulary.

2. **The analyzer is where the domain knowledge lives.** `12.4(b)(ii)` must
   survive as one term, `Affiliate` must stay distinguishable from `affiliate`,
   and `not` must never be a stopword. Every one of those contradicts a
   general-purpose analyzer's defaults, and each failure is silent.

Unit 4 had also established the pattern that made a second implementation
valuable: the Unit 2 parity harness compared the Rust `tokenizers` crate against
Python bindings *over that same crate* and passed 36/36, catching nothing but
version drift. Pointed at llama.cpp — which shares no code — the same harness
found a real divergence on its first run.

## Decision

Write the inverted index, BM25 scoring, and positional phrase search by hand in
`crates/lawsearch`, with no runtime dependency on a search engine.

Take `tantivy` as a **dev-dependency only**, used exclusively as a differential
oracle in `tests/differential.rs`. It must never appear on the production path.

The differential asserts neither score equality nor rank equality. Tantivy's
analyzer is deliberately not this one, so both would be false. It asserts that
every top-hit disagreement is either a near-tie within tantivy's own
length-quantization error, or a query the two analyzers provably tokenize
differently. Anything else fails.

## Consequences

- The single-document IDF problem was found and fixed deliberately rather than
  inherited. `lawsearch::bm25::idf` uses the `+1` smoothed Lucene variant and
  documents why clamping a negative value would have been worse.
- Corpus statistics (`N`, `avgdl`, `doc_freq`) describe the pool actually being
  scored. A wrapped engine would have computed them over everything indexed, and
  the discrepancy would not have been visible.
- The differential found seven disagreements on its first run over 200 queries.
  Two were bugs here; the rest are documented policy differences. That triage is
  recorded in the test's own doc comment, so it survives as the justification
  rather than as folklore.
- The near-tie tolerance is derived from tantivy's `fieldnorm/code.rs` lookup
  table — one byte per field length, exact to 40 and bucketed to ~11% for nodes
  of a few hundred tokens — rather than from the margins the current fixture
  produces. A threshold fitted to observed margins would drift into meaninglessness
  the first time the corpus changed.
- No memory-mapping, no on-disk index, no segment merging. Those are real reasons
  to adopt tantivy later, and none of them is exercised by a single mounted
  document.
- Switching to tantivy for the production path remains open. The differential is
  precisely the harness that would make that migration checkable, and its value
  goes up rather than down if the decision is revisited.

## Revisit trigger

Corpus size outgrows in-memory indexes, or the `.lawdoc` package format (plan
§8.14) requires memory-mapped, copy-on-write index files. At that point the
question is whether tantivy's analyzer can be configured to preserve legal
identifiers, capitalization, and negation — and the differential test already
answers it.
