//! Can a piece of a node's text be located in the document it came from?
//!
//! Every citation depends on yes. Unit 5 proved the *tree* is right; these tests
//! ask whether the coordinates attached to it are, which is a separate question
//! and was not previously asserted.
//!
//! Three coordinate systems are in play, and each hop can silently drift:
//!
//! ```text
//! node.text offset  ->  cleaned offset  ->  raw offset
//!                   ^                   ^
//!            DocumentNode::source   CleanedText::to_raw_offset
//! ```
//!
//! The second hop has been tested since Unit 5. The first did not exist: node
//! text is rebuilt from trimmed lines rather than sliced from the source, so the
//! two coordinate systems diverge line by line. This is the same class of bug as
//! Unit 2's char-versus-byte offsets — no error anywhere, just citations that
//! point at the wrong text.

use lawdoc::{CleanOptions, CleanedText, LawDocument};

const CLEAN: &str = include_str!("fixtures/clean_agreement.txt");
const EXTRACTED: &str = include_str!("fixtures/extracted_agreement.txt");
const REAL: &str = include_str!("fixtures/real_extraction.txt");

fn build(raw: &str) -> (CleanedText, LawDocument) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    (cleaned, doc)
}

/// A node's span must actually contain the text the node claims.
///
/// Fails today on sections whose heading was recovered from the following line:
/// `take_following_heading` consumes that line and takes its remainder as the
/// node's body, but the node keeps the span of the bare number line above it. On
/// `real_extraction.txt` six sections end up with a three-byte span — `"3.1"` —
/// standing in for a 240-byte provision. A citation built from that span shows a
/// section number instead of the clause.
#[test]
fn node_spans_cover_their_own_text() {
    for (name, raw) in [("clean", CLEAN), ("extracted", EXTRACTED), ("real", REAL)] {
        let (cleaned, doc) = build(raw);
        for node in doc.iter_nodes() {
            if node.text.is_empty() {
                continue;
            }
            let span_len = node.span.1 - node.span.0;
            assert!(
                span_len >= node.text.len(),
                "{name}: {} at {} has a {span_len}-byte span for {}-byte text: {:?}",
                node.id,
                node.address,
                node.text.len(),
                &cleaned.text[node.span.0..node.span.1],
            );
        }
    }
}

/// Every word of every node must be findable at the offset the map reports.
///
/// This is the property Unit 6's postings rest on. Term positions are discovered
/// by analyzing `node.text`; unless those offsets translate exactly, every
/// posting in the index points somewhere else in the document.
#[test]
fn text_offsets_map_back_to_cleaned_source() {
    for (name, raw) in [("clean", CLEAN), ("extracted", EXTRACTED), ("real", REAL)] {
        let (cleaned, doc) = build(raw);
        for node in doc.iter_nodes() {
            for (offset, word) in word_offsets(&node.text) {
                let mapped = node.to_cleaned_offset(offset);
                let end = mapped + word.len();
                assert!(
                    end <= cleaned.text.len(),
                    "{name}: {} mapped {offset} past end of source",
                    node.id,
                );
                assert_eq!(
                    &cleaned.text[mapped..end],
                    word,
                    "{name}: {} at {}: text offset {offset} ({word:?}) mapped to {mapped}",
                    node.id,
                    node.address,
                );
            }
        }
    }
}

/// The two hops must compose: node text offset through to original bytes.
///
/// Tested separately from the hop above because a map can be self-consistent and
/// still land in the wrong place once cleaning's own removals are applied.
///
/// Both endpoints are mapped rather than mapping the start and adding the word's
/// length. A word repaired across a line break — `non-\nexclusive` becoming
/// `non-exclusive` — occupies *more* bytes in the raw source than in the cleaned
/// text, so a length computed in one coordinate system is meaningless in the
/// other. That is the same mistake, one level up, as reading a byte offset as a
/// character offset.
///
/// For the same reason the comparison is up to line-break artifacts: hyphenation
/// repair is deliberately lossy, and requiring byte equality would be requiring
/// cleaning not to have happened. Either repair outcome is accepted, because
/// which one applies is a documented heuristic over `COMPOUND_PREFIXES` —
/// `non-\nexclusive` keeps its hyphen, `indemni-\nfication` loses it — and the
/// raw bytes alone do not say which.
#[test]
fn text_offsets_compose_through_cleaning_to_raw_source() {
    let (cleaned, doc) = build(REAL);
    for node in doc.iter_nodes() {
        for (offset, word) in word_offsets(&node.text) {
            let cleaned_range = node.cleaned_span((offset, offset + word.len()));
            let (start, end) = cleaned.raw_span(cleaned_range);
            assert!(end <= REAL.len(), "{} mapped past end of raw", node.id);
            assert!(start <= end, "{} produced an inverted raw range", node.id);

            let raw = &REAL[start..end];
            let kept_hyphen = raw.replace('\n', "");
            let dropped_hyphen = raw.replace("-\n", "").replace('\n', "");
            assert!(
                kept_hyphen == word || dropped_hyphen == word,
                "{} at {}: {word:?} resolved to raw {start}..{end} = {raw:?}",
                node.id,
                node.address,
            );
        }
    }
}

/// The map must be monotonic, or a range can invert and panic on slicing.
#[test]
fn source_checkpoints_are_ascending_in_both_coordinates() {
    for (name, raw) in [("clean", CLEAN), ("extracted", EXTRACTED), ("real", REAL)] {
        let (_, doc) = build(raw);
        for node in doc.iter_nodes() {
            for pair in node.source.windows(2) {
                let [(text_a, src_a), (text_b, src_b)] = pair else {
                    continue;
                };
                assert!(
                    text_a < text_b && src_a < src_b,
                    "{name}: {} checkpoints out of order: {pair:?}",
                    node.id,
                );
            }
        }
    }
}

/// A node with text must carry at least one checkpoint.
///
/// Without this, an empty map silently degrades to "offset 0" for every lookup,
/// which produces plausible-looking citations that all point at the same place.
#[test]
fn every_node_with_text_has_a_source_map() {
    for (name, raw) in [("clean", CLEAN), ("extracted", EXTRACTED), ("real", REAL)] {
        let (_, doc) = build(raw);
        for node in doc.iter_nodes() {
            assert_eq!(
                node.text.is_empty(),
                node.source.is_empty(),
                "{name}: {} at {} has text {:?} but source map {:?}",
                node.id,
                node.address,
                node.text.len(),
                node.source.len(),
            );
        }
    }
}

/// Byte offsets of each whitespace-delimited word, skipping any that would split
/// a character boundary check later.
fn word_offsets(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.split_whitespace()
        .scan(0usize, move |cursor, word| {
            let found = text[*cursor..].find(word).map(|rel| *cursor + rel)?;
            *cursor = found + word.len();
            Some((found, word))
        })
        .collect::<Vec<_>>()
        .into_iter()
}

/// Mapping cleaned to raw and back must return the offset it started from.
///
/// Only this direction round-trips exactly. Cleaned offsets all name bytes that
/// survived, so each has a raw origin and that origin maps home again. The other
/// direction cannot: raw offsets inside a removed header have no cleaned
/// counterpart, which is why `to_cleaned_offset` clamps rather than interpolates.
#[test]
fn cleaned_offsets_survive_a_round_trip_through_raw() {
    for (name, raw) in [("clean", CLEAN), ("extracted", EXTRACTED), ("real", REAL)] {
        let (cleaned, _) = build(raw);
        for offset in 0..=cleaned.text.len() {
            if !cleaned.text.is_char_boundary(offset) {
                continue;
            }
            let round_tripped = cleaned.to_cleaned_offset(cleaned.to_raw_offset(offset));
            assert_eq!(
                round_tripped, offset,
                "{name}: cleaned offset {offset} came back as {round_tripped}",
            );
        }
    }
}

/// A raw offset must never resolve past the retained text that follows it.
///
/// This is the property that keeps a labelled span from picking up the next
/// provision. Interpolating blindly from the last checkpoint would run a raw
/// offset that sits inside a deleted running header straight into the section
/// after it, and the resulting quote would be attributed to the wrong address.
#[test]
fn raw_offsets_in_removed_regions_clamp_instead_of_overshooting() {
    let (cleaned, _) = build(REAL);
    assert!(
        !cleaned.removed.is_empty(),
        "the fixture must exercise removal for this test to mean anything",
    );

    for removed in &cleaned.removed {
        let start = cleaned.to_cleaned_offset(removed.raw_offset);
        let end = cleaned.to_cleaned_offset(removed.raw_offset + removed.text.len());
        assert!(start <= end, "removed line inverted: {start}..{end}");
        assert!(
            end <= cleaned.text.len(),
            "removed line at raw {} mapped past the cleaned text",
            removed.raw_offset,
        );
        // The deleted bytes have no cleaned counterpart, so the whole removed
        // line must collapse to a point rather than spanning real provision text.
        assert!(
            cleaned.text[start..end].trim().is_empty(),
            "removed line at raw {} resolved onto retained text {:?}",
            removed.raw_offset,
            &cleaned.text[start..end],
        );
    }
}

/// The span helper must never invert, whatever it is handed.
#[test]
fn cleaned_spans_are_ordered_and_in_bounds() {
    let (cleaned, _) = build(REAL);
    for (start, end) in [(0, 0), (0, REAL.len()), (REAL.len(), 0), (usize::MAX, 0)] {
        let (a, b) = cleaned.cleaned_span((start, end));
        assert!(a <= b, "({start}, {end}) inverted to ({a}, {b})");
        assert!(
            b <= cleaned.text.len(),
            "({start}, {end}) ran out of bounds"
        );
    }
}
