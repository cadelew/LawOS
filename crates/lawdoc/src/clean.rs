//! Repairing the damage PDF extraction does to contract text.
//!
//! Extractors emit what is on the page, which is not the same as what the
//! document says. Every page carries a header, a footer, a page number, and
//! often a Bates stamp; a paragraph broken across a page boundary comes back
//! with that furniture wedged into the middle of a sentence; and a word split
//! across two lines comes back hyphenated.
//!
//! None of that is present in a clean text corpus, which is exactly why a parser
//! developed only against clean text falls over on the first real document.
//!
//! Cleaning has to be reversible in one direction: every byte of output must map
//! back to a byte of input, or a citation cannot be shown to a human.

/// Cleaned text plus the mapping back to the original bytes.
#[derive(Debug, Clone)]
pub struct CleanedText {
    /// The cleaned text. All parsing runs against this.
    pub text: String,
    /// Ascending `(cleaned_offset, raw_offset)` checkpoints.
    ///
    /// One entry per retained line rather than per byte: within a line the two
    /// coordinate systems advance together, so interpolating from the line start
    /// is exact rather than approximate.
    ///
    /// With one exception, which is why this is not simply per line: repairing a
    /// hyphen splices bytes from the *next* raw line into the middle of this
    /// one, and from that point the offsets diverge. Each repair therefore adds
    /// an interior checkpoint at the join. Without it, every quotation after a
    /// repaired hyphen resolves a byte or two off — enough to cite `non-\nexclusive`
    /// where the document says `non-exclusive,`.
    checkpoints: Vec<(usize, usize)>,
    /// Lines dropped as page furniture, with their raw text, for audit.
    pub removed: Vec<RemovedLine>,
    /// Line joins performed to repair hyphenation.
    pub rejoined: Vec<RejoinedWord>,
}

/// A line removed during cleaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedLine {
    /// Byte offset in the raw source.
    pub raw_offset: usize,
    /// The removed text, verbatim.
    pub text: String,
    /// Why it was removed.
    pub reason: RemovalReason,
}

/// Why a line was treated as furniture rather than content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemovalReason {
    /// Appeared identically on many pages: a running header or footer.
    RepeatedAcrossPages,
    /// Matched a page-number shape such as `Page 3 of 47` or `- 12 -`.
    PageNumber,
    /// Matched a Bates stamp such as `ABC-0001234`.
    BatesStamp,
    /// A form-feed or explicit page break marker.
    PageBreak,
}

/// A hyphenated word rejoined across a line break.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejoinedWord {
    /// Offset in the cleaned text where the rejoined word begins.
    pub cleaned_offset: usize,
    /// The result, e.g. `indemnification` or `non-compete`.
    pub word: String,
    /// Whether the hyphen was kept.
    pub kept_hyphen: bool,
}

/// Knobs for [`clean`].
#[derive(Debug, Clone)]
pub struct CleanOptions {
    /// Drop lines repeating at least this many times. Zero disables it.
    ///
    /// Three is deliberately conservative. A two-occurrence threshold would eat
    /// legitimately repeated short lines — `Buyer:` and `Seller:` in a signature
    /// block, or a term repeated in a schedule.
    pub repeat_threshold: usize,
    /// Only consider lines this short as repeated furniture.
    ///
    /// Long repeated text is more likely a genuinely duplicated clause, which is
    /// itself legally meaningful and must not be silently deleted.
    pub max_furniture_len: usize,
    /// Rejoin words hyphenated across a line break.
    pub repair_hyphenation: bool,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            repeat_threshold: 3,
            max_furniture_len: 80,
            repair_hyphenation: true,
        }
    }
}

/// Prefixes where a line-break hyphen is part of the word, not a soft break.
///
/// Extraction cannot distinguish `indemnifi-\ncation` (drop the hyphen) from
/// `non-\ncompete` (keep it), because both are a hyphen at end of line. Without
/// a dictionary the best available signal is that legal drafting builds
/// compounds from a small, stable set of prefixes.
///
/// This is a heuristic and it will be wrong sometimes. Every decision is
/// recorded in [`CleanedText::rejoined`] so the error is auditable rather than
/// invisible.
const COMPOUND_PREFIXES: &[&str] = &[
    "non", "pre", "post", "anti", "co", "counter", "cross", "ex", "inter", "intra", "multi",
    "over", "pro", "quasi", "re", "self", "semi", "sub", "super", "trans", "ultra", "under",
    "well",
];

impl CleanedText {
    /// Map a cleaned-text offset back to its raw-source offset.
    ///
    /// Used whenever a citation has to be shown against the original document.
    #[must_use]
    pub fn to_raw_offset(&self, cleaned: usize) -> usize {
        // Last checkpoint at or before `cleaned`.
        let index = self
            .checkpoints
            .partition_point(|&(c, _)| c <= cleaned)
            .saturating_sub(1);
        let (checkpoint_cleaned, checkpoint_raw) =
            self.checkpoints.get(index).copied().unwrap_or((0, 0));
        checkpoint_raw + (cleaned - checkpoint_cleaned)
    }

    /// The raw text a cleaned byte range came from.
    #[must_use]
    pub fn raw_span(&self, span: (usize, usize)) -> (usize, usize) {
        (self.to_raw_offset(span.0), self.to_raw_offset(span.1))
    }

    /// Map a raw-source offset forward into the cleaned text.
    ///
    /// The inverse of [`Self::to_raw_offset`], and unlike it, not a bijection.
    /// Cleaning deletes bytes: an offset inside a removed running header has no
    /// cleaned counterpart at all, and one inside a repaired hyphen points at
    /// bytes that were spliced away. Those are clamped to the start of the next
    /// retained region rather than allowed to run past it, so the result is
    /// always a valid index into [`Self::text`] — never an interpolation into a
    /// gap, which would land inside the *following* provision and attribute text
    /// to the wrong section.
    ///
    /// # Why this is needed
    ///
    /// Any labelled corpus indexes the original document. CUAD's annotations are
    /// raw byte ranges, while every provision this crate produces is in cleaned
    /// coordinates. Going only one way means a labelled span can be *located*
    /// against a provision but its text can never be *quoted* from one: the raw
    /// slice still contains the page furniture and the broken hyphens that
    /// cleaning removed, so it is not a substring of the provision it came from
    /// and no exact-quote check can pass on it.
    #[must_use]
    pub fn to_cleaned_offset(&self, raw: usize) -> usize {
        let index = self
            .checkpoints
            .partition_point(|&(_, r)| r <= raw)
            .saturating_sub(1);
        let (checkpoint_cleaned, checkpoint_raw) =
            self.checkpoints.get(index).copied().unwrap_or((0, 0));
        let ceiling = self
            .checkpoints
            .get(index + 1)
            .map_or(self.text.len(), |&(next_cleaned, _)| next_cleaned);
        (checkpoint_cleaned + raw.saturating_sub(checkpoint_raw))
            .min(ceiling)
            .min(self.text.len())
    }

    /// The cleaned text a raw byte range maps onto.
    #[must_use]
    pub fn cleaned_span(&self, span: (usize, usize)) -> (usize, usize) {
        let start = self.to_cleaned_offset(span.0);
        (start, self.to_cleaned_offset(span.1).max(start))
    }
}

/// Strip page furniture and repair hyphenation.
#[must_use]
pub fn clean(raw: &str, options: &CleanOptions) -> CleanedText {
    let lines = split_lines_with_offsets(raw);

    // Frequency pass. Only exact repeats of short lines count, so a running
    // header is caught but a repeated clause is not.
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    if options.repeat_threshold > 0 {
        for (_, line) in &lines {
            let trimmed = line.trim();
            if !trimmed.is_empty() && trimmed.len() <= options.max_furniture_len {
                *counts.entry(trimmed).or_default() += 1;
            }
        }
    }

    let mut kept: Vec<(usize, String)> = Vec::new();
    let mut removed = Vec::new();

    for (raw_offset, line) in &lines {
        let trimmed = line.trim();

        // Structure is never furniture. This guard is not defensive coding; it
        // fixes a failure observed on real extractions.
        //
        // Extractors routinely put a section number on its own line, separate
        // from its heading and body. `(a)` then appears once per subsection —
        // dozens of times in a definitions article — and the repeat detector
        // reads that as a running header and deletes every one of them. `1.`
        // is worse: it is caught by the page-number rule outright.
        //
        // The result is a document whose numbering has been silently removed,
        // which is indistinguishable from a document that never had any.
        let reason = if looks_structural(trimmed) {
            None
        } else if is_page_break(trimmed) {
            Some(RemovalReason::PageBreak)
        } else if is_page_number(trimmed) {
            Some(RemovalReason::PageNumber)
        } else if is_bates_stamp(trimmed) {
            Some(RemovalReason::BatesStamp)
        } else if options.repeat_threshold > 0
            && !trimmed.is_empty()
            && counts.get(trimmed).copied().unwrap_or(0) >= options.repeat_threshold
            && trimmed.len() <= options.max_furniture_len
        {
            Some(RemovalReason::RepeatedAcrossPages)
        } else {
            None
        };

        match reason {
            Some(reason) => removed.push(RemovedLine {
                raw_offset: *raw_offset,
                text: (*line).to_string(),
                reason,
            }),
            None => kept.push((*raw_offset, (*line).to_string())),
        }
    }

    let mut text = String::with_capacity(raw.len());
    let mut checkpoints = Vec::with_capacity(kept.len());
    let mut rejoined = Vec::new();

    let mut index = 0usize;
    while index < kept.len() {
        let (raw_offset, line) = &kept[index];
        let line_start = text.len();

        let repair = if options.repair_hyphenation {
            repair_hyphenation(&kept, index, line_start)
        } else {
            Repair::none(line.clone())
        };

        checkpoints.push((line_start, *raw_offset));
        for (at, raw_at) in repair.interior {
            checkpoints.push((line_start + at, raw_at));
        }
        rejoined.extend(repair.rejoined);
        text.push_str(&repair.merged);
        text.push('\n');
        index += 1 + repair.consumed;
    }

    CleanedText {
        text,
        checkpoints,
        removed,
        rejoined,
    }
}

/// One line after hyphenation repair has pulled in its continuations.
struct Repair {
    /// The assembled line.
    merged: String,
    /// How many following lines were absorbed.
    consumed: usize,
    /// Checkpoints *inside* the merged line, relative to its start.
    ///
    /// A repaired hyphen splices bytes from a different raw line into the middle
    /// of this one, so from the join onward the cleaned and raw coordinate
    /// systems stop advancing together and one checkpoint per line is no longer
    /// enough to locate anything after it.
    interior: Vec<(usize, usize)>,
    /// Words rejoined, for audit.
    rejoined: Vec<RejoinedWord>,
}

impl Repair {
    /// A line that needed no repair.
    fn none(merged: String) -> Self {
        Self {
            merged,
            consumed: 0,
            interior: Vec::new(),
            rejoined: Vec::new(),
        }
    }
}

/// Rejoin words hyphenated across line breaks, starting at `index`.
///
/// `line_start` is where the merged line will land in the cleaned text, needed
/// only so [`RejoinedWord::cleaned_offset`] can be absolute.
fn repair_hyphenation(kept: &[(usize, String)], index: usize, line_start: usize) -> Repair {
    let Some((_, line)) = kept.get(index) else {
        return Repair::none(String::new());
    };
    let mut repair = Repair::none(line.clone());

    while let Some(stripped) = trailing_hyphen(&repair.merged) {
        let Some((next_raw_offset, next_line)) = kept.get(index + repair.consumed + 1) else {
            break;
        };
        let next_trimmed = next_line.trim_start();
        // Only a lowercase continuation is a split word. A capital starts a new
        // sentence or a defined term, and joining those would corrupt the text.
        if !next_trimmed.chars().next().is_some_and(char::is_lowercase) {
            break;
        }

        let tail: String = next_trimmed
            .chars()
            .take_while(|c| c.is_alphanumeric())
            .collect();
        let head_word: String = stripped
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '-')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let keep_hyphen = COMPOUND_PREFIXES
            .iter()
            .any(|p| head_word.eq_ignore_ascii_case(p));

        let joiner = if keep_hyphen { "-" } else { "" };

        repair.rejoined.push(RejoinedWord {
            cleaned_offset: line_start + stripped.len().saturating_sub(head_word.len()),
            word: format!("{head_word}{joiner}{tail}"),
            kept_hyphen: keep_hyphen,
        });

        // Where the continuation lands in the merged line, and where it came
        // from in the raw source.
        repair.interior.push((
            stripped.len() + joiner.len(),
            next_raw_offset + (next_line.len() - next_trimmed.len()),
        ));

        repair.merged = format!("{stripped}{joiner}{next_trimmed}");
        repair.consumed += 1;
    }

    repair
}

/// Split into lines, keeping each line's byte offset. Handles LF and CRLF.
fn split_lines_with_offsets(raw: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (index, byte) in raw.bytes().enumerate() {
        if byte == b'\n' {
            let mut end = index;
            if end > start && raw.as_bytes()[end - 1] == b'\r' {
                end -= 1;
            }
            out.push((start, &raw[start..end]));
            start = index + 1;
        }
    }
    if start < raw.len() {
        out.push((start, &raw[start..]));
    }
    out
}

/// A line ending in a hyphen, returning the text without it.
fn trailing_hyphen(line: &str) -> Option<&str> {
    let trimmed = line.trim_end();
    // A bare `-` is a bullet or a rule, not a split word. An em dash is
    // punctuation and must never be joined.
    let stripped = trimmed.strip_suffix('-')?;
    if stripped.is_empty() {
        return None;
    }
    stripped
        .chars()
        .last()?
        .is_alphanumeric()
        .then_some(stripped)
}

/// Whether a line carries document structure and must survive cleaning.
///
/// Deliberately generous: wrongly keeping a line of furniture costs a stray node,
/// while wrongly dropping a line of structure destroys the addressing for
/// everything beneath it.
fn looks_structural(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }

    // A bare enumerator: `(a)`, `(ii)`, `(A)`.
    if let Some(inner) = trimmed.strip_prefix('(')
        && let Some(close) = inner.find(')')
        && inner[close + 1..].trim().is_empty()
        && crate::address::parse_enumerator(&inner[..close]).is_some()
    {
        return true;
    }

    // A bare address: `1.`, `12.4`, `ARTICLE IV`, `Section 3`.
    let head = trimmed.split_whitespace().next().unwrap_or(trimmed);
    let keyword = matches!(
        head,
        "ARTICLE" | "Article" | "article" | "SECTION" | "Section" | "section" | "\u{a7}"
    );
    if keyword {
        return crate::address::LegalAddress::parse(trimmed).is_some();
    }

    // A standalone number. This is where page numbers and top-level section
    // numbers collide, and the trailing period separates them.
    //
    // Drafting writes a top-level section as `2.` — always with the period, and
    // followed by its title. Extractors emit a page number as a bare `2`. In a
    // 40-page agreement that difference is the only thing distinguishing
    // "section 2" from "page 2", and getting it wrong reparents every
    // subsequent subsection under a page number.
    //
    // A multi-level address such as `1.1` needs no period: nothing paginates
    // like that.
    if trimmed != head {
        return false;
    }
    let Some(address) = crate::address::LegalAddress::parse(trimmed) else {
        return false;
    };
    address.depth() > 1 || trimmed.ends_with('.')
}

fn is_page_break(line: &str) -> bool {
    line.chars().all(|c| c == '\u{c}') && !line.is_empty()
}

/// Recognize page numbers without eating short numbered content.
fn is_page_number(line: &str) -> bool {
    let lower = line.to_lowercase();
    let compact: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");

    if compact.is_empty() {
        return false;
    }
    // `Page 3`, `Page 3 of 47`
    if let Some(rest) = compact.strip_prefix("page ") {
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        let numeric = tokens
            .iter()
            .all(|t| t.chars().all(|c| c.is_ascii_digit()) || *t == "of");
        if numeric && !tokens.is_empty() {
            return true;
        }
    }
    // `- 12 -`, `[12]`, `12.` on a line of its own.
    let stripped = compact
        .trim_matches(|c: char| matches!(c, '-' | '[' | ']' | '(' | ')' | '.' | ' ' | '|'))
        .trim();
    if !stripped.is_empty()
        && stripped.chars().all(|c| c.is_ascii_digit())
        && stripped.len() <= 4
        && compact != stripped
    {
        return true;
    }
    // A page number alone. Bare digits with no other content on the line.
    compact.len() <= 4 && compact.chars().all(|c| c.is_ascii_digit())
}

/// Bates stamps: a short alphabetic prefix followed by zero-padded digits.
fn is_bates_stamp(line: &str) -> bool {
    let compact = line.trim();
    if compact.len() > 40 {
        return false;
    }
    let Some((prefix, digits)) = compact.rsplit_once(['-', '_']) else {
        return false;
    };
    let prefix_ok = !prefix.is_empty()
        && prefix.len() <= 12
        && prefix
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    let digits_ok = digits.len() >= 4 && digits.chars().all(|c| c.is_ascii_digit());
    prefix_ok && digits_ok && prefix.chars().any(|c| c.is_ascii_alphabetic())
}
