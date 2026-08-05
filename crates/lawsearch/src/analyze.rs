//! Turning contract text into searchable terms.
//!
//! The analyzer is where most of the domain knowledge in this crate lives, and
//! where a general-purpose one goes wrong. Three properties of legal text break
//! the defaults:
//!
//! 1. **Identifiers are not words.** `12.4(b)(ii)`, `UCC-1`, `$1,000,000`, and
//!    `30 days'` are single meaningful units. A Unicode word-boundary tokenizer
//!    shreds every one of them, and the shredded pieces match everything.
//!
//! 2. **Capitalization is semantic.** `Affiliate` is a defined term with a
//!    stipulated meaning; `affiliate` is an English word. Lowercasing destroys
//!    the strongest signal in the document; not lowercasing destroys recall. So
//!    terms carry both forms.
//!
//! 3. **Stopwords invert meaning.** `not`, `unless`, and `except` are the words
//!    an English stoplist removes first and the words that decide what a clause
//!    means. See [`NEVER_STOP`].

use std::ops::Range;

use unicode_normalization::UnicodeNormalization;

/// A term, with everything retrieval and citation need to use it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    /// The term as it appeared, after format characters were removed.
    pub surface: String,
    /// The lookup form: NFC-normalized and case-folded.
    ///
    /// Index keys are always this. [`Term::surface`] and
    /// [`Term::was_capitalized`] carry the precision signal alongside it.
    pub folded: String,
    /// Whether the surface form began with an uppercase letter.
    ///
    /// The cheap proxy for "this is a defined term, not the ordinary word".
    pub was_capitalized: bool,
    /// Ordinal position among the terms of the analyzed text, from zero.
    ///
    /// Phrase search compares these. Positions must be assigned to *every* term
    /// including stopped ones, or removing a stopword silently closes a gap and
    /// `may not assign` starts matching `may assign`.
    pub position: u32,
    /// Byte range in the analyzed text.
    ///
    /// Covers the bytes the term occupied in the input, *including* any format
    /// characters removed from [`Term::surface`]. So the source slice and the
    /// surface are equal only when nothing was stripped; the invariant that
    /// always holds is that stripping format characters from the slice yields
    /// the surface.
    pub span: Range<usize>,
}

/// Something the analyzer noticed that should not be silently swallowed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzeWarning {
    /// A term mixes Unicode scripts, e.g. a Cyrillic `А` inside `Аgreement`.
    ///
    /// The term is permanently unfindable by anyone typing the Latin spelling,
    /// and nothing else in the pipeline would ever report it. Plan §16.5.
    MixedScript {
        /// The term as it appeared.
        surface: String,
        /// Where it appeared.
        span: Range<usize>,
    },
    /// A zero-width or format character was removed from inside a term.
    ///
    /// Unit 2 established NFC is canonical-only: it does not fold a soft hyphen
    /// or a zero-width joiner. `indemni\u{ad}fication` is therefore invisible to
    /// a search for `indemnification` unless stripped here.
    FormatCharacterRemoved {
        /// The character that was removed.
        character: char,
        /// Where it appeared.
        span: Range<usize>,
    },
}

/// Words that must never be treated as stopwords.
///
/// Asserted against the configured stoplist rather than merely documented,
/// because every off-the-shelf English analyzer removes most of these and the
/// resulting failure is silent: a query for `may not assign` quietly becomes a
/// query for `assign` and ranks the clause that says the opposite first.
pub const NEVER_STOP: &[&str] = &[
    "no",
    "nor",
    "not",
    "except",
    "unless",
    "until",
    "without",
    "notwithstanding",
    "subject",
    "provided",
    "may",
    "shall",
    "must",
    "solely",
    "only",
];

/// A conservative stoplist that respects [`NEVER_STOP`].
pub const DEFAULT_STOPLIST: &[&str] = &[
    "a", "an", "and", "any", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of",
    "on", "or", "that", "the", "to", "with",
];

/// Analyzer configuration.
#[derive(Debug, Clone)]
pub struct AnalyzeOptions {
    /// Terms excluded from scoring. Positions are still assigned to them.
    pub stoplist: &'static [&'static str],
    /// Report [`AnalyzeWarning::MixedScript`] for script-mixing terms.
    pub detect_mixed_script: bool,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            stoplist: DEFAULT_STOPLIST,
            detect_mixed_script: true,
        }
    }
}

/// The result of analyzing one piece of text.
#[derive(Debug, Clone, Default)]
pub struct Analysis {
    /// Terms in order of appearance.
    pub terms: Vec<Term>,
    /// Anything worth surfacing to a coverage certificate.
    pub warnings: Vec<AnalyzeWarning>,
}

impl Analysis {
    /// Terms excluding those on the stoplist.
    pub fn scoring_terms<'a>(
        &'a self,
        options: &'a AnalyzeOptions,
    ) -> impl Iterator<Item = &'a Term> {
        self.terms
            .iter()
            .filter(move |term| !options.stoplist.contains(&term.folded.as_str()))
    }
}

/// Split text into terms.
#[must_use]
pub fn analyze(text: &str, options: &AnalyzeOptions) -> Analysis {
    let mut analysis = Analysis::default();
    let mut position = 0u32;

    for (chunk_start, chunk) in chunks(text) {
        let Some(bounds) = term_bounds(chunk) else {
            continue;
        };
        let start = chunk_start + bounds.start;
        let end = chunk_start + bounds.end;

        // Format characters are dropped from the surface but stay inside the
        // span. Excluding them from the span instead would split one term into
        // two ranges, and a citation needs a single contiguous one.
        let mut surface = String::with_capacity(end - start);
        for (offset, character) in text[start..end].char_indices() {
            if is_removable_format(character) {
                analysis
                    .warnings
                    .push(AnalyzeWarning::FormatCharacterRemoved {
                        character,
                        span: start + offset..start + offset + character.len_utf8(),
                    });
            } else {
                surface.push(character);
            }
        }
        if surface.is_empty() {
            continue;
        }

        if options.detect_mixed_script && mixes_confusable_scripts(&surface) {
            analysis.warnings.push(AnalyzeWarning::MixedScript {
                surface: surface.clone(),
                span: start..end,
            });
        }

        let folded = surface.nfc().collect::<String>().to_lowercase();
        let was_capitalized = surface.chars().next().is_some_and(char::is_uppercase);

        analysis.terms.push(Term {
            surface,
            folded,
            was_capitalized,
            position,
            span: start..end,
        });
        // Incremented for every term, stopword or not. A stoplist that closed
        // the gap would make `may not assign` and `may assign` indistinguishable
        // to phrase search.
        position += 1;
    }

    analysis
}

/// Whether a character is a Unicode format or zero-width character that should
/// be removed from inside a term rather than splitting it.
///
/// NFC leaves every one of these alone — Unit 2 established it is canonical-only
/// — so a term containing any of them is unfindable unless they are stripped
/// here. PDF extraction inserts soft hyphens and zero-width spaces routinely.
#[must_use]
pub fn is_removable_format(character: char) -> bool {
    matches!(character,
        '\u{00ad}'                  // soft hyphen
        | '\u{180e}'                // mongolian vowel separator
        | '\u{200b}'..='\u{200f}'   // zero-width space/non-joiner/joiner, bidi marks
        | '\u{202a}'..='\u{202e}'   // bidi embedding and override
        | '\u{2060}'..='\u{2064}'   // word joiner, invisible operators
        | '\u{feff}'                // byte-order mark
    )
}

/// Whitespace-delimited pieces of `text`, with the byte offset of each.
fn chunks(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut open: Option<usize> = None;
    for (offset, character) in text.char_indices() {
        if character.is_whitespace() {
            if let Some(start) = open.take() {
                out.push((start, &text[start..offset]));
            }
        } else if open.is_none() {
            open = Some(offset);
        }
    }
    if let Some(start) = open {
        out.push((start, &text[start..]));
    }
    out
}

/// The term inside a whitespace-delimited chunk, or `None` if there is none.
///
/// Starts from the first and last alphanumeric characters — which strips opening
/// quotes, section marks, and trailing commas without a list of every punctuation
/// mark a drafter might use — then extends outward for the four cases where
/// punctuation is part of the term rather than around it.
fn term_bounds(chunk: &str) -> Option<std::ops::Range<usize>> {
    // A term starts at a real character but may *end* in a combining mark:
    // decomposed text puts the accent of `resumé` after the final `e`, and
    // U+0301 is not alphanumeric. Dropping it silently folds to `resume`, which
    // then fails to match the composed spelling — the Unit 4 divergence,
    // reintroduced at the analyzer instead of the tokenizer.
    let is_tail =
        |c: char| c.is_alphanumeric() || unicode_normalization::char::is_combining_mark(c);
    let (first, _) = chunk.char_indices().find(|(_, c)| c.is_alphanumeric())?;
    let (last_at, last) = chunk.char_indices().rfind(|&(_, c)| is_tail(c))?;

    let mut start = first;
    let mut end = last_at + last.len_utf8();

    // `12.4(b)(ii)` and `(a)` are single terms; `(see` is not. Balance is what
    // separates an enumerator from a stray bracket.
    let balanced = chunk.matches('(').count() == chunk.matches(')').count();

    // `$1,000,000` — the currency mark belongs to the amount.
    while let Some((offset, character)) = chunk[..start].char_indices().next_back() {
        if character == '$' || (character == '(' && balanced) {
            start = offset;
        } else {
            break;
        }
    }

    // `e.g.` keeps its final period; `enough.` does not. An interior period is
    // the signal that the trailing one is part of the token.
    let interior_period = chunk[start..end].contains('.');
    while let Some(character) = chunk[end..].chars().next() {
        let part_of_term = match character {
            // `5.5%`, `30 days'`, and the curly apostrophe extractors emit.
            '%' | '\'' | '\u{2019}' => true,
            ')' => balanced,
            '.' => interior_period,
            _ => false,
        };
        if !part_of_term {
            break;
        }
        end += character.len_utf8();
    }

    Some(start..end)
}

/// Whether a term mixes scripts that render alike.
///
/// Only Latin, Cyrillic, and Greek are counted. Those three share confusable
/// letterforms — Cyrillic `А` for Latin `A` — which is the failure being hunted.
/// A term mixing Han and Hiragana is ordinary Japanese, not an attack, and must
/// not be flagged.
fn mixes_confusable_scripts(surface: &str) -> bool {
    let (mut latin, mut greek, mut cyrillic) = (false, false, false);
    for character in surface.chars().filter(|c| c.is_alphabetic()) {
        match u32::from(character) {
            0x0041..=0x005a | 0x0061..=0x007a | 0x00c0..=0x024f => latin = true,
            0x0370..=0x03ff | 0x1f00..=0x1fff => greek = true,
            0x0400..=0x052f => cyrillic = true,
            _ => {}
        }
    }
    u8::from(latin) + u8::from(greek) + u8::from(cyrillic) > 1
}
