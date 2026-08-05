//! Legal addresses such as `12.4(b)(ii)`.
//!
//! An address is the stable name of a provision. It is what a lawyer types, what
//! a cross-reference points at, and what a citation has to resolve to, so it has
//! to survive reformatting, re-extraction, and recompilation unchanged.
//!
//! # The `(i)` problem
//!
//! Enumerated levels in legal drafting run `(a) (b) (c) …` and `(i) (ii) (iii)
//! …`, and `(i)` belongs to both. It is the ninth letter and the first roman
//! numeral, and nothing about the token itself says which.
//!
//! Only position resolves it. `(i)` directly after `(h)` continues an alphabetic
//! run; `(i)` as the first child under `(b)` opens a roman one. This module
//! therefore parses `(i)`, `(v)`, and `(x)` — the three tokens that are legal in
//! both schemes — as [`Enumerator::Ambiguous`] and leaves resolution to the
//! parser, which can see what came before. Guessing at parse time would be
//! wrong roughly half the time and wrong silently.

use std::fmt;

/// One level of an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressPart {
    /// An article number, written as an uppercase roman numeral: `ARTICLE IV`.
    ///
    /// Distinct from [`Self::UpperRoman`] because an article number is a
    /// top-level name rather than an enumerator, and renders bare rather than
    /// parenthesized. Articles and sections number independently in practice —
    /// Article IV contains Sections 4.1 and 4.2 — so the tree carries the
    /// containment while the address carries only the name.
    Article(u32),
    /// A numeric level: the `12` and the `4` in `12.4`.
    Number(u32),
    /// A lowercase alphabetic enumerator, as a 1-based ordinal.
    ///
    /// An ordinal rather than a `char` because definition lists run past `(z)`.
    /// The convention there is doubling — `(aa)`, `(bb)`, `(cc)` — not base-26,
    /// so 27 renders `aa` and 28 renders `bb`.
    Alpha(u32),
    /// An uppercase alphabetic enumerator, as a 1-based ordinal.
    UpperAlpha(u32),
    /// A lowercase roman enumerator: `(ii)`.
    Roman(u32),
    /// An uppercase roman enumerator: `(II)`.
    UpperRoman(u32),
}

impl fmt::Display for AddressPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Article(n) => write!(f, "{}", to_roman(*n)),
            Self::Number(n) => write!(f, "{n}"),
            Self::Alpha(n) => write!(f, "({})", alpha_string(*n)),
            Self::UpperAlpha(n) => write!(f, "({})", alpha_string(*n).to_uppercase()),
            Self::Roman(n) => write!(f, "({})", to_roman(*n).to_lowercase()),
            Self::UpperRoman(n) => write!(f, "({})", to_roman(*n)),
        }
    }
}

/// How an enumerator token was read, before context resolves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enumerator {
    /// Unambiguously one thing.
    Certain(AddressPart),
    /// Legal as either an alphabetic or a roman enumerator.
    ///
    /// Carries both readings so the parser can pick using the preceding
    /// sibling rather than re-parsing.
    Ambiguous {
        /// Reading as a letter, e.g. `(i)` as the 9th letter.
        alpha: AddressPart,
        /// Reading as a roman numeral, e.g. `(i)` as 1.
        roman: AddressPart,
    },
}

/// A full legal address: an ordered path from the document root.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct LegalAddress {
    parts: Vec<AddressPart>,
}

impl LegalAddress {
    /// An empty address, used for the document root.
    #[must_use]
    pub fn root() -> Self {
        Self::default()
    }

    /// Build from parts.
    #[must_use]
    pub fn new(parts: Vec<AddressPart>) -> Self {
        Self { parts }
    }

    /// The parts, outermost first.
    #[must_use]
    pub fn parts(&self) -> &[AddressPart] {
        &self.parts
    }

    /// Depth. The root is 0.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.parts.len()
    }

    /// Whether this is the root address.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.parts.is_empty()
    }

    /// A new address one level deeper.
    #[must_use]
    pub fn child(&self, part: AddressPart) -> Self {
        let mut parts = self.parts.clone();
        parts.push(part);
        Self { parts }
    }

    /// The parent address, or `None` at the root.
    #[must_use]
    pub fn parent(&self) -> Option<Self> {
        if self.parts.is_empty() {
            return None;
        }
        Some(Self {
            parts: self.parts[..self.parts.len() - 1].to_vec(),
        })
    }

    /// Whether `self` is an ancestor of `other`.
    ///
    /// Strict: an address is not its own ancestor.
    #[must_use]
    pub fn is_ancestor_of(&self, other: &Self) -> bool {
        self.parts.len() < other.parts.len() && other.parts.starts_with(&self.parts)
    }

    /// Parse a written address such as `12.4(b)(ii)` or `Section 12.4`.
    ///
    /// Returns `None` if the whole string is not an address. Deliberately
    /// strict: this is used to decide whether a line *is* a heading, so
    /// accepting trailing prose would classify body text as structure.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let mut rest = text.trim();

        // Longest first so `Section` is tried before `Sec.`, and every casing
        // that appears in real drafting is covered — headings are frequently
        // all-caps, and omitting `SECTION` silently rejects those documents.
        for prefix in [
            "SECTION", "Section", "section", "ARTICLE", "Article", "article", "Sec.", "SEC.",
            "Sec", "§",
        ] {
            if let Some(stripped) = rest.strip_prefix(prefix) {
                rest = stripped.trim_start();
                break;
            }
        }
        rest = rest.trim_end_matches(['.', ':']).trim();
        if rest.is_empty() {
            return None;
        }

        let mut parts = Vec::new();
        let mut chars = rest.char_indices().peekable();
        let mut numeric_done = false;

        // Leading numeric path: `12.4.1`, or a bare roman article number.
        let mut buffer = String::new();
        while let Some(&(_, c)) = chars.peek() {
            if c.is_ascii_digit() {
                buffer.push(c);
                chars.next();
            } else if c == '.' && !buffer.is_empty() {
                parts.push(AddressPart::Number(buffer.parse().ok()?));
                buffer.clear();
                chars.next();
            } else {
                break;
            }
        }
        if !buffer.is_empty() {
            parts.push(AddressPart::Number(buffer.parse().ok()?));
            numeric_done = true;
        }

        // A bare roman numeral, as in `ARTICLE IV`.
        if parts.is_empty() {
            let remainder: String = chars.clone().map(|(_, c)| c).collect();
            if let Some(value) = from_roman(&remainder) {
                return Some(Self {
                    parts: vec![AddressPart::Article(value)],
                });
            }
        }

        // Parenthesized enumerators: `(b)(ii)`.
        let remainder: String = chars.map(|(_, c)| c).collect();
        if !remainder.is_empty() {
            if !numeric_done && parts.is_empty() {
                return None;
            }
            for token in split_enumerators(&remainder)? {
                match parse_enumerator(&token)? {
                    Enumerator::Certain(part) => parts.push(part),
                    // Written addresses conventionally mean the roman reading:
                    // `12.4(b)(ii)` is the second sub-subsection, not the 35th.
                    // This must agree with how the tree builder resolves a level
                    // it is opening, or a parsed address could never match a
                    // stored one. Use [`Self::parse_all`] when both readings
                    // need considering.
                    Enumerator::Ambiguous { roman, .. } => parts.push(roman),
                }
            }
        }

        if parts.is_empty() {
            None
        } else {
            Some(Self { parts })
        }
    }

    /// Every reading of a written address, most conventional first.
    ///
    /// `(i)`, `(v)`, `(x)` and the doubled forms are legal in two schemes, and a
    /// written address carries no context to settle which. `12.4(i)` is the
    /// first roman sub-subsection in most documents and the ninth alphabetic one
    /// in a document whose list reached `(h)`. Both are real.
    ///
    /// Rather than guess, this enumerates the possibilities so a caller holding
    /// the document can pick the reading that exists in it — the document being
    /// precisely the context the written form lacks.
    ///
    /// Bounded: only the first few ambiguous positions expand. An address with
    /// four ambiguous levels does not occur, and the cap keeps this from growing
    /// exponentially on adversarial input.
    #[must_use]
    pub fn parse_all(text: &str) -> Vec<Self> {
        /// Beyond this many ambiguous levels, only the default reading is offered.
        const MAX_AMBIGUOUS: usize = 3;

        let Some(base) = Self::parse(text) else {
            return Vec::new();
        };

        let alternatives: Vec<(usize, AddressPart)> = base
            .parts
            .iter()
            .enumerate()
            .filter_map(|(index, part)| match part {
                AddressPart::Roman(n) => Some((index, AddressPart::Alpha(alpha_for_roman(*n)?))),
                AddressPart::UpperRoman(n) => {
                    Some((index, AddressPart::UpperAlpha(alpha_for_roman(*n)?)))
                }
                _ => None,
            })
            .take(MAX_AMBIGUOUS)
            .collect();

        let mut out = vec![base.clone()];
        for mask in 1u32..(1u32 << alternatives.len()) {
            let mut parts = base.parts.clone();
            for (bit, (index, alternative)) in alternatives.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    parts[*index] = *alternative;
                }
            }
            out.push(Self { parts });
        }
        out
    }
}

/// The alphabetic ordinal a roman value could equally have been written as, when
/// the two spellings coincide.
///
/// Only values whose numeral is a single or doubled letter qualify: 1 (`i`),
/// 5 (`v`), 10 (`x`), 2 (`ii`), 20 (`xx`), 200 (`cc`), 1000 (`mm`).
fn alpha_for_roman(value: u32) -> Option<u32> {
    alpha_ordinal(&to_roman(value).to_lowercase())
}

impl fmt::Display for LegalAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first_numeric = true;
        for part in &self.parts {
            match part {
                AddressPart::Number(n) => {
                    if first_numeric {
                        write!(f, "{n}")?;
                        first_numeric = false;
                    } else {
                        write!(f, ".{n}")?;
                    }
                }
                other => write!(f, "{other}")?,
            }
        }
        Ok(())
    }
}

/// Split `(b)(ii)` into `["b", "ii"]`. Returns `None` if the text is not
/// exclusively well-formed parenthesized groups.
fn split_enumerators(text: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let inner_start = rest.strip_prefix('(')?;
        let close = inner_start.find(')')?;
        let token = &inner_start[..close];
        if token.is_empty() {
            return None;
        }
        out.push(token.to_string());
        rest = inner_start[close + 1..].trim_start();
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Ordinal for an alphabetic enumerator token, or `None` if it is not one.
///
/// `a`–`z` are 1–26; the doubled forms `aa`–`zz` continue at 27–52. Nothing else
/// is an alphabetic enumerator: `(ab)` is not a label any drafter uses.
#[must_use]
pub fn alpha_ordinal(token: &str) -> Option<u32> {
    let lower = token.to_ascii_lowercase();
    let mut chars = lower.chars();
    let first = chars.next()?;
    if !first.is_ascii_lowercase() {
        return None;
    }
    let base = u32::from(first as u8 - b'a') + 1;

    match chars.next() {
        None => Some(base),
        // Doubled, and only doubled: `aa` is 27, but `ab` is not 28.
        Some(second) if second == first && chars.next().is_none() => Some(26 + base),
        Some(_) => None,
    }
}

/// Render an alphabetic ordinal: 1 is `a`, 26 is `z`, 27 is `aa`.
#[must_use]
pub fn alpha_string(ordinal: u32) -> String {
    if ordinal == 0 {
        return String::new();
    }
    let (index, repeat) = if ordinal <= 26 {
        (ordinal - 1, 1)
    } else {
        (ordinal - 27, 2)
    };
    let letter = char::from(b'a' + u8::try_from(index % 26).unwrap_or(0));
    std::iter::repeat_n(letter, repeat).collect()
}

/// Classify a single enumerator token, flagging the ones legal in two schemes.
#[must_use]
pub fn parse_enumerator(token: &str) -> Option<Enumerator> {
    if token.is_empty() {
        return None;
    }

    let is_upper = token.chars().all(|c| c.is_ascii_uppercase());
    let is_lower = token.chars().all(|c| c.is_ascii_lowercase());
    if !is_upper && !is_lower {
        return None;
    }

    let as_alpha = alpha_ordinal(token).map(|ordinal| {
        if is_upper {
            AddressPart::UpperAlpha(ordinal)
        } else {
            AddressPart::Alpha(ordinal)
        }
    });
    let as_roman = from_roman(token).map(|value| {
        if is_upper {
            AddressPart::UpperRoman(value)
        } else {
            AddressPart::Roman(value)
        }
    });

    // Tokens legal in both schemes. Single letters `i`, `v`, `x`, and — once
    // doubling is supported — `ii`, `xx`, `cc`, `mm`, which are simultaneously
    // valid roman numerals and valid doubled letters. Only position decides.
    match (as_alpha, as_roman) {
        (Some(alpha), Some(roman)) => Some(Enumerator::Ambiguous { alpha, roman }),
        (Some(part), None) | (None, Some(part)) => Some(Enumerator::Certain(part)),
        (None, None) => None,
    }
}

/// Parse a roman numeral, rejecting malformed ones such as `iiii` or `vx`.
///
/// Strictness matters: a permissive reader turns ordinary words into numerals.
/// `mix`, `did`, and `civil` are all made of roman digits.
#[must_use]
pub fn from_roman(text: &str) -> Option<u32> {
    if text.is_empty() {
        return None;
    }
    let upper = text.to_ascii_uppercase();
    let value = |c: char| match c {
        'I' => Some(1i64),
        'V' => Some(5),
        'X' => Some(10),
        'L' => Some(50),
        'C' => Some(100),
        'D' => Some(500),
        'M' => Some(1000),
        _ => None,
    };

    let digits: Option<Vec<i64>> = upper.chars().map(value).collect();
    let digits = digits?;

    // Signed accumulation is required, not stylistic: `IV` subtracts 1 before
    // it has added 5, so an unsigned running total underflows on the very
    // first step and every subtractive numeral fails.
    let mut total: i64 = 0;
    for (index, &digit) in digits.iter().enumerate() {
        let next_is_larger = digits.get(index + 1).is_some_and(|&next| next > digit);
        if next_is_larger {
            total -= digit;
        } else {
            total += digit;
        }
    }
    let total = u32::try_from(total).ok()?;

    // Round-trip. The canonical rendering of a valid numeral is the numeral
    // itself, so anything that does not round-trip was malformed.
    if to_roman(total) == upper {
        Some(total)
    } else {
        None
    }
}

/// Render a roman numeral in uppercase.
#[must_use]
pub fn to_roman(mut value: u32) -> String {
    const TABLE: &[(u32, &str)] = &[
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for &(amount, numeral) in TABLE {
        while value >= amount {
            out.push_str(numeral);
            value -= amount;
        }
    }
    out
}
