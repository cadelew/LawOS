//! Recovering legal structure from contract text.
//!
//! # Why not fixed-size chunks
//!
//! A 512-token window cuts a general rule away from its exception and a defined
//! term away from its use. The natural retrieval unit for a contract is the
//! provision, because that is the unit lawyers cite, cross-reference, and amend.
//!
//! # The classification problem
//!
//! Deciding whether a line is a heading is genuinely ambiguous, and the two
//! failure directions are not symmetric:
//!
//! - A missed heading merges a provision into its predecessor, so a citation to
//!   it resolves to the wrong text.
//! - A false heading splits a sentence, so a retrieved provision is a fragment.
//!
//! Both are silent. The rules below are therefore conservative, and every one of
//! them exists because of a specific way real text lies:
//!
//! - `1.5 million in damages` at line start looks exactly like section `1.5`.
//! - `Section 12.4 provides that…` is a cross-reference, not a heading.
//! - `(i)` is the ninth letter and the first roman numeral.

use crate::address::{AddressPart, Enumerator, LegalAddress, parse_enumerator};
use crate::clean::{CleanOptions, CleanedText, clean};
use crate::ir::{DocumentNode, LawDocument, NodeId, NodeType};

/// Knobs for [`parse`].
#[derive(Debug, Clone, Default)]
pub struct ParseOptions {
    /// Text-cleaning settings applied before parsing.
    pub clean: CleanOptions,
}

/// A line's structural role.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LineKind {
    Article {
        address: LegalAddress,
        heading: Option<String>,
    },
    Section {
        address: LegalAddress,
        heading: Option<String>,
        inline_body: Option<String>,
    },
    Enumerated {
        enumerator: Enumerator,
        inline_body: Option<String>,
    },
    Body,
    Blank,
}

/// Parse contract text into a document tree.
#[must_use]
pub fn parse(raw: &str, options: &ParseOptions) -> LawDocument {
    let cleaned = clean(raw, &options.clean);
    parse_cleaned(&cleaned)
}

/// Parse already-cleaned text. Exposed so cleaning can be inspected separately.
#[must_use]
pub fn parse_cleaned(cleaned: &CleanedText) -> LawDocument {
    let physical: Vec<(usize, &str)> = lines_with_offsets(&cleaned.text).collect();
    let ignored = table_of_contents_lines(&physical);
    let mut lines = Vec::new();
    let mut classified = Vec::new();
    for (index, &(offset, line)) in physical.iter().enumerate() {
        if ignored[index] {
            lines.push((offset, line));
            classified.push(LineKind::Blank);
            continue;
        }
        for (segment_offset, segment) in split_inline_sections(offset, line) {
            lines.push((segment_offset, segment));
            classified.push(classify(segment));
        }
    }

    let mut builder = TreeBuilder::new();
    let mut index = 0usize;

    while index < lines.len() {
        let (offset, line) = lines[index];
        let mut span = (offset, offset + line.len());

        match &classified[index] {
            LineKind::Blank => builder.push_blank(),
            LineKind::Body => {
                let (text, start) = trimmed_with_offset(line, offset);
                builder.push_body(text, start);
            }
            LineKind::Article { address, heading } => {
                // `ARTICLE IV` frequently carries its title on the following
                // line rather than inline. Without this, the title becomes body
                // text and the article is left unnamed.
                let mut heading = heading.clone();
                let mut carried = None;
                if heading.is_none()
                    && let Some(found) = take_following_heading(&lines, &classified, index)
                {
                    heading = Some(found.heading);
                    carried = found.remainder.map(|text| (text, found.remainder_start));
                    // The consumed line's bytes now belong to this node. Without
                    // this the span names only the `ARTICLE IV` line, and a
                    // citation resolves to the article number instead of its
                    // text.
                    span.1 = found.line_end;
                    index = found.index;
                }
                builder.open_article(address.clone(), heading, span);
                if let Some((text, start)) = carried {
                    builder.push_body(&text, start);
                }
            }
            LineKind::Section {
                address,
                heading,
                inline_body,
            } => {
                let mut heading = heading.clone();
                let mut body = inline_body
                    .as_ref()
                    .map(|text| (text.clone(), offset + locate(line, text)));
                if heading.is_none()
                    && body.is_none()
                    && let Some(found) = take_following_heading(&lines, &classified, index)
                {
                    heading = Some(found.heading);
                    body = found.remainder.map(|text| (text, found.remainder_start));
                    span.1 = found.line_end;
                    index = found.index;
                }
                builder.open_section(address.clone(), heading, body, span);
            }
            LineKind::Enumerated {
                enumerator,
                inline_body,
            } => {
                let body = inline_body
                    .as_ref()
                    .map(|text| (text.clone(), offset + locate(line, text)));
                builder.open_enumerated(*enumerator, body, span);
            }
        }
        index += 1;
    }

    LawDocument::new(builder.finish())
}

/// Lines belonging to an explicit table of contents.
///
/// Contents entries are structural lookalikes followed by a bare page locator.
/// Treating them as provisions lets the first, content-free occurrence of an
/// address shadow the operative provision later in the document. Detection is
/// deliberately gated by an explicit marker and stops at the first substantive
/// non-entry line.
fn table_of_contents_lines(lines: &[(usize, &str)]) -> Vec<bool> {
    let mut ignored = vec![false; lines.len()];
    let Some(marker) = lines.iter().position(|(_, line)| {
        let upper = line.trim().to_ascii_uppercase();
        matches!(upper.as_str(), "TABLE OF CONTENTS" | "CONTENTS")
            || upper.starts_with("TABLE OF CONTENTS ")
    }) else {
        return ignored;
    };
    // A late schedule titled "Contents" is not the front-matter table of
    // contents. The first quarter is generous enough for long cover pages.
    if marker > lines.len().div_ceil(4).max(20) {
        return ignored;
    }

    ignored[marker] = true;
    let mut saw_entry = false;
    for index in marker + 1..lines.len() {
        let line = lines[index].1.trim();
        if line.is_empty() {
            ignored[index] = true;
            continue;
        }
        if is_bare_page_locator(line) {
            ignored[index] = true;
            continue;
        }
        if looks_like_contents_entry(line) {
            ignored[index] = true;
            saw_entry = true;
            continue;
        }
        if saw_entry {
            break;
        }
        // Permit a short column heading such as "Section Page" immediately
        // after the marker, but do not consume arbitrary front matter.
        if line.split_whitespace().count() <= 3 && line.to_ascii_lowercase().contains("page") {
            ignored[index] = true;
            continue;
        }
        break;
    }
    ignored
}

fn looks_like_contents_entry(line: &str) -> bool {
    let Some((before_page, page)) = line.rsplit_once(char::is_whitespace) else {
        return false;
    };
    if !is_bare_page_locator(page) {
        return false;
    }
    let structural = before_page
        .trim_end_matches(|character: char| character == '.' || character.is_whitespace())
        .trim();
    matches!(
        classify(structural),
        LineKind::Article { .. } | LineKind::Section { .. }
    )
}

fn is_bare_page_locator(text: &str) -> bool {
    let page = text.trim().trim_matches(['.', '-']);
    !page.is_empty()
        && (page.chars().all(|character| character.is_ascii_digit())
            || (page.len() <= 8
                && page
                    .chars()
                    .all(|character| matches!(character.to_ascii_lowercase(), 'i' | 'v' | 'x'))))
}

/// Split a PDF-extraction line containing several run-in numbered provisions.
///
/// Only nested addresses following sentence punctuation become boundaries.
/// Those guards reject ordinary numbers, dates, and prose cross-references
/// while recovering common collapsed shapes such as
/// `19.3.1 ... 19.3.2 ...`, including when the physical line begins with the
/// tail of the preceding provision.
fn split_inline_sections(offset: usize, line: &str) -> Vec<(usize, &str)> {
    let trimmed_start = line.len() - line.trim_start().len();
    let mut boundaries = vec![trimmed_start];
    for (relative, character) in line.char_indices() {
        if relative <= trimmed_start || !character.is_ascii_digit() {
            continue;
        }
        if !line[..relative]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace)
        {
            continue;
        }
        let before = line[..relative].trim_end();
        if !before
            .chars()
            .next_back()
            .is_some_and(|previous| matches!(previous, '.' | ';' | ':'))
        {
            continue;
        }
        let candidate = &line[relative..];
        let Some(LineKind::Section { address, .. }) = classify_section(candidate) else {
            continue;
        };
        if address.depth() >= 2 {
            boundaries.push(relative);
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    if boundaries.len() == 1 {
        return vec![(offset, line)];
    }

    boundaries
        .iter()
        .copied()
        .zip(
            boundaries
                .iter()
                .copied()
                .skip(1)
                .chain(std::iter::once(line.len())),
        )
        .filter_map(|(start, end)| {
            let segment = line[start..end].trim();
            (!segment.is_empty()).then(|| {
                let leading = line[start..end].len() - line[start..end].trim_start().len();
                (offset + start + leading, segment)
            })
        })
        .collect()
}

/// What a following line contributed to a heading-less section.
struct FollowingHeading {
    /// Index of the consumed line.
    index: usize,
    /// The heading found on it.
    heading: String,
    /// Body text left on that line after the heading was taken.
    remainder: Option<String>,
    /// Cleaned-source offset of `remainder`, when there is one.
    remainder_start: usize,
    /// Cleaned-source offset just past the consumed line.
    ///
    /// The node has to absorb this, because those bytes are its text.
    line_end: usize,
}

/// A trimmed line with the cleaned-source offset of its first byte.
fn trimmed_with_offset(line: &str, offset: usize) -> (&str, usize) {
    let leading = line.len() - line.trim_start().len();
    (line.trim(), offset + leading)
}

/// Where `text` begins inside `line`.
///
/// Inline bodies are cut out of the line and trimmed, so they are always a
/// substring of it. The *last* occurrence is the right one: a run-in heading
/// frequently repeats a word that also opens the body, and matching the first
/// occurrence would place the body inside its own heading.
fn locate(line: &str, text: &str) -> usize {
    line.rfind(text).unwrap_or(0)
}

/// Recover a heading from the line after a bare section number.
///
/// Real extractions put the number alone on one line and everything else on the
/// next, so a section that looked heading-less inline usually is not. Two shapes
/// appear, and both must be handled:
///
/// ```text
/// 1.                      1.1
/// DEFINITIONS             Certain Definitions. As used herein, capitalized …
/// ```
///
/// The left is a standalone title. The right is a run-in heading followed
/// immediately by operative text, and taking the whole line as a heading would
/// hide the provision while taking none of it would lose the title.
fn take_following_heading(
    lines: &[(usize, &str)],
    classified: &[LineKind],
    from: usize,
) -> Option<FollowingHeading> {
    let mut probe = from + 1;
    while probe < lines.len() && matches!(classified[probe], LineKind::Blank) {
        probe += 1;
    }
    if probe >= lines.len() || !matches!(classified[probe], LineKind::Body) {
        return None;
    }

    let (line_offset, raw_line) = lines[probe];
    let line_end = line_offset + raw_line.len();
    let candidate = raw_line.trim();
    if candidate.is_empty() || !candidate.starts_with(|c: char| c.is_uppercase()) {
        return None;
    }

    // Standalone title: short, unterminated.
    let word_count = candidate.split_whitespace().count();
    if word_count <= 8
        && !candidate.ends_with('.')
        && !candidate.ends_with(';')
        && !candidate.ends_with(',')
    {
        return Some(FollowingHeading {
            index: probe,
            heading: candidate.to_string(),
            remainder: None,
            remainder_start: line_offset,
            line_end,
        });
    }

    // Run-in heading: reuse the same split applied to inline headings, so both
    // layouts of the same document produce identical nodes.
    let (heading, body) = split_heading_and_body(candidate);
    heading.map(|heading| {
        let remainder_start = body
            .as_deref()
            .map_or(line_offset, |text| line_offset + locate(raw_line, text));
        FollowingHeading {
            index: probe,
            heading,
            remainder: body,
            remainder_start,
            line_end,
        }
    })
}

fn lines_with_offsets(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut offset = 0usize;
    text.split('\n').map(move |line| {
        let start = offset;
        offset += line.len() + 1;
        (start, line)
    })
}

/// Decide what a line is.
fn classify(line: &str) -> LineKind {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return LineKind::Blank;
    }

    if let Some(kind) = classify_article(trimmed) {
        return kind;
    }
    if let Some(kind) = classify_enumerated(trimmed) {
        return kind;
    }
    if let Some(kind) = classify_section(trimmed) {
        return kind;
    }
    LineKind::Body
}

fn classify_article(trimmed: &str) -> Option<LineKind> {
    let rest = trimmed
        .strip_prefix("ARTICLE")
        .or_else(|| trimmed.strip_prefix("Article"))
        .or_else(|| trimmed.strip_prefix("article"))?;
    let rest = rest.trim_start();

    // The numeral runs until whitespace; anything after it is the heading.
    let (numeral, remainder) = match rest.find(char::is_whitespace) {
        Some(at) => (&rest[..at], rest[at..].trim()),
        None => (rest, ""),
    };
    let numeral = numeral.trim_end_matches(['.', ':', '-']);
    let address = LegalAddress::parse(numeral)?;

    Some(LineKind::Article {
        address,
        heading: (!remainder.is_empty()).then(|| remainder.trim_matches('.').trim().to_string()),
    })
}

fn classify_enumerated(trimmed: &str) -> Option<LineKind> {
    let inner = trimmed.strip_prefix('(')?;
    let close = inner.find(')')?;
    let token = &inner[..close];
    let enumerator = parse_enumerator(token)?;
    let remainder = inner[close + 1..].trim();

    Some(LineKind::Enumerated {
        enumerator,
        inline_body: (!remainder.is_empty()).then(|| remainder.to_string()),
    })
}

fn classify_section(trimmed: &str) -> Option<LineKind> {
    // Explicit `Section 12.4` / `§ 12.4` gets the benefit of the doubt; a bare
    // `12.4` has to earn it, since numbers appear in prose constantly.
    let (body, explicit) = strip_section_prefix(trimmed);

    let (address_text, remainder) = match body.find(char::is_whitespace) {
        Some(at) => (&body[..at], body[at..].trim()),
        None => (body, ""),
    };

    let normalized = address_text.trim_end_matches(['.', ':']);
    if normalized.is_empty() || !normalized.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    // Only digits, dots, and parenthesized enumerators. Rejects `1,250,000`
    // and `2026-01-01`.
    if !normalized
        .chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == '(' || c == ')' || c.is_ascii_alphabetic())
    {
        return None;
    }
    let address = LegalAddress::parse(normalized)?;

    // A bare single integer alone on a line is a page number, not a section.
    // Defence in depth: `clean` drops most of them, but a document without a
    // repeated footer will not trip the repeat detector, and one page number
    // promoted to a section adopts every subsection that follows it.
    //
    // `Section 2` is exempt, since the keyword settles the question.
    if !explicit
        && address.depth() == 1
        && remainder.is_empty()
        && !address_text.ends_with(['.', ':'])
    {
        return None;
    }

    // Deep numbered clauses frequently begin with lowercase operative text:
    // `19.5.1 you will not ...`. At depth three the numeric path itself is a
    // strong structural signal; decimal quantities that motivate the ordinary
    // capitalization guard are overwhelmingly depth two (`1.5 million`).
    if !explicit && !heading_shape(remainder) && address.depth() < 3 {
        return None;
    }
    if explicit && !remainder.is_empty() && !heading_shape(remainder) {
        // `Section 12.4 provides that the parties…` is a cross-reference
        // inside a sentence, not a heading.
        return None;
    }

    // `12.4 Assignment. Neither party may…` splits into heading and body at the
    // first period, when the leading fragment is short enough to be a title.
    let (heading, inline_body) = split_heading_and_body(remainder);

    Some(LineKind::Section {
        address,
        heading,
        inline_body,
    })
}

fn strip_section_prefix(trimmed: &str) -> (&str, bool) {
    for prefix in ["Section", "SECTION", "section", "Sec.", "§"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return (rest.trim_start(), true);
        }
    }
    (trimmed, false)
}

/// Whether text after an address looks like a heading rather than prose.
///
/// The signal is capitalization of the first alphabetic character. A heading is
/// `Assignment`; prose continuing a number is `million in damages`. Crude, but
/// it is the distinction that actually separates the two in real drafting, and
/// it costs nothing to check.
fn heading_shape(remainder: &str) -> bool {
    if remainder.is_empty() {
        // A bare `12.4` on its own line is a heading with the body following.
        return true;
    }
    remainder
        .chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(char::is_uppercase)
}

/// Split `Assignment. Neither party may…` into heading and body.
fn split_heading_and_body(remainder: &str) -> (Option<String>, Option<String>) {
    if remainder.is_empty() {
        return (None, None);
    }
    if let Some(at) = remainder.find(". ") {
        let candidate = &remainder[..at];
        // A title is short and has no sentence-internal punctuation. Anything
        // longer is a first sentence, and treating it as a heading would strip
        // operative language out of the body.
        let word_count = candidate.split_whitespace().count();
        if word_count <= 8 && !candidate.contains(',') {
            let body = remainder[at + 2..].trim();
            return (
                Some(candidate.trim().to_string()),
                (!body.is_empty()).then(|| body.to_string()),
            );
        }
    }
    // A short line with no body is a standalone heading.
    if remainder.split_whitespace().count() <= 8
        && !remainder.ends_with('.')
        && heading_shape(remainder)
    {
        return (Some(remainder.trim().to_string()), None);
    }
    (None, Some(remainder.to_string()))
}

/// Builds the node tree, resolving ambiguous enumerators from sibling context.
struct TreeBuilder {
    nodes: Vec<DocumentNode>,
    /// Open ancestors, nearest last. Each is `(node_id, address)`.
    stack: Vec<NodeId>,
    pending: Vec<PendingLine>,
}

/// A line waiting to be attached to whichever node is open.
///
/// Carries its own source offset rather than relying on a running span, because
/// node text is *rebuilt* from these lines — each one trimmed, then rejoined —
/// so an offset into the assembled text bears no fixed relationship to an offset
/// in the source. Recording the correspondence per line is what makes it
/// recoverable.
struct PendingLine {
    /// Trimmed text. Empty marks a paragraph break.
    text: String,
    /// Cleaned-source offset of its first byte.
    cleaned_start: usize,
}

impl TreeBuilder {
    fn new() -> Self {
        let root = DocumentNode {
            id: NodeId(0),
            node_type: NodeType::Root,
            address: LegalAddress::root(),
            parent: None,
            children: Vec::new(),
            heading: None,
            text: String::new(),
            span: (0, 0),
            source: Vec::new(),
            defined_term: None,
        };
        Self {
            nodes: vec![root],
            stack: vec![NodeId(0)],
            pending: Vec::new(),
        }
    }

    fn current(&self) -> NodeId {
        *self.stack.last().unwrap_or(&NodeId(0))
    }

    fn push_blank(&mut self) {
        if !self.pending.is_empty() {
            self.pending.push(PendingLine {
                text: String::new(),
                cleaned_start: 0,
            });
        }
    }

    fn push_body(&mut self, text: &str, cleaned_start: usize) {
        self.pending.push(PendingLine {
            text: text.trim().to_string(),
            cleaned_start,
        });
    }

    /// Attach accumulated body text to the currently open node.
    fn flush(&mut self) {
        let pending = std::mem::take(&mut self.pending);

        // Blank separators at either end contribute no bytes but do shift every
        // offset in the assembled text, so drop them before joining rather than
        // trimming the joined string afterwards.
        let Some(first) = pending.iter().position(|line| !line.text.is_empty()) else {
            return;
        };
        let last = pending
            .iter()
            .rposition(|line| !line.text.is_empty())
            .unwrap_or(first);

        // Assemble the text and its source map together. Doing it in one pass is
        // what makes the checkpoints exact: each is recorded at the moment its
        // line is appended, so it names the offset the line actually landed at.
        let mut text = String::new();
        let mut source = Vec::new();
        for line in &pending[first..=last] {
            if !text.is_empty() {
                text.push('\n');
            }
            if !line.text.is_empty() {
                source.push((text.len(), line.cleaned_start));
            }
            text.push_str(&line.text);
        }

        if text.is_empty() {
            return;
        }

        let span = (
            pending[first].cleaned_start,
            pending[last].cleaned_start + pending[last].text.len(),
        );

        // Text arriving before any heading is the title block and recitals. It
        // becomes a Preamble node rather than living on the root, so that the
        // root stays a pure container and every piece of document text is
        // reachable by iterating nodes. Attaching it to the root would make
        // recitals invisible to anything that walks children.
        if self.current() == NodeId(0) {
            let span = self.nodes[0].span;
            let id = self.add_node(
                NodeType::Preamble,
                LegalAddress::root(),
                None,
                NodeId(0),
                span,
            );
            self.stack.push(id);
        }

        let current = self.current();
        let node = &mut self.nodes[current.0];
        if node.text.is_empty() {
            node.text = text;
            node.source = source;
            if node.span == (0, 0) {
                node.span = span;
            } else {
                node.span.1 = span.1;
            }
        } else {
            // A second flush lands after a `\n\n` separator, so every incoming
            // checkpoint shifts by the length of what is already there.
            let base = node.text.len() + "\n\n".len();
            node.text.push_str("\n\n");
            node.text.push_str(&text);
            node.source
                .extend(source.into_iter().map(|(at, src)| (at + base, src)));
            node.span.1 = span.1;
        }

        // A node whose text defines a term is a definition. Detected after the
        // text is assembled, since the pattern can span the heading and body.
        let owned = self.nodes[current.0].text.clone();
        if self.nodes[current.0].defined_term.is_none()
            && let Some(term) = extract_defined_term(&owned)
        {
            {
                self.nodes[current.0].defined_term = Some(term);
                if self.nodes[current.0].node_type == NodeType::Subsection
                    || self.nodes[current.0].node_type == NodeType::Section
                {
                    self.nodes[current.0].node_type = NodeType::Definition;
                }
            }
        }
    }

    fn add_node(
        &mut self,
        node_type: NodeType,
        address: LegalAddress,
        heading: Option<String>,
        parent: NodeId,
        span: (usize, usize),
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DocumentNode {
            id,
            node_type,
            address,
            parent: Some(parent),
            children: Vec::new(),
            heading,
            text: String::new(),
            span,
            source: Vec::new(),
            defined_term: None,
        });
        self.nodes[parent.0].children.push(id);
        id
    }

    fn open_article(
        &mut self,
        address: LegalAddress,
        heading: Option<String>,
        span: (usize, usize),
    ) {
        self.flush();
        self.stack.truncate(1);
        let id = self.add_node(NodeType::Article, address, heading, NodeId(0), span);
        self.stack.push(id);
    }

    fn open_section(
        &mut self,
        address: LegalAddress,
        heading: Option<String>,
        inline_body: Option<(String, usize)>,
        span: (usize, usize),
    ) {
        self.flush();

        // A numeric address names its own position, so the parent is whichever
        // open ancestor its address extends. Relying on nesting order instead
        // would misplace `12.4` after a stray subsection.
        while self.stack.len() > 1 {
            let top = self.current();
            let top_address = &self.nodes[top.0].address;
            if top_address.is_ancestor_of(&address) || top_address.is_root() {
                break;
            }
            self.stack.pop();
        }

        let parent = self.current();
        let id = self.add_node(NodeType::Section, address, heading, parent, span);
        self.stack.push(id);

        if let Some((text, cleaned_start)) = inline_body {
            self.push_body(&text, cleaned_start);
        }
    }

    fn open_enumerated(
        &mut self,
        enumerator: Enumerator,
        inline_body: Option<(String, usize)>,
        span: (usize, usize),
    ) {
        self.flush();

        // An enumerator is a child of the innermost open node, unless it
        // continues a run at the current level, in which case it is a sibling.
        let part = self.resolve_enumerator(enumerator);

        if self.stack.len() > 1 {
            let top = self.current();
            let is_enumerated_level = matches!(self.nodes[top.0].address.parts().last(), Some(last) if is_enumerator_part(*last));
            if is_enumerated_level && self.continues_run(top, part) {
                self.stack.pop();
            }
        }

        let parent = self.current();
        let address = self.nodes[parent.0].address.child(part);
        let id = self.add_node(NodeType::Subsection, address, None, parent, span);
        self.stack.push(id);

        if let Some((text, cleaned_start)) = inline_body {
            self.push_body(&text, cleaned_start);
        }
    }

    /// Whether `candidate` is the next value after `node`'s enumerator.
    fn continues_run(&self, node: NodeId, candidate: AddressPart) -> bool {
        let Some(last) = self.nodes[node.0].address.parts().last() else {
            return false;
        };
        next_in_run(*last)
            .is_some_and(|expected| expected == candidate)
            // A run can also restart or skip; same *kind* at the same level is
            // a sibling regardless, since a child would be a different scheme.
            || same_scheme(*last, candidate)
    }

    /// Pick a reading for an ambiguous enumerator using what precedes it.
    ///
    /// `(i)` after `(h)` continues letters. `(i)` opening a fresh level is roman.
    /// This is the only place the ambiguity is decided.
    fn resolve_enumerator(&self, enumerator: Enumerator) -> AddressPart {
        let (alpha, roman) = match enumerator {
            Enumerator::Certain(part) => return part,
            Enumerator::Ambiguous { alpha, roman } => (alpha, roman),
        };

        if self.stack.len() > 1 {
            let top = self.current();
            if let Some(last) = self.nodes[top.0].address.parts().last() {
                // Directly continuing an alphabetic run: `(h)` then `(i)`.
                if next_in_run(*last) == Some(alpha) {
                    return alpha;
                }
                // Continuing a roman run: `(i)` then `(ii)`.
                if next_in_run(*last) == Some(roman) {
                    return roman;
                }
            }
        }

        // Opening a new level. A run that starts at `i` is roman; alphabetic
        // runs start at `a`.
        roman
    }

    fn finish(mut self) -> Vec<DocumentNode> {
        self.flush();
        self.nodes
    }
}

fn is_enumerator_part(part: AddressPart) -> bool {
    !matches!(part, AddressPart::Number(_) | AddressPart::Article(_))
}

fn same_scheme(a: AddressPart, b: AddressPart) -> bool {
    matches!(
        (a, b),
        (AddressPart::Alpha(_), AddressPart::Alpha(_))
            | (AddressPart::UpperAlpha(_), AddressPart::UpperAlpha(_))
            | (AddressPart::Roman(_), AddressPart::Roman(_))
            | (AddressPart::UpperRoman(_), AddressPart::UpperRoman(_))
    )
}

/// The enumerator that would follow `part` in a run.
fn next_in_run(part: AddressPart) -> Option<AddressPart> {
    match part {
        // 26 is `z` and 27 is `aa`, so the successor is uniform across the
        // wrap that drafters write as doubling.
        AddressPart::Alpha(n) if n < 52 => Some(AddressPart::Alpha(n + 1)),
        AddressPart::UpperAlpha(n) if n < 52 => Some(AddressPart::UpperAlpha(n + 1)),
        AddressPart::Roman(n) => Some(AddressPart::Roman(n + 1)),
        AddressPart::UpperRoman(n) => Some(AddressPart::UpperRoman(n + 1)),
        _ => None,
    }
}

/// Find a defined term: `"Affiliate" means …` or `"Affiliate" shall mean …`.
///
/// Requires the quoted term to come first, so a clause merely *using* a defined
/// term in quotes does not register as defining it.
fn extract_defined_term(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    let (open, close) = if trimmed.starts_with('"') {
        ('"', '"')
    } else if trimmed.starts_with('\u{201c}') {
        ('\u{201c}', '\u{201d}')
    } else {
        return None;
    };

    let after_open = trimmed.strip_prefix(open)?;
    let end = after_open.find(close)?;
    let term = &after_open[..end];
    if term.is_empty() || term.len() > 120 {
        return None;
    }

    let rest = after_open[end + close.len_utf8()..].trim_start();
    let lowered = rest.to_lowercase();
    let defines = [
        "means",
        "shall mean",
        "has the meaning",
        "shall have the meaning",
    ]
    .iter()
    .any(|marker| lowered.starts_with(marker));

    defines.then(|| term.trim().to_string())
}
