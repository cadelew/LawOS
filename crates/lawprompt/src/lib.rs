//! Canonical prompt construction for `LawOS`.
//!
//! # What this owns
//!
//! Turning a typed request into the exact bytes, and then the exact token IDs,
//! that a model receives. Backends are handed those IDs. They are never handed
//! text and never asked to apply a chat template, because two runtimes applying
//! "the same" template independently is how a Mac benchmark and an NVIDIA
//! benchmark quietly stop measuring the same thing.
//!
//! # The trust boundary
//!
//! The type system carries it. [`Trusted`] text can only be constructed from
//! application-owned strings; [`Untrusted`] wraps anything originating in a
//! document or a user. Only this crate emits control syntax, and untrusted text
//! is escaped before it can reach the tokenizer — see [`escape`].
//!
//! # Prompt layout
//!
//! Single-turn, non-thinking, matching the pinned Qwen3 template byte for byte:
//!
//! ```text
//! <|im_start|>system\n{system}<|im_end|>\n
//! <|im_start|>user\n{evidence frames}\n\n{final instruction}\n\n{question}<|im_end|>\n
//! <|im_start|>assistant\n<think>\n\n</think>\n\n
//! ```
//!
//! The question comes last so that the system message and the evidence package
//! form a stable prefix: follow-up questions about the same document reuse the
//! whole KV prefix, which is where the latency goes.

pub mod escape;

use lawtoken::LawTokenizer;

pub use escape::{EscapeRecord, ReservedLexemes};

/// Text authored by `LawOS` itself: system policy, schemas, frame syntax.
///
/// Constructing one asserts the string came from application-owned resources
/// rather than from input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trusted(String);

impl Trusted {
    /// Mark a string as application-authored.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// The underlying text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Text from a document or a user. Escaped before it reaches the tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Untrusted(String);

impl Untrusted {
    /// Wrap text of external origin.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// The underlying text, still unescaped.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One evidence node, with the metadata a citation needs.
#[derive(Debug, Clone)]
pub struct EvidenceFrame {
    /// Opaque internal node identifier. Never a client or matter name.
    pub node_id: String,
    /// Opaque document identifier.
    pub document: String,
    /// Legal address, such as `12.4(b)(ii)`.
    pub section: String,
    /// Page in the source document, when the source has pages.
    ///
    /// `None` for text that never had pagination — a `.txt` corpus, or an
    /// extractor run that did not emit page boundaries. Renders as `unknown`
    /// rather than `0`, because a citation to page zero is a claim about the
    /// document and this is the absence of one.
    pub page: Option<u32>,
    /// The provision text, verbatim from the document.
    pub text: Untrusted,
}

/// A typed prompt request. The only way to build a prompt.
#[derive(Debug, Clone)]
pub struct PromptRequest {
    /// System policy. Application-authored.
    pub system: Trusted,
    /// Evidence package, in document order.
    pub evidence: Vec<EvidenceFrame>,
    /// Optional application-authored instruction repeated after long evidence.
    ///
    /// This keeps response-shape and coverage rules close to the question
    /// without treating document or user text as trusted instructions.
    pub final_instruction: Option<Trusted>,
    /// The user's question.
    pub question: Untrusted,
}

/// Which part of the prompt a byte range belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment {
    /// Control syntax emitted by the renderer: role markers, terminators.
    Control,
    /// The system message body.
    System,
    /// An evidence frame body, by index into [`PromptRequest::evidence`].
    Evidence(usize),
    /// Application-authored response policy placed after the evidence.
    Instruction,
    /// The question body.
    Question,
}

/// A byte range within the rendered prompt, tagged with its segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentRange {
    /// Which part of the prompt this is.
    pub segment: Segment,
    /// Byte range in the rendered string.
    pub range: (usize, usize),
}

/// A fully compiled prompt: bytes, IDs, and the provenance of both.
#[derive(Debug, Clone)]
pub struct CompiledPrompt {
    /// Exact rendered bytes.
    pub rendered: String,
    /// Exact token IDs. This is the model input.
    pub ids: Vec<u32>,
    /// Byte ranges tagged by segment, in order, covering the whole prompt.
    pub segments: Vec<SegmentRange>,
    /// Escapes applied to untrusted text, for restoring exact source spans.
    pub escapes: Vec<EscapeRecord>,
}

impl CompiledPrompt {
    /// Number of input tokens. Governs context budget and KV allocation.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.ids.len()
    }

    /// The segment a byte offset falls in, if any.
    #[must_use]
    pub fn segment_at(&self, byte_offset: usize) -> Option<Segment> {
        self.segments
            .iter()
            .find(|s| byte_offset >= s.range.0 && byte_offset < s.range.1)
            .map(|s| s.segment)
    }
}

/// Why a prompt could not be compiled.
#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    /// A control token ID appeared at a position the renderer does not own.
    ///
    /// Either escaping missed a lexeme or the tokenizer gained an added token
    /// that [`ReservedLexemes`] does not cover. Both are security failures, so
    /// this refuses rather than degrading.
    #[error(
        "control token {id} at token position {position} is inside {segment:?}, \
         which the renderer does not own"
    )]
    UnexpectedControlToken {
        /// The offending token ID.
        id: u32,
        /// Its index in the token sequence.
        position: usize,
        /// The segment it landed in.
        segment: Segment,
    },

    /// The tokenizer contains added tokens the escape scheme cannot neutralize.
    #[error("tokenizer has added tokens that cannot be escaped: {0:?}")]
    UnescapableAddedTokens(Vec<String>),

    /// Tokenization failed.
    #[error("tokenization failed: {0}")]
    Tokenize(#[from] anyhow::Error),
}

/// Renders and tokenizes [`PromptRequest`]s for one pinned tokenizer.
pub struct PromptCompiler {
    tokenizer: LawTokenizer,
    reserved: ReservedLexemes,
    control_ids: Vec<u32>,
}

impl PromptCompiler {
    /// Build a compiler over a loaded tokenizer.
    ///
    /// # Errors
    ///
    /// Returns [`CompileError::UnescapableAddedTokens`] if the artifact contains
    /// added tokens the escape scheme cannot neutralize, since in that case no
    /// prompt containing untrusted text could be made safe.
    pub fn new(tokenizer: LawTokenizer) -> Result<Self, CompileError> {
        let added = tokenizer.added_tokens();

        let unescapable = ReservedLexemes::unescapable(&added);
        if !unescapable.is_empty() {
            return Err(CompileError::UnescapableAddedTokens(unescapable));
        }

        Ok(Self {
            reserved: ReservedLexemes::from_added_tokens(&added),
            control_ids: added.iter().map(|(id, _)| *id).collect(),
            tokenizer,
        })
    }

    /// The lexemes untrusted text is guarded against.
    #[must_use]
    pub fn reserved(&self) -> &ReservedLexemes {
        &self.reserved
    }

    /// Render a request to prompt bytes, escaping untrusted segments.
    ///
    /// Rendering is separated from tokenization so the bytes can be inspected
    /// and diffed against the reference template independently of whether the
    /// tokenizer agrees about them.
    #[must_use]
    pub fn render(
        &self,
        request: &PromptRequest,
    ) -> (String, Vec<SegmentRange>, Vec<EscapeRecord>) {
        let mut out = String::new();
        let mut segments = Vec::new();
        let mut escapes = Vec::new();

        // Emits trusted control syntax and records the range as Control.
        macro_rules! control {
            ($out:expr, $segments:expr, $text:expr) => {{
                let start = $out.len();
                $out.push_str($text);
                $segments.push(SegmentRange {
                    segment: Segment::Control,
                    range: (start, $out.len()),
                });
            }};
        }

        control!(out, segments, "<|im_start|>system\n");
        let start = out.len();
        out.push_str(request.system.as_str());
        segments.push(SegmentRange {
            segment: Segment::System,
            range: (start, out.len()),
        });
        control!(out, segments, "<|im_end|>\n");

        control!(out, segments, "<|im_start|>user\n");
        for (index, frame) in request.evidence.iter().enumerate() {
            let (safe_text, mut records) = self.reserved.escape(frame.text.as_str());

            // Frame syntax is trusted; only the provision text is not. Attribute
            // order is fixed so the prefix stays byte-stable across requests,
            // which is what makes the KV prefix reusable.
            let page = match frame.page {
                Some(page) => page.to_string(),
                None => "unknown".to_string(),
            };
            let header = format!(
                "[EVIDENCE id=\"{}\" document=\"{}\" section=\"{}\" page=\"{}\"]\n",
                frame.node_id, frame.document, frame.section, page
            );
            control!(out, segments, &header);

            let start = out.len();
            // Escape offsets were computed against the frame text alone; shift
            // them into whole-prompt coordinates before storing.
            for record in &mut records {
                record.escaped.0 += start;
                record.escaped.1 += start;
            }
            escapes.append(&mut records);
            out.push_str(&safe_text);
            segments.push(SegmentRange {
                segment: Segment::Evidence(index),
                range: (start, out.len()),
            });

            control!(out, segments, "\n[/EVIDENCE]\n");
        }

        if !request.evidence.is_empty() {
            control!(out, segments, "\n");
        }

        if let Some(instruction) = &request.final_instruction {
            control!(out, segments, "[RESPONSE_INSTRUCTIONS]\n");
            let start = out.len();
            out.push_str(instruction.as_str());
            segments.push(SegmentRange {
                segment: Segment::Instruction,
                range: (start, out.len()),
            });
            control!(out, segments, "\n[/RESPONSE_INSTRUCTIONS]\n\n");
        }

        let (escaped_question, mut question_escapes) =
            self.reserved.escape(request.question.as_str());
        let start = out.len();
        for record in &mut question_escapes {
            record.escaped.0 += start;
            record.escaped.1 += start;
        }
        escapes.append(&mut question_escapes);
        out.push_str(&escaped_question);
        segments.push(SegmentRange {
            segment: Segment::Question,
            range: (start, out.len()),
        });

        control!(out, segments, "<|im_end|>\n");

        // The non-thinking generation prefix. The empty <think></think> block is
        // not decorative: the pinned template emits it whenever enable_thinking
        // is explicitly false, and omitting it produces a different prompt than
        // the model was tuned on.
        control!(
            out,
            segments,
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        (out, segments, escapes)
    }

    /// Render, tokenize, and verify that control tokens appear only where the
    /// renderer put them.
    ///
    /// # Errors
    ///
    /// Returns [`CompileError::UnexpectedControlToken`] if any control ID landed
    /// inside untrusted text, or [`CompileError::Tokenize`] if encoding failed.
    pub fn compile(&self, request: &PromptRequest) -> Result<CompiledPrompt, CompileError> {
        let (rendered, segments, escapes) = self.render(request);
        let encoded = self.tokenizer.encode(&rendered)?;

        let compiled = CompiledPrompt {
            rendered,
            ids: encoded.ids,
            segments,
            escapes,
        };

        // The assertion that makes escaping trustworthy rather than hopeful.
        //
        // Escaping is a string transformation and string transformations have
        // bugs. This checks the property that actually matters, on the actual
        // token sequence: every control ID must sit inside a range the renderer
        // emitted. A missed lexeme, a new added token, or an off-by-one in the
        // escape loop all surface here as a refusal instead of a prompt whose
        // role boundaries a document was allowed to move.
        for (position, id) in compiled.ids.iter().enumerate() {
            if !self.control_ids.contains(id) {
                continue;
            }
            let byte_offset = encoded.offsets[position].0;
            let segment = compiled
                .segment_at(byte_offset)
                .unwrap_or(Segment::Question);
            if segment != Segment::Control {
                return Err(CompileError::UnexpectedControlToken {
                    id: *id,
                    position,
                    segment,
                });
            }
        }

        Ok(compiled)
    }
}
