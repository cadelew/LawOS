//! The structured answer a trained model is supposed to emit.
//!
//! # Why a schema rather than prose
//!
//! [`crate::verify::claims_in`] scrapes citations out of free text and says so in
//! its own doc comment: it exists to exercise the verifier today, not to be the
//! production contract. Prose is ambiguous at exactly the wrong moments — a
//! sentence naming two sections and carrying one quotation has no defensible
//! parse — and every ambiguity becomes a claim that silently escapes checking.
//!
//! So the model's output is JSON, and it is the *same* JSON that supervised
//! training targets are written in. Training a model on one format and parsing
//! another is the same error as profiling a shape the product never produces.
//!
//! # Status is a claim about evidence, not about the contract
//!
//! The three statuses are deliberately not two. "I was not shown enough"
//! ([`AnswerStatus::InsufficientEvidence`]) and "this contract does not contain
//! it" ([`AnswerStatus::NotPresent`]) are different assertions, and collapsing
//! them is the specific failure the coverage model exists to prevent: a targeted
//! retrieval miss must never be reported to a user as an absence. Only a package
//! whose coverage is [`crate::compile::CoverageMode::Exhaustive`] licenses
//! `NotPresent`.
//!
//! # No confidence field
//!
//! Plan §7.3 sketches one. It is omitted here because nothing in this pipeline
//! can produce an honest value for it: CUAD labels carry no confidence, so any
//! number written into a training target would be a constant the model learns to
//! emit regardless of whether it is right. A calibrated score has to come from
//! logits or from a scored teacher, and until it does, the field would be
//! decoration that reads like a measurement.

use serde::{Deserialize, Serialize};

use crate::verify::Claim;

/// System instruction used by the online answer path and structured SFT data.
pub const STRUCTURED_ANSWER_SYSTEM: &str = "Answer only from the EVIDENCE excerpts. Return exactly one JSON object and no markdown or commentary. The schema is {\"status\":\"answered|insufficient_evidence|not_present\",\"answer\":\"concise evidence-grounded answer or null\",\"citations\":[{\"section\":\"exact section value copied from an EVIDENCE header\",\"quote\":\"short verbatim supporting text copied from that same EVIDENCE excerpt\"}]}. Choose status in this order: (1) if any excerpt directly answers the question, use answered; (2) otherwise, if coverage is exhaustive, use not_present; (3) otherwise use insufficient_evidence. Never use insufficient_evidence when exhaustive coverage establishes that the requested clause is absent. For answered: give a direct answer, start with Yes or No when the question is yes/no, preserve every material number and negation exactly, and include only citations that directly support the answer. Copy each citation section exactly; never invent a section or a node-N placeholder unless that exact value appears in an EVIDENCE header. Keep each quote to the shortest decisive verbatim passage and never paraphrase a quote. One citation is enough when it fully supports the answer. Do not infer a missing fact and do not fabricate a quote saying that a fact is absent.";

/// What an answer asserts about the evidence it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerStatus {
    /// The evidence settles the question, and the citations show where.
    Answered,
    /// The evidence does not settle it. Says nothing about the contract.
    InsufficientEvidence,
    /// The contract does not contain this. Requires exhaustive coverage.
    NotPresent,
}

/// One citation: an address that was shown, and text that is in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Citation {
    /// Legal address, as it appears in the evidence frame.
    pub section: String,
    /// Verbatim supporting text from that provision.
    pub quote: String,
}

/// A complete structured answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuredAnswer {
    /// What this answer asserts.
    pub status: AnswerStatus,
    /// Concise user-facing answer. Present only when `status` is `answered`.
    pub answer: Option<String>,
    /// Supporting citations. Empty unless the status is `answered`.
    #[serde(default)]
    pub citations: Vec<Citation>,
}

/// Why a structured answer was rejected.
#[derive(Debug, thiserror::Error)]
pub enum SchemaError {
    /// The text was not the expected JSON.
    #[error("answer is not valid schema JSON: {0}")]
    Malformed(#[from] serde_json::Error),
    /// `answered` without a citation, which is an unsupported assertion.
    #[error("status is `answered` but no citation was given")]
    AnsweredWithoutCitation,
    /// `answered` without any user-facing answer text.
    #[error("status is `answered` but answer text is empty")]
    AnsweredWithoutText,
    /// A refusal or absence assertion carried answer text.
    #[error("status is `{status}` but answer text was provided")]
    TextWithoutAnswer {
        /// Wire spelling of the non-answer status.
        status: &'static str,
    },
    /// A citation attached to a status that asserts nothing was found.
    #[error("status is `{status}` but {count} citation(s) were given")]
    CitationsWithoutAnswer {
        /// The status that carried them.
        status: &'static str,
        /// How many there were.
        count: usize,
    },
    /// A citation with no address, which cannot be checked against anything.
    #[error("citation {index} has an empty section address")]
    EmptySection {
        /// Position in the citation list.
        index: usize,
    },
    /// A citation without quoted support cannot establish a claim.
    #[error("citation {index} has an empty quote")]
    EmptyQuote {
        /// Position in the citation list.
        index: usize,
    },
}

impl AnswerStatus {
    /// The wire spelling, for diagnostics.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Answered => "answered",
            Self::InsufficientEvidence => "insufficient_evidence",
            Self::NotPresent => "not_present",
        }
    }
}

impl StructuredAnswer {
    /// An answer supported by citations.
    #[must_use]
    pub fn answered(answer: impl Into<String>, citations: Vec<Citation>) -> Self {
        Self {
            status: AnswerStatus::Answered,
            answer: Some(answer.into()),
            citations,
        }
    }

    /// A refusal to answer from what was shown.
    #[must_use]
    pub fn insufficient() -> Self {
        Self {
            status: AnswerStatus::InsufficientEvidence,
            answer: None,
            citations: Vec::new(),
        }
    }

    /// An assertion of absence. Only honest under exhaustive coverage.
    #[must_use]
    pub fn not_present() -> Self {
        Self {
            status: AnswerStatus::NotPresent,
            answer: None,
            citations: Vec::new(),
        }
    }

    /// Citations as claims the verifier can check.
    #[must_use]
    pub fn claims(&self) -> Vec<Claim> {
        self.citations
            .iter()
            .map(|citation| Claim {
                section: citation.section.clone(),
                quote: Some(citation.quote.clone()),
            })
            .collect()
    }

    /// Reject shapes that are syntactically fine and semantically incoherent.
    ///
    /// # Errors
    ///
    /// [`SchemaError`] when the status and the citations contradict each other,
    /// or when a citation carries no address.
    pub fn validate(&self) -> Result<(), SchemaError> {
        match self.status {
            AnswerStatus::Answered
                if self
                    .answer
                    .as_deref()
                    .is_none_or(|answer| answer.trim().is_empty()) =>
            {
                return Err(SchemaError::AnsweredWithoutText);
            }
            AnswerStatus::Answered if self.citations.is_empty() => {
                return Err(SchemaError::AnsweredWithoutCitation);
            }
            AnswerStatus::InsufficientEvidence | AnswerStatus::NotPresent
                if self.answer.is_some() =>
            {
                return Err(SchemaError::TextWithoutAnswer {
                    status: self.status.as_str(),
                });
            }
            AnswerStatus::InsufficientEvidence | AnswerStatus::NotPresent
                if !self.citations.is_empty() =>
            {
                return Err(SchemaError::CitationsWithoutAnswer {
                    status: self.status.as_str(),
                    count: self.citations.len(),
                });
            }
            _ => {}
        }
        for (index, citation) in self.citations.iter().enumerate() {
            if citation.section.trim().is_empty() {
                return Err(SchemaError::EmptySection { index });
            }
            if citation.quote.trim().is_empty() {
                return Err(SchemaError::EmptyQuote { index });
            }
        }
        Ok(())
    }

    /// Parse and validate model output.
    ///
    /// # Errors
    ///
    /// [`SchemaError`] if the text is not the schema, or does not cohere.
    pub fn parse(text: &str) -> Result<Self, SchemaError> {
        let answer: Self = serde_json::from_str(text.trim())?;
        answer.validate()?;
        Ok(answer)
    }

    /// Parse model output while applying only information-losing safety repairs.
    ///
    /// Small models sometimes attach citations to a refusal even though the
    /// refusal asserts no answer. Dropping those citations cannot create or
    /// strengthen a legal claim, so the online path may safely return the
    /// refusal instead of turning a valid inference into a failed job. Strict
    /// training/evaluation target parsing remains available through [`Self::parse`].
    pub fn parse_model_output(text: &str) -> Result<Self, SchemaError> {
        let trimmed = text.trim();
        let mut stream = serde_json::Deserializer::from_str(trimmed).into_iter::<Self>();
        let mut answer = stream
            .next()
            .transpose()?
            .ok_or_else(|| serde_json::from_str::<Self>(trimmed).unwrap_err())?;
        let trailing = &trimmed[stream.byte_offset()..];
        if !trailing
            .chars()
            .all(|character| character.is_whitespace() || matches!(character, ']' | '}'))
        {
            // Re-run the ordinary parser to retain serde_json's precise error.
            answer = serde_json::from_str(trimmed)?;
        }
        if answer.status != AnswerStatus::Answered && answer.answer.is_none() {
            answer.citations.clear();
        }
        answer.validate()?;
        Ok(answer)
    }

    /// Render as the single-line JSON a training target is written in.
    ///
    /// # Errors
    ///
    /// [`SchemaError`] if the answer does not cohere; serialization itself
    /// cannot fail for this type.
    pub fn to_json(&self) -> Result<String, SchemaError> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{AnswerStatus, Citation, SchemaError, StructuredAnswer};

    fn citation() -> Citation {
        Citation {
            section: "12.4(b)".to_string(),
            quote: "shall not assign this Agreement".to_string(),
        }
    }

    /// The format a target is written in must be the format output is read in.
    #[test]
    fn a_target_round_trips_through_the_parser() {
        let answer = StructuredAnswer::answered("Consent is required.", vec![citation()]);
        let json = answer.to_json().expect("coherent");
        assert_eq!(StructuredAnswer::parse(&json).expect("parses"), answer);

        let refusal = StructuredAnswer::insufficient();
        let json = refusal.to_json().expect("coherent");
        assert_eq!(StructuredAnswer::parse(&json).expect("parses"), refusal);
    }

    /// `answered` with nothing to point at is the failure the schema exists for.
    ///
    /// It is the exact shape of a confident hallucination: a definite assertion
    /// with no address behind it. Accepting it in training data would teach the
    /// model that the citation list is optional.
    #[test]
    fn an_answer_without_a_citation_is_rejected() {
        let json = r#"{"status":"answered","answer":"Consent is required.","citations":[]}"#;
        assert!(matches!(
            StructuredAnswer::parse(json),
            Err(SchemaError::AnsweredWithoutCitation),
        ));
    }

    #[test]
    fn answered_requires_user_facing_text() {
        let json = r#"{"status":"answered","answer":"  ","citations":[{"section":"12.4(b)","quote":"shall not assign this Agreement"}]}"#;
        assert!(matches!(
            StructuredAnswer::parse(json),
            Err(SchemaError::AnsweredWithoutText),
        ));
    }

    #[test]
    fn refusal_cannot_smuggle_answer_text_past_scoring() {
        let json = r#"{"status":"insufficient_evidence","answer":"Consent is not required.","citations":[]}"#;
        assert!(matches!(
            StructuredAnswer::parse(json),
            Err(SchemaError::TextWithoutAnswer { .. }),
        ));
    }

    /// A refusal that cites something is incoherent in the other direction.
    #[test]
    fn a_refusal_that_cites_evidence_is_rejected() {
        let answer = StructuredAnswer {
            status: AnswerStatus::InsufficientEvidence,
            answer: None,
            citations: vec![citation()],
        };
        assert!(matches!(
            answer.validate(),
            Err(SchemaError::CitationsWithoutAnswer { count: 1, .. }),
        ));
    }

    #[test]
    fn online_parser_safely_drops_citations_from_a_refusal() {
        let json = r#"{"status":"not_present","answer":null,"citations":[{"section":"12.4(b)","quote":"shall not assign this Agreement"}]}"#;
        assert_eq!(
            StructuredAnswer::parse_model_output(json).expect("safe repair"),
            StructuredAnswer::not_present()
        );
        assert!(matches!(
            StructuredAnswer::parse(json),
            Err(SchemaError::CitationsWithoutAnswer { .. })
        ));
    }

    #[test]
    fn online_parser_drops_only_surplus_closing_delimiters() {
        let repaired = StructuredAnswer::parse_model_output(
            r#"{"status":"insufficient_evidence","answer":null,"citations":[]}]}"#,
        )
        .expect("surplus closing delimiter is information-free");
        assert_eq!(repaired, StructuredAnswer::insufficient());
        assert!(
            StructuredAnswer::parse_model_output(
                r#"{"status":"insufficient_evidence","answer":null,"citations":[]}garbage"#
            )
            .is_err()
        );
    }

    /// An address that is only whitespace cannot be resolved, so it is not a
    /// citation. Catching it here keeps `verify` from reporting `UnknownSection`
    /// for what is really a malformed answer.
    #[test]
    fn a_citation_without_an_address_is_rejected() {
        let json =
            r#"{"status":"answered","answer":"x","citations":[{"section":"  ","quote":"x"}]}"#;
        assert!(matches!(
            StructuredAnswer::parse(json),
            Err(SchemaError::EmptySection { index: 0 }),
        ));
    }

    /// Absent `citations` means none, so a bare refusal is legal output.
    #[test]
    fn citations_default_to_empty() {
        let answer =
            StructuredAnswer::parse(r#"{"status":"not_present","answer":null}"#).expect("parses");
        assert_eq!(answer, StructuredAnswer::not_present());
    }

    /// An unknown status is a parse failure, not a silently-defaulted one.
    #[test]
    fn an_unknown_status_is_malformed() {
        assert!(matches!(
            StructuredAnswer::parse(r#"{"status":"probably"}"#),
            Err(SchemaError::Malformed(_)),
        ));
    }

    /// Citations must arrive at the verifier with their quotes attached.
    ///
    /// Dropping the quote would make every claim pass on address alone, which is
    /// the check that catches a real section quoted with a negation removed.
    #[test]
    fn claims_carry_their_quotes() {
        let claims = StructuredAnswer::answered("Consent is required.", vec![citation()]).claims();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].section, "12.4(b)");
        assert_eq!(
            claims[0].quote.as_deref(),
            Some("shall not assign this Agreement"),
        );
    }
}
