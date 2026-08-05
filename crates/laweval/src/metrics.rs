//! What gets measured, and what it is allowed to mean.
//!
//! # Complete-evidence recall, not accuracy
//!
//! The question is whether the evidence handed to the model *contained* what a
//! lawyer marked as the answer. A system that produces a correct-sounding
//! sentence without the governing clause in front of it got lucky, and luck does
//! not survive the next contract.
//!
//! A labelled span counts as recalled only when it is **wholly** inside a
//! retrieved range. Partial overlap is the failure mode of fixed-size chunking:
//! half a clause reads as an answer and omits the condition on it. Scoring it as
//! a hit would reward exactly the behaviour the architecture exists to prevent.
//!
//! # Why per-category
//!
//! CUAD's 41 categories are wildly imbalanced. An aggregate can improve while
//! recall on rare but material clauses — change of control, most-favoured
//! nation — collapses, and the aggregate is what gets quoted (plan §16.7).

use std::collections::BTreeMap;

use crate::corpus::Span;

/// Whether every byte of a labelled span was delivered.
///
/// Tested against the **union** of retrieved ranges, not against any single one.
/// The evidence package is what reaches the model, and it holds many provisions:
/// a label spanning a section heading and its first subsection is wholly present
/// even though it sits in two nodes.
///
/// Requiring one range to contain the label — which this did first — penalises
/// precise retrieval for being precise, and does so in proportion to label size.
/// It cost the section-first pipeline most of its score on exactly the
/// categories with the longest labels:
///
/// ```text
/// Change Of Control    median label 318 bytes    recall 0.034 under single-span
/// Document Name        median label  28 bytes    recall 0.675 under single-span
/// ```
///
/// A 512-token window trivially contains a 318-byte span in one piece, so the
/// old measure was scoring window size rather than whether the right provision
/// was found.
///
/// Gaps still fail. Two ranges that meet exactly cover the bytes between them;
/// two with a hole do not, and the hole is where the proviso lives.
#[must_use]
pub fn is_covered(label: Span, retrieved: &[Span]) -> bool {
    for (start, end) in merge(retrieved) {
        if start <= label.0 && end >= label.1 {
            return true;
        }
    }
    false
}

/// Overlapping and touching ranges, combined and sorted.
fn merge(spans: &[Span]) -> Vec<Span> {
    let mut sorted: Vec<Span> = spans.iter().copied().filter(|(a, b)| a < b).collect();
    sorted.sort_unstable();

    let mut out: Vec<Span> = Vec::with_capacity(sorted.len());
    for (start, end) in sorted {
        match out.last_mut() {
            // `>=` rather than `>`: ranges that merely touch are contiguous text.
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Where prefill cost actually lands across a run's questions.
///
/// This exists to be fed to the runtime profiler. A kernel change is only worth
/// what it saves at the shapes the product produces, so the profiler's
/// `--prompt-lengths` should come from a measured run rather than from round
/// numbers. See `crates/lawrt-mac/src/bin/profile.rs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillDistribution {
    /// Questions the distribution was computed over.
    pub questions: usize,
    /// Cheapest question in the run.
    pub min: usize,
    /// Median prefill, the shape the product spends most of its time in.
    pub p50: usize,
    /// Tail prefill; the shape that sets worst-case latency.
    pub p95: usize,
    /// Most expensive question in the run.
    pub max: usize,
}

/// Nearest-rank percentile over sorted values.
///
/// Deliberately the same rule as the runtime profiler's own `p95`, so a number
/// quoted from an eval run and a number quoted from a profile run mean the same
/// thing. `percent` is in `1..=100`.
fn nearest_rank(sorted: &[usize], percent: usize) -> Option<usize> {
    let rank = (percent * sorted.len()).div_ceil(100);
    sorted
        .get(rank.saturating_sub(1).min(sorted.len().saturating_sub(1)))
        .copied()
}

/// Counts for one clause category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CategoryScore {
    /// Labelled spans wholly inside retrieved evidence.
    pub recalled: usize,
    /// Labelled spans total.
    pub labelled: usize,
    /// Prefill tokens spent across this category's questions.
    pub prefill_tokens: usize,
    /// Questions asked.
    pub questions: usize,
}

impl CategoryScore {
    /// Fraction of labelled spans delivered whole, in `0.0..=1.0`.
    #[must_use]
    pub fn recall(&self) -> f64 {
        if self.labelled == 0 {
            return 0.0;
        }
        let recalled = u32::try_from(self.recalled).unwrap_or(u32::MAX);
        let labelled = u32::try_from(self.labelled).unwrap_or(u32::MAX);
        f64::from(recalled) / f64::from(labelled)
    }

    /// Mean prefill tokens per question.
    #[must_use]
    pub fn mean_prefill(&self) -> f64 {
        if self.questions == 0 {
            return 0.0;
        }
        let tokens = u32::try_from(self.prefill_tokens).unwrap_or(u32::MAX);
        let questions = u32::try_from(self.questions).unwrap_or(u32::MAX);
        f64::from(tokens) / f64::from(questions)
    }
}

/// How one retrieval strategy did, per category and overall.
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Per-category counts, keyed by CUAD's category name.
    pub categories: BTreeMap<String, CategoryScore>,
    /// Prefill token count of every question recorded, in arrival order.
    ///
    /// The mean is not enough to pick kernel measurement points. Prefill cost is
    /// driven by document structure and by how much graph expansion a question
    /// triggers, so the distribution is skewed: the tail questions cost multiples
    /// of the typical one, and a kernel tuned at the mean is tuned at a shape the
    /// product spends little of its time in.
    prefill_samples: Vec<usize>,
    /// Absence questions where the system correctly declined to claim absence.
    pub absence_handled: usize,
    /// Absence questions where it wrongly asserted absence.
    ///
    /// Any non-zero value here is a correctness failure, not a quality one: the
    /// system stated something about a contract that its search could not
    /// support.
    pub absence_overclaimed: usize,
}

impl Report {
    /// Record one answered question.
    pub fn record(&mut self, category: &str, labels: &[Span], retrieved: &[Span], prefill: usize) {
        let score = self.categories.entry(category.to_string()).or_default();
        score.questions += 1;
        score.prefill_tokens += prefill;
        self.prefill_samples.push(prefill);
        for &label in labels {
            score.labelled += 1;
            if is_covered(label, retrieved) {
                score.recalled += 1;
            }
        }
    }

    /// Aggregate recall across every category.
    ///
    /// Reported *alongside* the per-category table, never instead of it.
    #[must_use]
    pub fn overall_recall(&self) -> f64 {
        let recalled: usize = self.categories.values().map(|s| s.recalled).sum();
        let labelled: usize = self.categories.values().map(|s| s.labelled).sum();
        CategoryScore {
            recalled,
            labelled,
            ..CategoryScore::default()
        }
        .recall()
    }

    /// Mean prefill tokens per question across every category.
    #[must_use]
    pub fn mean_prefill(&self) -> f64 {
        let tokens: usize = self.categories.values().map(|s| s.prefill_tokens).sum();
        let questions: usize = self.categories.values().map(|s| s.questions).sum();
        CategoryScore {
            prefill_tokens: tokens,
            questions,
            ..CategoryScore::default()
        }
        .mean_prefill()
    }

    /// Prefill percentiles across every recorded question.
    ///
    /// `None` when nothing was recorded — an empty run has no operating point,
    /// and reporting zeros would look like a measurement.
    #[must_use]
    pub fn prefill_distribution(&self) -> Option<PrefillDistribution> {
        if self.prefill_samples.is_empty() {
            return None;
        }
        let mut sorted = self.prefill_samples.clone();
        sorted.sort_unstable();
        Some(PrefillDistribution {
            questions: sorted.len(),
            min: *sorted.first()?,
            p50: nearest_rank(&sorted, 50)?,
            p95: nearest_rank(&sorted, 95)?,
            max: *sorted.last()?,
        })
    }

    /// Categories where recall fell below `floor`, worst first.
    ///
    /// The view that an aggregate hides.
    #[must_use]
    pub fn weakest(&self, floor: f64) -> Vec<(&str, f64)> {
        let mut out: Vec<(&str, f64)> = self
            .categories
            .iter()
            .map(|(name, score)| (name.as_str(), score.recall()))
            .filter(|(_, recall)| *recall < floor)
            .collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(b.0)));
        out
    }
}
