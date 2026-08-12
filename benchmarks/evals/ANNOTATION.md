# LawOS quality-suite annotation protocol v1

The tournament's primary quality decision is deterministic. It does not use an
LLM judge. Every scored claim comes from independently reviewed source text,
raw byte spans, and atomic answer assertions.

## Case construction

1. Group source documents by filing family and near-duplicate template cluster
   before assigning splits. Every member of a cluster belongs to exactly one of
   `development`, `validation`, or `test`.
2. Use development for harness work and validation for prompt, evidence-budget,
   generation-setting, and gate selection. Do not inspect test outputs until the
   tournament manifest and selection rule are committed.
3. Keep CUAD clause questions, but add a separately licensed package-level set
   containing amendments, schedules, cross-document definitions, OCR errors,
   conflicts, and genuine absence questions. CUAD alone is not a long-document
   product evaluation.
4. Hash the exact UTF-8 source bytes. A changed extraction is a new case
   revision, even if the visible wording appears equivalent.
5. The generated CUAD draft contains 120 deterministic cases per split, sampled
   as 25% absence, 20% answered-number, 25% answered-negation, and 30% other
   answered questions. Keep diagnostic composition explicit; do not let CUAD's
   large impossible-label majority define the product workload accidentally.
6. Add and adjudicate test cases tagged `amendment`, `cross_document`,
   `late_evidence`, and `ocr`. Full tournament validation rejects a suite that
   lacks any of these slices or places the same source bytes in multiple splits.
   `scripts/add-eval-challenges.py` creates the reproducible local starting set
   and a separate provisional key. Do not show that key to either independent
   annotator; compare it only after both packets are complete.

## Independent annotation

Two legally literate annotators independently read the question and the full
document. Each records:

- expected status: `answered`, `insufficient_evidence`, or `not_present`;
- every raw byte span needed for a complete answer, including conditions,
  exceptions, definitions, and cross-references;
- atomic `exact_text`, `number`, and `negation` assertions;
- accepted phrasings that preserve the proposition;
- forbidden phrasings representing plausible contradictions or distractors;
- diagnostic tags.

The packets intentionally hide draft answer status, gold spans, assertions, and
answer-revealing diagnostic tags. Their `construction_tags` disclose only why a
case needs special source handling, such as OCR or a multi-document package.
Offsets are UTF-8 byte offsets into the exact hashed source, not character
positions. The workflow rejects out-of-bounds, duplicate, non-boundary, and
whitespace-only spans, as well as changed questions or source lineage.
Annotators receive only their packet and the hashed source files—not the draft
suite or provisional key. Packet checks do not require either hidden artifact.

An adjudicator resolves every disagreement by citing the source. Update the
suite provenance only after adjudication. Full validation requires at least two
independent annotators and adjudicated number, negation, and absence slices.
Every answered case must have at least one atomic assertion; each answered case
tagged `number` or `negation` must have an assertion of the corresponding kind.

The adjudication packet reports status agreement, status Cohen's kappa, exact
span agreement for cases both reviewers marked answered, and full-annotation
agreement. These are quality diagnostics, not substitutes for resolving every
disagreement.

An assertion should contain enough context to avoid substring accidents. Prefer
`"30 business days"` over `"30"`, and pair it with known distractors such as
`"60 business days"`. A negation assertion should include both an accepted
polarity and its realistic inverse.

```json
{
  "id": "assignment-polarity",
  "kind": "negation",
  "accepted": ["may not assign without consent", "consent is required"],
  "forbidden": ["may assign without consent", "consent is not required"]
}
```

## What is scored automatically

- schema/policy completion and normal end-of-generation;
- answer-status accuracy;
- production-verifier citation support;
- precision and complete-evidence recall against adjudicated raw spans;
- exact number and negation assertions;
- latency, prefill, TTFT, decode throughput, resident memory, and thermal drift.

Rejected, malformed, truncated, or unsupported outputs remain in the
denominator with zero quality. Repeated runs are clustered by case when
bootstrap confidence intervals are calculated; repetitions are not treated as
independent questions.

## Human review

Free-text legal completeness still needs a blinded human audit. Export a
stratified sample covering every diagnostic slice, hide candidate identity and
quantization, randomize answer order, and have two reviewers score correctness,
completeness, harmful omission, and usefulness. Report agreement and adjudicated
results separately. Human review is a promotion gate; an uncalibrated LLM judge
is never the primary objective.

Create a packet at the frozen 8K operating point with:

```sh
./scripts/blind-tournament-review.py \
  --suite artifacts/evals/lawos-quality-v1.json \
  --runs artifacts/benchmarks/tournament/test-001/runs.jsonl \
  --out artifacts/benchmarks/tournament/test-001/human-review.blinded.json \
  --key-out artifacts/benchmarks/tournament/test-001/human-review.key.json
```

Keep the key away from reviewers until both independent reviews are complete.

## Freeze checklist

- Suite file and every source digest verified.
- Split and near-duplicate-cluster manifests committed.
- Annotation instructions, adjudications, and exclusions recorded.
- Prompt schema, tokenizer, model files, daemon binary, evidence limits,
  generation settings, context matrix, and hardware declaration hashed.
- Candidate order deterministic and test split locked.
- Quality gates and Pareto selection rule preregistered.
- Validation run completed before the held-out test unlock.
