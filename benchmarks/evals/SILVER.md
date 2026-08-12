# LawOS silver evaluation protocol v1

The silver suite is an engineering benchmark, not a human-adjudicated product
claim. It preserves CUAD's lawyer-labelled answer status and raw support spans,
adds deterministic machine-generated assertions, and merges the separately
authored amendment and OCR challenge suggestions.

Silver results may eliminate weak models and select candidates for deeper
review. They must always be reported as `silver` or `provisional`; they may not
be described as independently reviewed legal accuracy.

## Assertion policy

- Status and raw spans come from the source dataset or deterministic challenge
  construction.
- Numbers remain answer-scoped: the value must appear in the user-facing answer.
- Yes/no polarity remains answer-scoped.
- Machine-derived source anchors may be satisfied by the answer or a citation
  quote, but only when the production verifier accepted that citation.
- Citation precision and recall remain independent of these assertions:
  verified quotes are resolved to raw bytes, then precision counts cited spans
  that hit gold support and recall counts gold spans hit. Retrieval breadth
  remains byte-precision/byte-recall scored.

## Owner spot check

The generated owner packet contains 48 deterministic development/validation
cases balanced across absence, number, negation, late-evidence, and general
slices. It never includes held-out test cases or candidate identity.

For each case, read the question and support excerpts and set `decision` to
`accept`, `correct`, or `reject`. Record the reason for corrections or
rejections. A rejected proposal is a suite bug: fix the deterministic rule,
regenerate the suite, and freeze a new manifest before relying on scores.

Check progress at any point with:

```sh
./scripts/check-silver-owner-review.py \
  --packet artifacts/evals/silver-owner-review-v1.json
```

Add `--require-complete` before treating the spot check as a promotion gate.

Human review of a small silver sample reduces obvious labelling risk but does
not promote the suite to gold. Gold still requires independent annotation and
adjudication under `ANNOTATION.md`.
