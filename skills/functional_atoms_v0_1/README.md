# Functional Skills v0.1

These files are executable-workflow specifications, separate from model
weights. A Skill supplies procedure, an output contract, and a verifier. The
model may be retried once after verifier feedback. A failed high-risk
preflight must fail closed or be sent for review.

The first composed workflow is `judge_table_evidence -> choose_constrained`.
It is evaluated on the same validation cases as the single-skill baseline.
