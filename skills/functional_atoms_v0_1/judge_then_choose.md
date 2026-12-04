# Judge then choose composition

Run `judge_table_evidence` as a preflight. Pass its structured judgment to the
selection stage only when every citation and label passes the evidence
verifier. On failure, return an explicit review/abstain state and do not let a
downstream choice look verified. The composition records each stage's output,
verifier result, retry count, token cost and failure reason.
