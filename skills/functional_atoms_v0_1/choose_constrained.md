# Choose constrained

**Input:** a candidate table and all limits.

**Procedure:** evaluate every candidate against every limit. If a candidate has
no failed condition but a required value is missing, return `ABSTAIN|unknown`.
If no candidate qualifies, return `ABSTAIN|none`; otherwise choose the
lowest-cost eligible candidate and break ties by ID.

**Verifier:** parse `DECISION|REASON` and independently check the constraints.
