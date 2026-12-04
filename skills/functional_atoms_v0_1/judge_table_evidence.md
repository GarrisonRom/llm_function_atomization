# Judge table evidence

**Input:** a table and itemized statements.

**Procedure:** inspect statements separately; copy the candidate ID, field and
value from the table. Use `null` for a missing value and distinguish supported,
contradicted and insufficient information.

**Verifier:** parse every required line and compare its cited field and value
with the input table. A format failure or unsupported citation fails the step.
