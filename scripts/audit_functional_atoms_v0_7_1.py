#!/usr/bin/env python3
"""Apply the v0.7 structural audit to the v0.7.1 curation patch."""
import audit_functional_atoms_v0_7 as audit

audit.DATA = audit.ROOT / "data/processed/functional_atoms/v0.7.1"
audit.OUTPUT = audit.ROOT / "outputs/data_audits/functional_atoms_v0_7_1"

if __name__ == "__main__":
    audit.main()
