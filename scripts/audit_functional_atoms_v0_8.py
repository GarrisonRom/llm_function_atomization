#!/usr/bin/env python3
"""Apply the structural and split audit to v0.8."""
import audit_functional_atoms_v0_7 as audit

audit.DATA = audit.ROOT / "data/processed/functional_atoms/v0.8"
audit.OUTPUT = audit.ROOT / "outputs/data_audits/functional_atoms_v0_8"

if __name__ == "__main__":
    audit.main()
