import runpy
import sys

sys.argv = ["experiments/03_scale_up/diagnose_judge_relaxed_v0_1.py",
            "--split", "candidate_validation", "--conditions", "base"]
runpy.run_path(sys.argv[0], run_name="__main__")
