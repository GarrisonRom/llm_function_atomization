import runpy
import sys

sys.argv = ["experiments/03_scale_up/eval_program_only_v0_1.py", "--split", "candidate_validation"]
runpy.run_path(sys.argv[0], run_name="__main__")
