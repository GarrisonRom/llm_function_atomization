import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments/03_scale_up").resolve()))
sys.argv = ["experiments/03_scale_up/run_larger_job_v0_2.py", "build_pairs"]
runpy.run_path(sys.argv[0], run_name="__main__")
