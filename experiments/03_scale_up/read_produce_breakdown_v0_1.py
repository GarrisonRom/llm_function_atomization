import json
from pathlib import Path

root = Path("outputs/experiments/scale_four_operations_v0_1/evaluation/produce")
for path in sorted(root.glob("*/metrics.json")):
    metrics = json.loads(path.read_text(encoding="utf8"))
    groups = metrics["groups"]
    values = {key: {"n": groups[key]["n"], "success": groups[key].get("proxy_success", 0)}
              for key in ("task/number", "task/span") if key in groups}
    print("PRODUCE_BREAKDOWN", path.parent.name, json.dumps(values), flush=True)
