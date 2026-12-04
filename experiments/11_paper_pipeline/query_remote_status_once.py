#!/usr/bin/env python3
"""Read current remote experiment status without changing remote files."""
import getpass
import paramiko

COMMAND = """cd /root/autodl-tmp/llm_function_atomization
date '+%Y-%m-%d %H:%M:%S %Z'
echo '--- generation status ---'
cat outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/intervention_development_generation_ari06_20261124_v1/status.json
echo '--- generation files ---'
ls -lh outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/intervention_development_generation_ari06_20261124_v1/*.jsonl 2>/dev/null || true
echo '--- structure multi-seed ---'
cat outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/anonymous_structure_k_multiseed_20261124_v1/status.json
echo '--- structure holdouts ---'
cat outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/anonymous_structure_holdouts_20261124_v1/status.json
echo '--- sketch sensitivity ---'
cat outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/anonymous_sketch_sensitivity_20261124_v1/status.json
echo '--- generation health snapshot ---'
cat outputs/experiments/paper_pipeline_exploratory_20261123_v0_1/generation_health_snapshot_20261124_v1/summary.json | head -35
echo '--- processes ---'
ps -eo pid,etime,stat,cmd | grep -E '[p]ython.*(generate_intervention|recheck_|pipeline)' | cut -c1-240 || true
echo '--- gpu ---'
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
"""

password = getpass.getpass("SSH password (not stored): ")
client = paramiko.SSHClient()
client.load_system_host_keys()
client.set_missing_host_key_policy(paramiko.RejectPolicy())
client.connect("connect.bjb2.seetacloud.com", port=17284, username="root", password=password,
               look_for_keys=False, allow_agent=False, timeout=20)
try:
    _, stdout, stderr = client.exec_command(COMMAND)
    print(stdout.read().decode("utf-8", errors="replace"), end="")
    err = stderr.read().decode("utf-8", errors="replace")
    if err:
        print("STDERR:\n" + err)
finally:
    client.close()
