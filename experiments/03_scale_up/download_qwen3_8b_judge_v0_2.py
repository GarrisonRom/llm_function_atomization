#!/usr/bin/env python3
"""Resume the pinned 8B download with the corrected 40-character revision."""
import hashlib
from pathlib import Path

import download_qwen3_8b_judge_v0_1 as download

download.REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
print("QWEN8B_DOWNLOAD_WRAPPER_SHA256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), flush=True)
download.main()
