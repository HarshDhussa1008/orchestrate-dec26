import os
import sys
import tempfile
from pathlib import Path

# Keep test runs out of code/logs/run.log (set before common.log is imported).
os.environ.setdefault("ORCH_RUN_LOG", str(Path(tempfile.gettempdir()) / "orch_test_run.log"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
