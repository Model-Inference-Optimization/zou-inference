"""Opt-in entrypoint selected only by the workload-router candidate PYTHONPATH."""
import sys
from task4_workload_entry import configure

try:
    _task4_candidate_state = configure()
except Exception as exc:
    # site.py otherwise swallows startup exceptions and runs an unpatched
    # service. A failed requested candidate must fail before serving requests.
    raise SystemExit("[task4-workload-entry] " + type(exc).__name__ + ": " + str(exc)) from exc
if _task4_candidate_state.get("active"):
    print("[task4-workload-entry] generation=" +
          _task4_candidate_state.get("generation","already-composed"),file=sys.stderr,flush=True)
