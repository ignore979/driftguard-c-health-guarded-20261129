"""Run an experiment with explicit process-local routing; descendants opt in via env."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from zhixun.network_transport import configure_network

if len(sys.argv) < 3:
    raise SystemExit('usage: run_bound_network.py SOURCE_IPV4 SCRIPT [ARGS...]')
os.environ['DRIFTGUARD_SOURCE_IPV4'] = sys.argv[1]
configure_network()
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
