"""Site paths for the Python scripts.

The values are set in paths.sh at the repository root (one place for shell and Python).
This module sources that file and exposes each variable as an attribute, e.g. paths.CFC22_ROOT.
"""
import os
import re
import subprocess

_SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paths.sh")
_NAMES = ["REPO_ROOT"] + re.findall(r'^: "\$\{(\w+):=', open(_SH).read(), flags=re.M)
_out = subprocess.run(["bash", "-c", 'source "$0"; for v in "$@"; do printf "%s=%s\\0" "$v" "${!v}"; done', _SH, *_NAMES],
                      capture_output=True, text=True, check=True).stdout
globals().update(kv.split("=", 1) for kv in _out.split("\0") if kv)
