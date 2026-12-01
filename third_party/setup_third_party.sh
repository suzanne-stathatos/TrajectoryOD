#!/bin/bash
# Fetch the two third-party code bases this repository builds on, at the pinned
# commits, and apply the local patches.
#
#   third_party/DDT   Deformable DETR implementation (https://github.com/qih96/DDT)
#                     used as the Def-DETR detector and for its supervised source
#                     training (main.py --mode single_domain).
#   TrackEval/        HOTA / MOTA / IDF1 (https://github.com/JonathonLuiten/TrackEval);
#                     the patch only renames np.float/np.int for NumPy >= 1.24.
#
# Usage:  bash third_party/setup_third_party.sh [--no-build]
# DDT_URL / TRACKEVAL_URL override the clone sources.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="${ROOT}/third_party"
DDT_URL="${DDT_URL:-https://github.com/qih96/DDT.git}"
DDT_COMMIT=12a152825722dc3c45db8e20e7d156b229973faa
TRACKEVAL_URL="${TRACKEVAL_URL:-https://github.com/JonathonLuiten/TrackEval.git}"
TRACKEVAL_COMMIT=12c8791b303e0a0b50f753af204249e622d0281a

if [ ! -d "${TP}/DDT/.git" ]; then
    git clone "${DDT_URL}" "${TP}/DDT"
    git -C "${TP}/DDT" checkout -q "${DDT_COMMIT}"
    git -C "${TP}/DDT" apply --whitespace=nowarn "${TP}/ddt_trace.patch"
    # run scripts, TRACE's count term, and the other source-free methods implemented on this detector
    cp "${TP}"/ddt_extra/*.sh "${TP}"/ddt_extra/*.py "${TP}/DDT/"
    cp "${TP}"/ddt_extra/models/*.py "${TP}/DDT/models/"
    echo "DDT ready at ${TP}/DDT"
else
    echo "DDT already present at ${TP}/DDT (left untouched)"
fi

if [ ! -d "${ROOT}/TrackEval/.git" ]; then
    git clone "${TRACKEVAL_URL}" "${ROOT}/TrackEval"
    git -C "${ROOT}/TrackEval" checkout -q "${TRACKEVAL_COMMIT}"
    git -C "${ROOT}/TrackEval" apply --whitespace=nowarn "${TP}/TrackEval_local.patch"
    echo "TrackEval ready at ${ROOT}/TrackEval"
else
    echo "TrackEval already present at ${ROOT}/TrackEval (left untouched)"
fi

if [ "${1:-}" != "--no-build" ]; then
    # Multi-scale deformable attention CUDA op; run inside the Def-DETR environment.
    (cd "${TP}/DDT/models/ops" && python setup.py build install)
fi
