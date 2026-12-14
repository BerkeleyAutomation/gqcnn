#!/bin/bash
# Dex-Net 3.0 suction policy (CEM over GQ-CNN 3.0) on the 10 bundled Primesense depth images,
# as in scripts/policies/run_all_dex-net_3.0_examples.sh. Needs models/GQCNN-3.0.
set -uo pipefail
cd "$(dirname "$0")/../.."
export GQCNN_OUT=${GQCNN_OUT:-$(mktemp -d)}
if [ ! -f models/GQCNN-3.0/model.ckpt.index ]; then
    echo "[demo] models/GQCNN-3.0 missing: run docker/osrr/fetch_models.sh and mount ./models"
    echo "[demo] RESULT: FAIL"; exit 1
fi
ok=0
for i in 0 1 2 3 4 5 6 7 8 9; do
    echo "[demo] === example $i ==="
    if GQCNN_TAG=example_$i python docker/osrr/run_policy_example.py GQCNN-3.0 \
        --depth_image data/examples/single_object/primesense/depth_$i.npy \
        --segmask data/examples/single_object/primesense/segmask_$i.png \
        --config_filename cfg/examples/replication/dex-net_3.0.yaml 2>&1 \
        | grep -E "\[demo\]|Planning took|Error|error"; then
        [ -f "$GQCNN_OUT/example_${i}_1.png" ] && ok=$((ok + 1))
    fi
done
echo "[demo] grasps planned: $ok/10 (figures in $GQCNN_OUT)"
if [ "$ok" -eq 10 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
