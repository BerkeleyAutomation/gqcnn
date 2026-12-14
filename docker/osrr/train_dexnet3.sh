#!/bin/bash
# Train a Dex-Net 3.0 suction GQ-CNN on a reduced schedule, then report its validation error.
# Usage (inside the image, dataset mounted writable: the split is written there):
#   bash docker/osrr/train_dexnet3.sh <dataset_dir> [num_epochs] [model_name]
# <dataset_dir> is the unpacked dexnet_09_13_17 folder (config.json + tensors/). If
# models/GQCNN-3.0 is present, the released model's train/val split is reused
# (docker/osrr/make_released_split.py) and the result is evaluated on its full val set.
# The paper's schedule is cfg/train_dex-net_3.0.yaml (25 epochs, batch 64); the second argument
# num_epochs (the paper schedule truncated: same LR decay) and validates/saves every epoch.
set -euo pipefail
cd "$(dirname "$0")/../.."
data=${1:?usage: train_dexnet3.sh <dataset_dir> [num_epochs] [model_name]}
epochs=${2:-2}
name=${3:-GQCNN-3.0-osrr}
out=${GQCNN_MODELS:-models}
cfg=$(mktemp --suffix=.yaml)
sed -e "s/^num_epochs: .*/num_epochs: ${epochs}/" \
    -e "s/^eval_frequency: .*/eval_frequency: 1/" \
    -e "s/^save_frequency: .*/save_frequency: 1/" \
    cfg/train_dex-net_3.0.yaml > "$cfg"
split=image_wise
if [ -f models/GQCNN-3.0/val_indices_image_wise.pkl ]; then
    split=released_image_wise
    python docker/osrr/make_released_split.py "$data" models/GQCNN-3.0 "$split"
fi
python tools/train.py "$data" --split_name "$split" --config_filename "$cfg" \
    --name "$name" --output_dir "$out"
python - "$out/$name" <<'PY'
import sys
import numpy as np
d = sys.argv[1]
err = np.load(d + "/val_errors.npy")
it = np.load(d + "/val_eval_iters.npy")
for i, e in zip(it, err):
    print("[train] iter %d val_error %.2f%%" % (i, e))
print("[train] final val accuracy %.2f%%" % (100 - err[-1]))
PY
if [ "$split" = released_image_wise ]; then
    python docker/osrr/eval_split.py "$out/$name" "$data/tensors" \
        --indices models/GQCNN-3.0/val_indices_image_wise.pkl
fi
