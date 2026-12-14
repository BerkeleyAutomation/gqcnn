#!/bin/bash
# Download the released Dex-Net 3.0 suction GQ-CNN (GQ-Suction.zip, 79 MB) into ./models/GQCNN-3.0.
# The Berkeley Box links in scripts/downloads/models/download_models.sh return 404 since 2024;
# the Dex-Net project page (berkeleyautomation.github.io/dex-net, "Pretrained GQ-CNN" under
# Dex-Net 3.0) now points to this Google Drive file.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p models
if [ ! -d models/GQCNN-3.0 ]; then
    tmp=$(mktemp -d)
    curl -fL -o "$tmp/GQ-Suction.zip" \
        "https://drive.usercontent.google.com/download?id=1XT5iy22NWFUGI6_TowOawXQvQQ2w8GjN&export=download&confirm=t"
    unzip -q "$tmp/GQ-Suction.zip" -d "$tmp"
    mv "$tmp/GQ-Suction" models/GQCNN-3.0
    rm -rf "$tmp"
fi
ls models/GQCNN-3.0
