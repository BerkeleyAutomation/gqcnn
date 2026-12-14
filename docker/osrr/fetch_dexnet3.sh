#!/bin/bash
# Download the Dex-Net 3.0 suction dataset (dexnet_3.zip, 7.2 GB; ~2.76k tensor files,
# 2.76M datapoints) into <dest>/dex-net_3.0. Usage: fetch_dexnet3.sh <dest>
# Replaces the dead Box link of scripts/downloads/datasets/download_dex-net_3.0.sh with the
# Google Drive file linked from berkeleyautomation.github.io/dex-net ("Dataset", Dex-Net 3.0).
set -euo pipefail
dest=${1:?usage: fetch_dexnet3.sh <dest>}
mkdir -p "$dest"
curl -fL -o "$dest/dexnet_3.zip" \
    "https://drive.usercontent.google.com/download?id=1NmyAtDqr_RXSFbn293nMqWikzuiw4Jr4&export=download&confirm=t"
unzip -q "$dest/dexnet_3.zip" -d "$dest/unzipped"
echo "Contents:"; ls "$dest/unzipped"
