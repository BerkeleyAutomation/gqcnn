"""Register the released GQCNN-3.0 train/val split as a TensorDataset split.

Usage:
  python docker/osrr/make_released_split.py <dataset_dir> <model_dir> \
      [split_name]

<model_dir>/val_indices_image_wise.pkl maps each depth_ims_tf_table_XXXXX.npz
file to the local indices of its validation datapoints; they are converted to
global indices (file number * datapoints_per_file + local index) and saved
with TensorDataset.make_split(val_indices=...), so a newly trained model is
validated on exactly the held-out set of the released model.
"""
import os
import pickle
import sys

import numpy as np
from autolab_core import TensorDataset


def main():
    dataset_dir, model_dir = sys.argv[1], sys.argv[2]
    split_name = sys.argv[3] if len(sys.argv) > 3 else "released_image_wise"
    dataset = TensorDataset.open(dataset_dir)
    if dataset.has_split(split_name):
        print("split %s already exists" % split_name)
        return
    per_file = dataset.datapoints_per_file
    pkl = os.path.join(model_dir, "val_indices_image_wise.pkl")
    with open(pkl, "rb") as f:
        val_map = pickle.load(f, encoding="latin1")
    val = []
    for name, idx in val_map.items():
        num = int(name.split("_")[-1].split(".")[0])
        val.append(num * per_file + np.asarray(idx, dtype=np.int64))
    val = np.sort(np.concatenate(val))
    train, val = dataset.make_split(split_name, val_indices=val)[:2]
    print("split %s: %d train, %d val datapoints" % (split_name, len(train),
                                                     len(val)))


if __name__ == "__main__":
    main()
