"""Classification accuracy of a GQ-CNN on a Dex-Net tensor dataset split.

Usage:
  python docker/osrr/eval_split.py <model_dir> <tensor_dir> [--split val|train]
      [--indices <pkl>] [--max_files N]

<tensor_dir> holds depth_ims_tf_table_XXXXX.npz, hand_poses_XXXXX.npz and
robust_suction_wrench_resistance_XXXXX.npz. The split is read from
<model_dir>/<split>_indices_image_wise.pkl (the per-file datapoint indices
saved by the legacy trainer with the released Dex-Net 3.0 model) unless
--indices is given. Labels are robust_suction_wrench_resistance > 0.2
(paper / training cfg); prediction is positive when P(success) > 0.5.
"""
import argparse
import os
import pickle
import time

import numpy as np

from gqcnn.model import get_gqcnn_model
from gqcnn.utils import read_pose_data


def average_precision(labels, scores):
    order = np.argsort(-scores)
    hits = labels[order] == 1
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    return float(np.sum(precision[hits]) / max(1, hits.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("tensor_dir")
    parser.add_argument("--split", default="val")
    parser.add_argument("--indices", default=None)
    parser.add_argument("--metric", default="robust_suction_wrench_resistance")
    parser.add_argument("--thresh", type=float, default=0.2)
    parser.add_argument("--max_files", type=int, default=0)
    args = parser.parse_args()

    pkl = args.indices or os.path.join(
        args.model_dir, "%s_indices_image_wise.pkl" % args.split)
    with open(pkl, "rb") as f:
        split = pickle.load(f, encoding="latin1")
    files = sorted(split)
    if args.max_files:
        files = files[:args.max_files]

    gqcnn = get_gqcnn_model().load(args.model_dir)
    gqcnn.open_session()
    mode = gqcnn.gripper_mode
    scores, labels = [], []
    start = time.time()
    for n, im_file in enumerate(files):
        idx = np.asarray(split[im_file], dtype=np.int64)
        if idx.size == 0:
            continue
        suffix = im_file[len("depth_ims_tf_table_"):]

        def load(field, suffix=suffix):
            return np.load(os.path.join(args.tensor_dir,
                                        field + "_" + suffix))["arr_0"]

        ims = load("depth_ims_tf_table")[idx]
        poses = read_pose_data(load("hand_poses")[idx], mode)
        metric = load(args.metric)[idx]
        pred = gqcnn.predict(ims, poses)[:, 1]
        scores.append(pred)
        labels.append((metric > args.thresh).astype(np.uint8))
        if n % 250 == 0:
            print("[eval] file %d/%d (%.0f s)" %
                  (n + 1, len(files), time.time() - start),
                  flush=True)
    gqcnn.close_session()
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    acc = float(np.mean((scores > 0.5) == labels))
    print("[eval] split=%s files=%d datapoints=%d positives=%.1f%%" %
          (args.split, len(files), labels.size, 100.0 * labels.mean()))
    print("[eval] accuracy=%.2f%% error=%.2f%% AP=%.3f" %
          (100 * acc, 100 * (1 - acc), average_precision(labels, scores)))


if __name__ == "__main__":
    main()
