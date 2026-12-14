---
venue: ICRA
year: 2018
repo: BerkeleyAutomation__gqcnn
url: https://github.com/BerkeleyAutomation/gqcnn
commit: 499a609
paper: "Dex-Net 3.0: Computing Robust Vacuum Suction Grasp Targets in Point Clouds Using a New Analytic Model and Deep Learning"
languages: Python
ros: none (optional ROS 1 service not used)
upstream_docker: "Dockerfile broken (docker/gpu: CUDA 10.0 + tensorflow-gpu<=1.15, no Ampere kernels; Box downloads dead)"
replication_files: Dockerfile, .dockerignore, docker/osrr/ (run_demo.sh, run_policy_example.py, fetch_models.sh, fetch_dexnet3.sh, eval_split.py, make_released_split.py, train_dexnet3.sh)
base_image: nvcr.io/nvidia/tensorflow:23.03-tf1-py3
gpu_required: optional
data: "downloaded: GQCNN-3.0 model (79 MB) and Dex-Net 3.0 dataset (7.2 GB zip, 2.76M datapoints) from Google Drive; bundled example depth images"
demo: Dex-Net 3.0 CEM suction policy (released GQ-CNN 3.0) plans a grasp on each of the 10 bundled Primesense depth images
run_command: "bash docker/osrr/fetch_models.sh && docker build -t osrr/berkeleyautomation__gqcnn:demo . && docker run --rm --gpus all -v $PWD/models:/opt/gqcnn/models:ro osrr/berkeleyautomation__gqcnn:demo"
result: success
result_detail: "released GQCNN-3.0: 93.47% accuracy on the 551,828-point held-out split (paper 93.5%); retrained 15/25 epochs (2.4 h, RTX 3080 Laptop): 93.00%; demo 10/10 grasps planned"
fixes: Box links dead (Google Drive files from the Dex-Net page); TF1 on Ampere via NVIDIA TF1 image; autolab stack pins (autolab-core 1.1.1, visualization/perception --no-deps + trimesh, pyrender, pyglet<2, GLU, shapely, ffmpeg-python, future); ruamel.yaml<0.18; opencv-python 4.5.1 (trainer passes numpy-float rotation centre); headless policy wrapper; released split registered as a TensorDataset split
image_size: 16.8 GB
build_minutes: 4
work_minutes: 185
date: "2026-12-14"
---

## Summary

Dex-Net 3.0 trains a suction GQ-CNN on 2.8M synthetic depth-image/suction-grasp pairs
labelled by a compliant suction-contact wrench-resistance model. Its main learning claim is
**93.5% classification accuracy on a held-out validation set of about 552,000 datapoints**
(Sec. VI and App. IV); the physical YuMi pick rates (98/82/58%) need the robot and cannot be redone.
The `models/` and `datasets/` Box links in the repo return 404, but the Dex-Net project page
links Google Drive copies of the GQCNN-3.0 model and the Dex-Net 3.0 dataset. Both downloaded without login.

- The released GQCNN-3.0 model scores **93.47%** on its own held-out image-wise split
  (551,828 datapoints, read from the `val_indices_image_wise.pkl` saved with the model): it matches the paper.
- Retraining from scratch with the repo's `cfg/train_dex-net_3.0.yaml` on the **same split** with a reduced
  schedule (15 of 25 epochs, 517k steps, 2 h 26 min on an RTX 3080 Laptop) gives **93.00%** on the full split
  (paper 93.5%). The released model's own curve was at 93.16% at 500k steps, so the gap is the
  shorter schedule.
- Demo: the Dex-Net 3.0 suction policy (CEM over GQ-CNN) plans a grasp on all 10 bundled depth images.

This is a new replication (no earlier log).

## Repository

`gqcnn` v1.3.0 (TensorFlow 1.x): GQ-CNN and FC-GQ-CNN models, the trainer (`tools/train.py`, configs for
Dex-Net 2.0/2.1/3.0/4.0), grasp samplers and policies, analysis tools, an optional ROS 1 planner service,
and `docker/cpu|gpu` Dockerfiles (Ubuntu 16.04 / CUDA 10.0). The model and dataset download scripts in
`scripts/downloads/` point to `berkeley.box.com/shared/static/...` links that now return 404 (see also upstream
issues #133 and #140).

## Steps

1. **Downloads.** All Box links return 404 (`berkeley.app.box.com/public/static/... 404`). Upstream issue #133 says
   the files moved to Google Drive behind https://berkeleyautomation.github.io/dex-net/. The Dex-Net 3.0
   bit.ly links resolve to Drive files `GQ-Suction.zip` (79 MB, the GQCNN-3.0 model) and `dexnet_3.zip`
   (7.19 GB; it contains `dexnet_3.tar.gz`, which unpacks to `dexnet_09_13_17/` with `config.json` and
   `tensors/`: 2,760 files per field, 7.0 GB). Both download without login via
   `drive.usercontent.google.com/download?id=...&confirm=t` (about 5 MB/s, 17 min). `docker/osrr/fetch_models.sh` and
   `fetch_dexnet3.sh` wrap them.
2. **Image.** I did not try the upstream GPU Dockerfile: it uses CUDA 10.0 and tensorflow-gpu 1.15, which has no
   kernels for sm_86. The new root `Dockerfile` uses `nvcr.io/nvidia/tensorflow:23.03-tf1-py3`
   (TF 1.15.5, Python 3.8) and installs gqcnn with `pip -e . --no-deps`. The fixes needed, in order:
   - `ModuleNotFoundError: trimesh`, then `pyrender`, `ffmpeg`, `past`, `shapely`, then
     `ImportError: Library "GLU" not found`. `visualization` 1.0.0 and `autolab-perception` 1.0.0 are
     installed `--no-deps` (their full dependencies pull TF2 and sensor SDKs), so only what their imports
     need was added: trimesh, pyrender 0.1.45 with pyglet<2, shapely, ffmpeg-python, future, and libglu1-mesa.
   - `AttributeError` from `ruamel.yaml` (`load` was removed in 0.18; autolab_core's YamlConfig uses it): pinned `ruamel.yaml<0.18`.
   - The trainer's augmentation calls `cv2.getRotationMatrix2D(tuple(self.im_center), ...)` with numpy floats, and
     recent OpenCV raises `TypeError: Can't parse 'center'`. This killed the loader process and left
     training hung. Pinned `opencv-python==4.5.1.48`.
3. **Demo.** `examples/policy.py` shows its result only in a matplotlib window. `docker/osrr/run_policy_example.py`
   runs it unchanged through `runpy`, but redirects `Visualizer2D.show` to `savefig` and echoes
   `Visualizer2D.title`, which carries the grasp depth and Q value. `docker/osrr/run_demo.sh` runs the 10 calls of
   `scripts/policies/run_all_dex-net_3.0_examples.sh` and prints `[demo] RESULT: PASS` if all 10 figures are written.
4. **Evaluating the released model.** `docker/osrr/eval_split.py` loads the model with `get_gqcnn_model().load()` and
   predicts on the datapoints listed in the model's `val_indices_image_wise.pkl` (per-file local indices,
   551,828 in total, matching the paper's "approximately 552,000"). Labels are
   `robust_suction_wrench_resistance > 0.2`, and a prediction is positive when P > 0.5. The full pass takes 1 min 48 s on the GPU.
5. **Training.** The current trainer needs a `TensorDataset` split. `docker/osrr/make_released_split.py` turns the
   released model's validation indices into global indices and registers them as split `released_image_wise`
   (2,207,232 train / 551,828 val). The retrained model is therefore validated on exactly the released model's
   held-out images. `docker/osrr/train_dexnet3.sh` runs `tools/train.py` with `cfg/train_dex-net_3.0.yaml`,
   changing only `num_epochs` and evaluating and saving every epoch. The learning-rate decay depends on the
   dataset size, not on the epoch count, so this is the paper's schedule truncated.
   Throughput was about 74 steps/s (batch 64, 1.2 GB VRAM, 3 loader processes), or 7.7 min per epoch. The full
   25 epochs (862k steps) plus validations would take about 3.3 h, over the 3 h cap, so I used 15 epochs (517k steps).
   It ran from 03:19 to 05:45, 2 h 26 min wall time; the paper reports about 12 h on three Titan X GPUs.

## Result

Demo (`docker run --rm --gpus all -v $PWD/models:/opt/gqcnn/models:ro osrr/berkeleyautomation__gqcnn:demo`):

```
[demo] === example 0 ===
examples/policy.py INFO     Planning took 2.097 sec
[demo] Planned grasp at depth 0.707m with Q=0.600
...
[demo] === example 2 ===
[demo] Planned grasp at depth 0.715m with Q=0.790
...
[demo] === example 9 ===
examples/policy.py INFO     Planning took 2.061 sec
[demo] Planned grasp at depth 0.696m with Q=0.594
[demo] grasps planned: 10/10 (figures in /out)
[demo] RESULT: PASS
```

Q values over the 10 images range from 0.23 to 0.79. In the saved figures the suction point lies on the object
(for example, the centre of the bottle in example 2).

Released GQCNN-3.0 on its held-out split:

```
[eval] split=val files=2760 datapoints=551828 positives=9.7%
[eval] accuracy=93.47% error=6.53% AP=0.702
```

Retrained, 15 epochs, the same split (in-training validation uses 1,000 random files; the last line covers the full split):

```
[train] iter 34488 val_error 8.33%
[train] iter 103464 val_error 7.88%
[train] iter 172440 val_error 7.50%
[train] iter 275904 val_error 7.33%
[train] iter 379368 val_error 7.10%
[train] iter 448344 val_error 7.17%
[train] iter 517319 val_error 7.17%
[eval] split=val files=2760 datapoints=551828 positives=9.7%
[eval] accuracy=93.00% error=7.00% AP=0.669
```

| model | steps | held-out accuracy (551,828 points) |
|---|---|---|
| paper (Sec. VI, App. IV) | 25 epochs (~860k) | 93.5% |
| released GQCNN-3.0 | 850k | 93.47% |
| released model's own curve at 500k (saved `val_errors.npy`) | 500k | 93.16% |
| retrained here (RTX 3080 Laptop) | 517k (15 epochs) | 93.00% |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__gqcnn.git
cd BerkeleyAutomation__gqcnn
bash docker/osrr/fetch_models.sh                      # models/GQCNN-3.0
docker build -t osrr/berkeleyautomation__gqcnn:demo .
docker run --rm --gpus all -v "$PWD/models:/opt/gqcnn/models:ro" osrr/berkeleyautomation__gqcnn:demo

# Dex-Net 3.0 dataset (7.2 GB zip, 7 GB unpacked)
bash docker/osrr/fetch_dexnet3.sh <data>
tar -xzf <data>/unzipped/dexnet_3/dexnet_3.tar.gz -C <data>      # -> <data>/dexnet_09_13_17
# held-out accuracy of the released model
docker run --rm --gpus all -v <data>/dexnet_09_13_17:/data:ro -v "$PWD/models:/opt/gqcnn/models:ro" \
  osrr/berkeleyautomation__gqcnn:demo python docker/osrr/eval_split.py models/GQCNN-3.0 /data/tensors
# retrain on the same split (15 epochs ~2.5 h on an RTX 3080 Laptop; 25 = the paper's schedule)
docker run --rm --gpus all --shm-size=2g -e GQCNN_MODELS=/trained -v <data>/dexnet_09_13_17:/data \
  -v <out>:/trained -v "$PWD/models:/opt/gqcnn/models:ro" osrr/berkeleyautomation__gqcnn:demo \
  bash docker/osrr/train_dexnet3.sh /data 15
```

## Limitations / notes

- The physical experiments (ABB YuMi, Primesense, 98/82/58% pick success on Basic/Typical/Adversarial objects)
  need the robot and objects and were not reproduced.
- Training used 15 of the 25 epochs because the full schedule exceeds the 3 GPU-hour cap; 93.00% vs 93.5% is in line
  with the released model's own curve at the same step count. Validation every epoch (on 1,000 of 2,760 files) is noisy (±0.5%).
- The dataset is imbalanced (9.7% positives), so always predicting "fail" scores 90.3%. AP is 0.70 (released) and 0.67 (retrained).
- Hand-pose columns: `read_pose_data` with `legacy_suction` uses columns 2 and 4 (depth, approach angle). The dataset README
  says "columns 2 and 3", but column 3 is empty in its own table.
- Data is not in the image: the model (79 MB) and dataset (7.2 GB) are fetched from Google Drive. These links could move again.
- CPU path: the same image runs without `--gpus`, with TF on the CPU (slower; not timed).
- The image is 16.8 GB because of the NVIDIA TF1 base.
