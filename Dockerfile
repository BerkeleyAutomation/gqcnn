# GQ-CNN (Dex-Net 2.0/3.0/4.0) on TensorFlow 1.15 for Ampere GPUs (OSRR replication).
#
# The upstream docker/gpu Dockerfile uses CUDA 10.0 + tensorflow-gpu<=1.15, which has no
# kernels for RTX 30xx GPUs; this image uses NVIDIA's maintained TF1 build (TF 1.15.5,
# CUDA 12.1, Python 3.8) instead.
#
# Build:
#   docker build -t osrr/berkeleyautomation__gqcnn:demo .
# Demo (Dex-Net 3.0 suction policy on the bundled single-object depth images; needs the
# released GQCNN-3.0 model, downloaded by docker/osrr/fetch_models.sh into ./models):
#   bash docker/osrr/fetch_models.sh
#   docker run --rm --gpus all -v "$PWD/models:/opt/gqcnn/models:ro" osrr/berkeleyautomation__gqcnn:demo
# Evaluate / train on the Dex-Net 3.0 dataset (7.2 GB zip, see docker/osrr/fetch_dexnet3.sh
# and docker/REPLICATION_LOG.md; <data>/dexnet_09_13_17 is the unpacked dataset):
#   docker run --rm --gpus all -v <data>/dexnet_09_13_17:/data:ro -v "$PWD/models:/opt/gqcnn/models:ro" \
#     osrr/berkeleyautomation__gqcnn:demo python docker/osrr/eval_split.py models/GQCNN-3.0 /data/tensors
#   docker run --rm --gpus all --shm-size=2g -e GQCNN_MODELS=/trained -v <data>/dexnet_09_13_17:/data \
#     -v <out>:/trained -v "$PWD/models:/opt/gqcnn/models:ro" osrr/berkeleyautomation__gqcnn:demo \
#     bash docker/osrr/train_dexnet3.sh /data 15
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

ENV DEBIAN_FRONTEND=noninteractive \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libsm6 libxext6 libxrender1 libglib2.0-0 libgl1 libglu1-mesa unzip curl \
    && rm -rf /var/lib/apt/lists/*

# autolab_core 1.x holds the image/point-cloud classes used by gqcnn 1.3. "visualization"
# and autolab-perception are installed without deps (their full deps pull TF2 / sensor SDKs);
# only what their imports need is added (trimesh, pyrender + pyglet<2 + GLU, shapely,
# ffmpeg-python, future). ruamel.yaml<0.18 keeps the yaml.load API autolab_core uses.
# Visualizer2D (matplotlib, Agg backend) is all the demo uses. opencv-python 4.5.1 still
# accepts the numpy-float rotation centre passed by the trainer's augmentation (newer: TypeError).
RUN python -m pip install --no-cache-dir \
        "autolab-core==1.1.1" "opencv-python==4.5.1.48" "scikit-learn<1.4" "scikit-image<0.22" \
        gputil psutil "numpy<1.24" trimesh "pyrender==0.1.45" "pyglet<2" shapely \
        ffmpeg-python future pyserial "ruamel.yaml<0.18" \
    && python -m pip install --no-cache-dir --no-deps "visualization==1.0.0" "autolab-perception==1.0.0"

WORKDIR /opt/gqcnn
COPY . /opt/gqcnn
RUN python -m pip install --no-cache-dir --no-deps -e . \
    && useradd -m -u 1000 gqcnn && mkdir -p models && chown -R gqcnn /opt/gqcnn

USER gqcnn
CMD ["bash", "docker/osrr/run_demo.sh"]
