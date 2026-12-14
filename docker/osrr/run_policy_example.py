"""Run examples/policy.py headless: print the planned grasp, save the figure.

Visualizer2D.show() is redirected to savefig() in $GQCNN_OUT (default: a temp
dir) and Visualizer2D.title() also prints the title, which holds the grasp
depth and Q value.
Usage: python docker/osrr/run_policy_example.py <args of examples/policy.py>
"""
import os
import runpy
import sys
import tempfile

import matplotlib.pyplot as plt
from visualization import Visualizer2D

OUT_DIR = os.environ.get("GQCNN_OUT") or tempfile.mkdtemp(prefix="gqcnn_demo_")
os.makedirs(OUT_DIR, exist_ok=True)
_title = Visualizer2D.title
_counter = {"n": 0}


def _print_title(text, *args, **kwargs):
    print("[demo] " + str(text), flush=True)
    return _title(text, *args, **kwargs)


def _save_instead_of_show(*args, **kwargs):
    _counter["n"] += 1
    name = os.environ.get("GQCNN_TAG", "policy") + "_%d.png" % _counter["n"]
    Visualizer2D.savefig(os.path.join(OUT_DIR, name))
    plt.close("all")


Visualizer2D.title = staticmethod(_print_title)
Visualizer2D.show = staticmethod(_save_instead_of_show)

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                      "examples", "policy.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
