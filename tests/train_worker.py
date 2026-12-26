"""Runs train_adapter from a subprocess, optionally sending SIGTERM to one rank after some steps.

usage: train_worker.py FOLDER STEPS [KILL_STEP KILL_RANK]
"""
import os
import signal
import sys

from mergedet import train, utils
from mergedet.config import load_config

folder, steps = sys.argv[1], int(sys.argv[2])
utils.init_processes()
if len(sys.argv) > 3 and utils.rank() == int(sys.argv[4]):
    real, calls = train.detection_loss, []

    def loss_then_kill(*args):
        calls.append(1)
        if len(calls) == int(sys.argv[3]):
            os.kill(os.getpid(), signal.SIGTERM)
        return real(*args)

    train.detection_loss = loss_then_kill
train.train_adapter(load_config("configs/synthetic.yaml"), folder, 1, "A", 0, 1e-3, steps)
