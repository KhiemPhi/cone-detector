"""Runs a main_*.py so that running out of GPU memory stops it: ultralytics would otherwise halve the batch in the first epoch of a
training and go on with only a warning, which changes the number of steps of that task.
python scripts/strict_run.py main_protocol.py --device 0 --config configs/yolo26n/<name>.json"""
import os, runpy, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[sys.argv.index('--device') + 1]      # before torch is imported
sys.path.insert(0, os.getcwd())
from ultralytics.utils import callbacks
callbacks.default_callbacks['on_train_epoch_start'].append(lambda t: setattr(t, '_oom_retries', 3))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
