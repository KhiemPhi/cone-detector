"""Lets scripts/queue_gpus.sh start a baseline in its own environment: --config names a file {"python": ..., "script": ..., "args": [...]}"""
import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument('--device', required=True)
p.add_argument('--config', required=True)
a = p.parse_args()
with open(a.config) as f:
    c = json.load(f)
python = os.path.expanduser(c['python'])
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.execv(python, [python, '-W', 'ignore', c['script'], '--device', a.device, *c['args']])
