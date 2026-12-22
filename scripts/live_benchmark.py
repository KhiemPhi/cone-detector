"""Streamed training at the pace of the camera, alone on one GPU (validation protocol).
1. waits until the GPU is idle  2. times the steps of a task that has a previous detector (2 steps per arrival, task 2 only)
3. sets the steps per arrival to what fits in the time 16 kept frames take to record, and runs all tasks streamed from the first.
python scripts/live_benchmark.py <gpu>"""
import json, os, re, shutil, subprocess, sys, time
gpu, R, PY = sys.argv[1], 'logs/yolo26n/core50/inc10', os.path.expanduser('~/venvs/research/bin/python')
busy = lambda: subprocess.run(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
while busy():
    time.sleep(30)
base = json.load(open('configs/yolo26n/core50_val11_native_stream4.json'))

def run(name, extra, **settings):
    json.dump(dict(base, prefix='cone_native_val_' + name, **settings), open(f'configs/yolo26n/core50_val11_native_{name}.json', 'w'), indent=4)
    log = f'logs/core50_val11_native_{name}.out'
    with open(log, 'w') as f:
        code = subprocess.run([PY, 'main_cone_native.py', '--device', gpu, '--config', f'configs/yolo26n/core50_val11_native_{name}.json', *extra], stdout=f, stderr=subprocess.STDOUT).returncode
    open(log, 'a').write(f'EXIT {code}\n')
    return open(log, errors='ignore').read()

d = f'{R}/cone_native_val_live_timing/seed0'
shutil.rmtree(d, ignore_errors=True)
os.makedirs(d + '/runs')
shutil.copytree(f'{R}/cone_native_val_shuffled12/seed0/runs/task1', d + '/runs/task1')
shutil.copy(f'{R}/cone_native_val_shuffled12/seed0/memory_task1.pt', d)
speed = float(re.findall(r'\(([0-9.]+) steps/s', run('live_timing', ['--max-tasks', '2', '--max-test', '64']))[-1])
chunk = base['batch_size'] // 2 / base.get('stream_fps', 2.)          # seconds in which the frames of one arrival are recorded
updates = max(1, int(.9 * speed * chunk))
print(f'alone on the GPU: {speed} steps/s; {chunk:.0f} s per arrival -> {updates} steps per arrival', flush=True)
run('live', [], stream_updates=updates, epochs=12, later_epochs=12, train={k: v for k, v in base['train'].items() if k != 'warmup_epochs'})
