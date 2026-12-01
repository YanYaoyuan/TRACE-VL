"""Validate the reviewed v2 extension, then launch finite actual-TRAIN admission."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--commit', required=True)
args = parser.parse_args()
assert re.fullmatch(r'[0-9a-f]{40}', args.commit)
root = Path('/data/yyy/tracevl-ordered-training-integration-20261201-002')
prior = json.loads((root / 'CPU_QUALIFICATION.json').read_text())
assert next(s for s in prior['suites'] if s['suite'] == 'integration-contracts')['exit_code'] == 0
assert hashlib.sha256((root / 'source-manifest.json').read_bytes()).hexdigest() == '47a06807b39c9d0e872668ace1f7aa27d54c6482f9e08fa9cd54c4f5be0c6e1d'
extension = root / 'engineering-v3'
extension.mkdir(exist_ok=False)
prefix = 'research_proposals/ordered_visual_adapter_20261201/integration/engineering-v3/'
for name in ('probe.py', 'test_probe.py', 'README.md', 'source-manifest.json'):
    raw = subprocess.check_output(['git', '-C', '/data/yyy/TRACE-VL', 'show', args.commit + ':' + prefix + name], timeout=30)
    (extension / name).write_bytes(raw)
manifest = extension / 'source-manifest.json'
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == 'e9325b99b9c18bae3e2cbb51dfc3f281ab9205d4db0f9e8cf2879843dee2dab9'
for name, wanted in json.loads(manifest.read_text())['files'].items():
    assert Path(name).name == name and hashlib.sha256((extension / name).read_bytes()).hexdigest() == wanted
python = '/data/yyy/TRACE-VL/.venv/bin/python'
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'USE_HUB_KERNELS': 'NO',
       'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
       'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
       'TOKENIZERS_PARALLELISM': 'false', 'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0',
       'WANDB_MODE': 'offline', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
       'PYTHONPATH': str(root / 'source/src')}
package = root / 'source/src/trace_vl/core_vlm'
commands = [
    ('engineering-v3-contracts', [python, '-B', '-m', 'unittest', 'discover', '-s', str(extension), '-p', 'test_*.py', '-v']),
    ('static-check-v3', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', '--select', 'F,E9',
                         *[str(package / name) for name in ('train.py', 'native.py', 'ordered_training.py', 'ordered_native.py', 'ordered_visual_adapter.py', 'ordered_evaluate.py')], str(root / 'tests'), str(extension)])]
results = []
for name, command in commands:
    started = time.monotonic()
    p = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=180)
    output = p.stdout + p.stderr
    with (root / ('CPU-' + name + '.log')).open('x') as handle:
        handle.write(output)
    results.append({'suite': name, 'exit_code': p.returncode, 'seconds': time.monotonic() - started, 'output': output})
proof = {'complete': True, 'passed': all(x['exit_code'] == 0 for x in results),
         'unchanged_integration_contracts_previously_passed': 18,
         'extension_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
         'suites': results, 'GPU_used': False, 'full_training_started': False}
with (root / 'CPU_QUALIFICATION_v3.json').open('x') as handle:
    json.dump(proof, handle, indent=2)
    handle.write('\n')
if not proof['passed']:
    print('ORDERED_V3_GATE=' + json.dumps({'CPU': proof, 'GPU_probe_launched': False}), flush=True)
    raise SystemExit(0)
spec = importlib.util.spec_from_file_location('reviewed_engineering_probe', extension / 'probe.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
gpu = module.free_gpu_guard()
out = Path('/data/yyy/tracevl-runs/ordered-visual-single-gpu-engineering-20261201-002')
out.mkdir(exist_ok=False, mode=0o700)
release_id = json.loads((root / 'source/ordered-release.json').read_text())['id']
command = ['/usr/bin/timeout', '--signal=TERM', '--kill-after=30s', '960s', python, '-B',
           str(extension / 'probe.py'), '--source-root', str(root / 'source'),
           '--expected-release-id', release_id, '--engineering-manifest-sha256', proof['extension_manifest_sha256'],
           '--parent', '/data/yyy/tracevl-runs/native-calibration-20261201-001/train/none/checkpoint-000256',
           '--model', '/data/yyy/tracevl-data/core-pool-probe-2efc7cc/model',
           '--manifest', '/data/yyy/tracevl-runs/native-calibration-20261201-001/train.jsonl',
           '--media-index', '/data/yyy/tracevl-runs/native-calibration-20261201-001/train-media-index.json',
           '--private-root', str(out / 'private'), '--receipt', str(out / 'export/receipt.json'), '--wall-seconds', '900']
with (out / 'PRIVATE-runtime.log').open('xb') as log:
    child = subprocess.Popen(command, cwd=root, env={**env, 'CUDA_VISIBLE_DEVICES': '0'},
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
launch = {'launched': True, 'pid': child.pid, 'start_unix': time.time(), 'GPU': 0,
          'source_release_id': release_id, 'probe_sha256': hashlib.sha256((extension / 'probe.py').read_bytes()).hexdigest(),
          'wall_budget_seconds': 900, 'full_training_started': False, 'benchmark_quality_scored': False, 'GPU_guard': gpu}
with (out / 'launch.json').open('x') as handle:
    json.dump(launch, handle, indent=2)
    handle.write('\n')
print('ORDERED_V3_GATE=' + json.dumps({'CPU': proof, 'GPU_probe_launched': True, 'launch': launch}), flush=True)
