"""Validate the fixed controller on A100, then start the reviewed whole queue."""
import argparse
import hashlib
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
assert json.loads((root / 'CPU_QUALIFICATION_v3.json').read_text())['passed'] is True
receipt = Path('/data/yyy/tracevl-runs/ordered-visual-single-gpu-engineering-20261201-002/export/receipt.json')
assert hashlib.sha256(receipt.read_bytes()).hexdigest() == 'c12313dc41e6d23e3f20b67a209f2e53628393a70949f8a679fa822eb01e1180'
package = root / 'orchestration'
package.mkdir(exist_ok=False)
prefix = 'research_proposals/ordered_visual_adapter_20261201/integration/orchestration/'
def blob(name):
    return subprocess.check_output(['git', '-C', '/data/yyy/TRACE-VL', 'show', args.commit + ':' + prefix + name], timeout=30)
raw = blob('source-manifest.json')
assert hashlib.sha256(raw).hexdigest() == '345112b3fb775300de3c66feffab967d285c490dab762d2b7854df3d066d288d'
(package / 'source-manifest.json').write_bytes(raw)
for name, wanted in json.loads(raw)['files'].items():
    relative = Path(name)
    assert not relative.is_absolute() and '..' not in relative.parts
    content = blob(name)
    assert hashlib.sha256(content).hexdigest() == wanted
    target = package / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
python = '/data/yyy/TRACE-VL/.venv/bin/python'
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'USE_HUB_KERNELS': 'NO',
       'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
       'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
       'TRACE_WANDB': '0', 'TRACE_SWANLAB': '0', 'WANDB_MODE': 'offline'}
commands = [
    ('controller-contracts', [python, '-B', '-m', 'unittest', 'discover', '-s', str(package / 'tests'), '-p', 'test_*.py', '-v']),
    ('controller-static', ['/data/yyy/TRACE-VL/.venv/bin/ruff', 'check', '--select', 'F,E9', str(package)])]
results = []
for name, command in commands:
    started = time.monotonic()
    p = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=240)
    output = p.stdout + p.stderr
    with (root / ('CPU-' + name + '.log')).open('x') as handle:
        handle.write(output)
    results.append({'suite': name, 'exit_code': p.returncode, 'seconds': time.monotonic() - started, 'output': output})
proof = {'complete': True, 'passed': all(x['exit_code'] == 0 for x in results),
         'source_manifest_sha256': hashlib.sha256(raw).hexdigest(), 'suites': results,
         'GPU_used': False, 'quality_used': False}
with (root / 'CPU_ORCHESTRATION.json').open('x') as handle:
    json.dump(proof, handle, indent=2)
    handle.write('\n')
if not proof['passed']:
    print('ORDERED_CONTROLLER_START=' + json.dumps({'CPU': proof, 'launched': False}), flush=True)
    raise SystemExit(0)
os.umask(0o077)
launch_root = root / 'orchestration-launch'
launch_root.mkdir(mode=0o700, exist_ok=False)
with (launch_root / 'PRIVATE-controller.log').open('xb') as log:
    child = subprocess.Popen([python, '-B', str(package / 'controller.py')], cwd=root, env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
launch = {'launched': True, 'pid': child.pid, 'start_unix': time.time(),
          'source_manifest_sha256': proof['source_manifest_sha256'],
          'source_release': 'c2559e24575e1d622b9927a4e026388da72442e9be4d45c1575ac5b747ca1669',
          'sequence': 'reuse T CP2; S/F CP2; all-arm audit; full256 T/S/F; six complete development populations; final analysis',
          'quality_root': '/data/yyy/tracevl-runs/ordered-visual-continuation-20261201-001',
          'partial_quality_read': False}
with (launch_root / 'launch.json').open('x') as handle:
    json.dump(launch, handle, indent=2)
    handle.write('\n')
print('ORDERED_CONTROLLER_START=' + json.dumps({'CPU': proof, 'launched': True, 'launch': launch}), flush=True)
