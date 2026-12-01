"""Stage this fixed source bundle from an exact Git commit; CPU tests on A100."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--commit', required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
assert re.fullmatch(r'[0-9a-f]{40}', args.commit)
assert not args.out.exists()
relative = 'research_proposals/ordered_visual_adapter_20261201/integration/a100-source-bundle.tar.gz'
raw = subprocess.check_output(['git', '-C', '/data/yyy/TRACE-VL', 'show', args.commit + ':' + relative], timeout=30)
assert hashlib.sha256(raw).hexdigest() == 'f171fa0a819694f2cfa9b0ced01bfc0d4dd367fc6eb0537a7859cddeb91ee580'
args.out.mkdir(parents=True, exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
    members = archive.getmembers()
    assert len(members) == 192 and len({item.name for item in members}) == len(members)
    for item in members:
        path = Path(item.name)
        assert item.isfile() and not path.is_absolute() and '..' not in path.parts
        target = args.out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(archive.extractfile(item).read())
process = subprocess.run(['/data/yyy/TRACE-VL/.venv/bin/python', '-B', str(args.out / 'run_cpu_a100.py')],
                         env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                         capture_output=True, text=True, timeout=720)
(args.out / 'CPU-stage.log').write_text(process.stdout + process.stderr)
proof = args.out / 'CPU_QUALIFICATION.json'
result = {'staged': True, 'git_commit': args.commit, 'CPU_exit_code': process.returncode,
          'proof': json.loads(proof.read_text()) if proof.exists() else None,
          'GPU_used': False, 'full_training_started': False}
if not proof.exists():
    result['CPU_wrapper_error'] = (process.stdout + process.stderr)[-6000:]
print('ORDERED_INTEGRATION_CPU=' + json.dumps(result), flush=True)
