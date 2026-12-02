"""Install an isolated CPU MoviePy environment; leave model environments alone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path('/data/yyy/TRACE-VL')
SOURCE = 'benchmarks/official_ovo_moviepy_environment_20261202'
ROOT = Path('/data/yyy/tracevl-ovo-moviepy-environment-20261202-002')
BASE = '/data/yyy/TRACE-VL/.venv/bin/python'
UV = '/root/.local/bin/uv'


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit')
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if not args.worker:
        if not re.fullmatch(r'[a-f0-9]{40}', args.commit or ''):
            raise ValueError('exact_commit_required')
        ROOT.mkdir(parents=True, exist_ok=False)
        for filename in ('install_a100.py', 'requirements.txt'):
            raw = subprocess.check_output(['git', '-C', str(REPO), 'show', args.commit + ':' + SOURCE + '/' + filename])
            (ROOT / filename).write_bytes(raw)
        write(ROOT / 'source-binding.json', {'commit': args.commit,
            'files': {name: sha(ROOT / name) for name in ('install_a100.py', 'requirements.txt')}})
        with (ROOT / 'install.private.log').open('xb') as output:
            child = subprocess.Popen(['/usr/bin/python3', str(ROOT / 'install_a100.py'), '--worker'],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        value = {'pid': child.pid, 'started_unix': time.time(), 'environment_only': True,
                 'new_training': False, 'official_quality_result': False}
        write(ROOT / 'launch.json', value)
        print('MOVIEPY_ENV_LAUNCH=' + json.dumps(value), flush=True)
        return
    env = {key: value for key, value in os.environ.items() if key not in ('PYTHONPATH', 'VIRTUAL_ENV')}
    env.update(CUDA_VISIBLE_DEVICES='', FFMPEG_BINARY='/usr/bin/ffmpeg', IMAGEIO_FFMPEG_EXE='/usr/bin/ffmpeg',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    target = ROOT / 'venv'
    python = str(target / 'bin/python')
    def run(phase, command):
        write(ROOT / 'status.json', {'phase': phase, 'updated_unix': time.time(), 'models_or_GPUs_used': False})
        subprocess.run(command, stdin=subprocess.DEVNULL, env=env, check=True, timeout=900)
    try:
        run('creating-isolated-CPU-venv', [UV, 'venv', '--python', BASE, str(target)])
        run('installing-pinned-build-tools', [UV, 'pip', 'install', '--python', python,
            'pip==24.3.1', 'setuptools==70.3.0'])
        run('installing-pinned-MoviePy-runtime', [python, '-m', 'pip', 'install', '--use-pep517',
            '--no-build-isolation', '--report', str(ROOT / 'install-report.private.json'),
            '-r', str(ROOT / 'requirements.txt')])
        run('checking-isolated-dependencies', [python, '-m', 'pip', 'check'])
        with (ROOT / 'freeze.txt').open('wb') as output:
            subprocess.run([python, '-m', 'pip', 'freeze', '--all'], env=env, stdout=output, check=True, timeout=60)
        probe = "from moviepy.editor import VideoFileClip;from moviepy.config import get_setting;import json;assert callable(VideoFileClip.subclip);print(json.dumps({'MoviePy_subclip_API':True,'FFMPEG_BINARY':get_setting('FFMPEG_BINARY')}))"
        run('checking-literal-MoviePy-API', [python, '-c', probe])
        write(ROOT / 'status.json', {'phase': 'environment-ready-runtime-admission-pending', 'complete': True,
            'updated_unix': time.time(), 'requirements_sha256': sha(ROOT / 'requirements.txt'),
            'freeze_sha256': sha(ROOT / 'freeze.txt'), 'python': python,
            'training_environment_changed': False, 'models_or_GPUs_used': False,
            'clock_admission_passed': False, 'official_quality_result': False})
    except Exception as error:
        write(ROOT / 'status.json', {'phase': 'held', 'updated_unix': time.time(),
            'error_type': type(error).__name__, 'private_log_written': True, 'models_or_GPUs_used': False})
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'complete': False, 'error_type': type(error).__name__, 'official_quality_result': False}), flush=True)
        sys.exit(1)
