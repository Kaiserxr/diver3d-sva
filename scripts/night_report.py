"""Send the state of the overnight queue to a PRIVATE Hugging Face dataset of the logged-in account (see night.sh)."""
import re
import subprocess
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def clean(s):
    return re.sub(r'/home/[^/\s]+', '~', re.sub(r'\x1b\[[0-9;]*m', '', s.replace('\r', '\n')))


def tail(p, n):
    lines = [x for x in clean(p.read_text(encoding='utf-8', errors='replace')).split('\n') if x.strip()]
    return '\n'.join(x[:300] for x in lines[-n:])


try:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    disk = subprocess.run(['df', '-h', '--output=avail', '.'], capture_output=True, text=True).stdout.split()[-1]
except Exception:
    gpu = disk = '?'
out = [f'gpu {gpu} | free disk {disk}', tail(folder / 'night.txt', 60)]
for p in sorted(folder.glob('[0-9]*.log')):
    done = (folder / f'{p.stem}.done').exists()
    out.append(f'\n======== {p.stem}: {"done" if done else "failed" if (folder / f"{p.stem}.failed").exists() else "running"}\n{tail(p, 80)}')
if len(sys.argv) > 2:                     # --print: show it, send nothing
    print('\n'.join(out))
    sys.exit()
from huggingface_hub import HfApi         # noqa: E402
api = HfApi()
repo = api.whoami()['name'] + '/diver3d-lab-logs'
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
assert api.dataset_info(repo).private, f'{repo} is not private: nothing sent'
api.upload_file(path_or_fileobj='\n'.join(out).encode(), path_in_repo='status.txt', repo_id=repo, repo_type='dataset')
