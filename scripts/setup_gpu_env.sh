#!/usr/bin/env bash
# Reproduce the validated single-H100 Python environment.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV_BIN:-${HOME}/.local/bin/uv}"
PYTHON_VERSION="$(cat "$PROJECT_ROOT/.python-version")"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.python-runtime"
export UV_CACHE_DIR="$PROJECT_ROOT/.uv-cache"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
  echo "GPU devices are not accessible. Run this script from a GPU-enabled execution context." >&2
  exit 1
fi
if [[ ! -x "$UV_BIN" ]]; then
  echo "uv was not found at $UV_BIN; set UV_BIN to its executable path." >&2
  exit 1
fi

"$UV_BIN" python install "$PYTHON_VERSION" --install-dir "$UV_PYTHON_INSTALL_DIR" --no-bin
if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  "$UV_BIN" venv --managed-python --python "$PYTHON_VERSION" --seed \
    --prompt CENG5410 "$PROJECT_ROOT/.venv"
fi
"$PROJECT_ROOT/.venv/bin/python" - "$PROJECT_ROOT" "$PYTHON_VERSION" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
assert sys.version.split()[0] == sys.argv[2], "Existing .venv uses a different Python version"
assert Path(sys.base_prefix).is_relative_to(root / '.python-runtime'), "Existing .venv uses an external Python"
PY

REQUIREMENTS="$PROJECT_ROOT/requirements-gpu.lock.txt"
if [[ ! -f "$REQUIREMENTS" ]]; then
  REQUIREMENTS="$PROJECT_ROOT/requirements-gpu.txt"
fi
# curl can reach the official wheel endpoint in this container's proxy setup;
# uv's direct request to that endpoint times out. Verify and reuse a local wheel.
"$PROJECT_ROOT/.venv/bin/python" - "$PROJECT_ROOT" "$REQUIREMENTS" <<'PY'
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import parse_qs, unquote, urldefrag, urlsplit

root = Path(sys.argv[1])
requirements = Path(sys.argv[2])
lines = requirements.read_text().splitlines()
origins = [line for line in lines if line.startswith('vllm @ ')]
assert len(origins) == 1, 'Expected one pinned vLLM wheel'
url, fragment = urldefrag(origins[0].partition('@')[2].strip())
checksum = parse_qs(fragment)['sha256'][0]
assert re.fullmatch('[0-9a-f]{64}', checksum), 'Expected a SHA-256 checksum'
cache = root / '.cache/wheels'
cache.mkdir(parents=True, exist_ok=True)
wheel = cache / unquote(Path(urlsplit(url).path).name)

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

if not wheel.exists():
    with tempfile.NamedTemporaryFile(dir=cache, suffix='.partial', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                        '--connect-timeout', '30', '--max-time', '900',
                        '--output', str(temporary), url], check=True)
        assert digest(temporary) == checksum, 'Downloaded vLLM wheel checksum mismatch'
        temporary.replace(wheel)
    finally:
        temporary.unlink(missing_ok=True)
assert digest(wheel) == checksum, f'Cached vLLM wheel checksum mismatch: {wheel}'
print(f'Using verified vLLM wheel: {wheel}', flush=True)

resolved = []
for line in lines:
    if line.startswith('vllm @ '):
        line = f'vllm @ {wheel.as_uri()}#sha256={checksum}'
    elif line.startswith('-r '):
        line = '-r ' + str(requirements.parent / line[3:])
    resolved.append(line)
(root / '.cache/requirements-gpu-install.txt').write_text('\n'.join(resolved) + '\n')
PY
"$UV_BIN" pip install --python "$PROJECT_ROOT/.venv/bin/python" \
  --link-mode=hardlink --torch-backend=cu129 -r "$PROJECT_ROOT/.cache/requirements-gpu-install.txt"
"$UV_BIN" pip check --python "$PROJECT_ROOT/.venv/bin/python"
echo "Activate with: source $PROJECT_ROOT/.venv/bin/activate"
