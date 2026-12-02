#!/usr/bin/env python3
"""Download and verify pinned, public llama.cpp and Qwen artifacts locally."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TAG = 'b12893'
ENGINE_SHA = '9b593d8aa6aaa361ba68f279cbfa6c95ccff26e826152f26ff320af754693507'
REV = '91cad51170dc346986eccefdc2dd33a9da36ead9'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, expected):
    if dest.exists() and sha256(dest) == expected:
        print('Verified existing', dest.name, flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['curl', '-L', '--fail', '--retry', '3', '--continue-at', '-',
                    '--output', str(dest), url], check=True)
    actual = sha256(dest)
    if actual != expected:
        raise RuntimeError('SHA256 mismatch for %s: %s' % (dest, actual))
    print('Verified download', dest.name, flush=True)


def main():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise SystemExit('Use native ARM Python on an Apple Silicon Mac: /usr/bin/python3 scripts/setup.py')
    archive = Path(tempfile.gettempdir()) / ('llama-' + TAG + '-bin-macos-arm64.tar.gz')
    download('https://github.com/ggml-org/llama.cpp/releases/download/%s/%s' % (TAG, archive.name),
             archive, ENGINE_SHA)
    target = ROOT / 'vendor'
    target.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            resolved = (target / member.name).resolve()
            if target.resolve() not in resolved.parents:
                raise RuntimeError('Unsafe archive path')
            if member.issym() and (Path(member.linkname).is_absolute() or '..' in Path(member.linkname).parts):
                raise RuntimeError('Unsafe archive symlink')
        tar.extractall(target)
    manifest = json.loads((ROOT / 'data/model_manifest.json').read_text())
    verified = {}
    for name, info in manifest.items():
        path = ROOT / 'models' / name
        url = 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/%s/%s' % (REV, name)
        download(url, path, info['sha256'])
        verified[name] = dict(info, actual_sha256=sha256(path), url=url)
    (ROOT / 'data/verified_models.json').write_text(json.dumps(verified, indent=2) + '\n')


if __name__ == '__main__':
    main()
