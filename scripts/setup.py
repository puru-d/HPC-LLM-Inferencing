#!/usr/bin/env python3
"""Download SHA-256-pinned llama.cpp and Qwen dependencies for Mac or Windows Intel."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TAG = 'b12893'
REV = '91cad51170dc346986eccefdc2dd33a9da36ead9'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def runtime_asset(system=None, machine=None):
    system, machine = system or platform.system(), (machine or platform.machine()).lower()
    if system == 'Darwin' and machine == 'arm64':
        name, directory = 'llama-b12893-bin-macos-arm64.tar.gz', 'llama-b12893'
    elif system == 'Windows' and machine in ['amd64', 'x86_64']:
        name, directory = 'llama-b12893-bin-win-vulkan-x64.zip', 'llama-b12893-win-vulkan'
    else:
        raise ValueError('Supported targets: native Apple Silicon macOS or Windows x64 with Intel Vulkan graphics.')
    release = json.loads((ROOT / 'data/engine_release.json').read_text())
    if release['tag_name'] != TAG:
        raise ValueError('Release metadata differs from the pinned engine')
    asset = next(a for a in release['assets'] if a['name'] == name)
    digest = asset['digest'].split(':', 1)[1]
    return {'name': name, 'directory': directory, 'sha256': digest,
            'url': asset['browser_download_url']}


def download(url, dest, expected):
    if dest.exists() and sha256(dest) == expected:
        print('Verified existing', dest.name, flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['curl', '-L', '--fail', '--retry', '3', '--continue-at', '-',
                    '--output', str(dest), url], check=True)
    if sha256(dest) != expected:
        raise RuntimeError('SHA256 mismatch: ' + str(dest))
    print('Verified download', dest.name, flush=True)


def install_runtime(archive, asset):
    target = ROOT / 'vendor'
    target.mkdir(exist_ok=True)
    if asset['name'].endswith('.zip'):
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch)
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    resolved = (base / member.filename.replace('\\', '/')).resolve()
                    if base.resolve() not in resolved.parents or stat.S_ISLNK(member.external_attr >> 16):
                        raise ValueError('Unsafe runtime archive entry')
                bundle.extractall(base)
            servers = list(base.rglob('llama-server.exe'))
            if len(servers) != 1:
                raise ValueError('Expected one llama-server.exe in the pinned runtime')
            shutil.copytree(servers[0].parent, target / asset['directory'], dirs_exist_ok=True)
    else:
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                resolved = (target / member.name).resolve()
                if target.resolve() not in resolved.parents:
                    raise ValueError('Unsafe runtime archive entry')
                if member.issym() and (Path(member.linkname).is_absolute() or '..' in Path(member.linkname).parts):
                    raise ValueError('Unsafe runtime archive symlink')
            bundle.extractall(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='Show pinned runtime; do not download or install')
    args = parser.parse_args()
    try:
        asset = runtime_asset()
    except ValueError as error:
        parser.error(str(error))
    if args.plan:
        print(json.dumps(asset, indent=2))
        return
    archive = Path(tempfile.gettempdir()) / asset['name']
    download(asset['url'], archive, asset['sha256'])
    install_runtime(archive, asset)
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
