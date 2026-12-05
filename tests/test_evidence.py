"""Protect cross-platform provenance, recomputation and dependency installation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evidence import load, audit_run_data, stage_directory, amdahl
from stepwise import dataset_digest
spec = importlib.util.spec_from_file_location('dependency_setup', ROOT / 'scripts/setup.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class EvidenceTest(unittest.TestCase):
    def test_saved_summary_cannot_disagree_with_raw_requests(self):
        directory = ROOT / 'experiments/runs/m1-20261204-124235'
        run = load(directory / 'run.json')
        run['experiments'][0]['stages'][0]['workloads']['long_unique']['output_tps'] *= 2
        with self.assertRaisesRegex(ValueError, 'Saved metric differs'):
            audit_run_data(directory, run, ROOT)

    def test_changed_dataset_hash_is_rejected(self):
        directory = ROOT / 'experiments/runs/win-20261204-164216'
        run = load(directory / 'run.json')
        run['protocol']['workloads_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Dataset differs'):
            audit_run_data(directory, run, ROOT)

    def test_windows_paths_resolve_locally_and_cannot_escape(self):
        path = stage_directory(ROOT, {'directory': r'experiments\runs\example\02_batching'})
        self.assertEqual(path, ROOT / 'experiments/runs/example/02_batching')
        for value in [r'..\outside', r'C:\outside']:
            with self.assertRaises(ValueError):
                stage_directory(ROOT, {'directory': value})

    def test_dataset_hash_ignores_checkout_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'lf', Path(directory) / 'crlf'
            a.write_bytes(b'{\n"seed":42\n}\n')
            b.write_bytes(a.read_bytes().replace(b'\n', b'\r\n'))
            self.assertEqual(dataset_digest(a), dataset_digest(b))

    def test_amdahl_is_partial_phase_acceleration(self):
        self.assertEqual(amdahl(2, 4, 1), 1)
        self.assertEqual(amdahl(2, 4, 2), 1.5)
        with self.assertRaises(ValueError):
            amdahl(2, 4, 0)


class SetupTest(unittest.TestCase):
    def test_platform_selects_the_pinned_native_runtime(self):
        self.assertEqual(setup.runtime_asset('Windows', 'AMD64')['sha256'],
                         'a4be553a2ab31998e68f79f6b8421b17d8823ffbea785beeef45ab73b868dc7e')
        self.assertEqual(setup.runtime_asset('Darwin', 'arm64')['directory'], 'llama-b12893')
        with self.assertRaises(ValueError):
            setup.runtime_asset('Windows', 'ARM64')

    def test_windows_zip_installs_server_and_adjacent_dlls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'runtime.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('release/llama-server.exe', b'fixture')
                z.writestr('release/ggml-vulkan.dll', b'library')
            asset = {'name': 'runtime.zip', 'directory': 'llama-b12893-win-vulkan'}
            with patch.object(setup, 'ROOT', root):
                setup.install_runtime(archive, asset)
            self.assertEqual((root / 'vendor' / asset['directory'] / 'ggml-vulkan.dll').read_bytes(), b'library')

    def test_runtime_zip_rejects_parent_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'runtime.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('../outside', b'bad')
            with patch.object(setup, 'ROOT', root), self.assertRaises(ValueError):
                setup.install_runtime(archive, {'name': 'runtime.zip', 'directory': 'runtime'})


if __name__ == '__main__':
    unittest.main()
