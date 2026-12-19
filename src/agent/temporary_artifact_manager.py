"""Phase 118.5.3: isolated, attempt-scoped temporary artifacts."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path


class CleanupError(RuntimeError):
    """Workspace cleanup failed; do not automatically retry."""


class TemporaryArtifactManager:
    def __init__(self, root=None):
        self.root = root
        self.path = None
        self._temp = None
        self.cleanup_verified = False

    def __enter__(self):
        if self._temp is not None:
            raise RuntimeError('Workspace manager is single-use')
        self._temp = tempfile.TemporaryDirectory(prefix='reframe-attempt-', dir=self.root)
        self.path = Path(self._temp.name).resolve()
        return self

    def artifact(self, name):
        # Only flat filenames; never accept arbitrary deletion targets.
        if self.path is None or self.cleanup_verified:
            raise RuntimeError('No active workspace')
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or any(c in name for c in '/\\:\x00') or Path(name).name != name):
            raise ValueError('Expected a simple artifact filename')
        candidate = self.path / name
        if candidate.is_symlink():
            raise ValueError('Symlink artifact prohibited')
        return candidate

    def __exit__(self, exc_type, exc, tb):
        try:
            self._temp.cleanup()
            if self.path.exists() or self.path.is_symlink():
                raise OSError('Workspace still exists')
            self.cleanup_verified = True
        except Exception as error:
            raise CleanupError('Attempt workspace cleanup failed') from error
        return False  # Never suppress the operation failure.


def experiments():
    records = []
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        source = root / 'source.mp4'
        final = root / 'final.mp4'
        source.write_bytes(b'original')
        final.write_bytes(b'previous output')
        paths = []
        for case in ('success', 'render_failure', 'timeout', 'next_attempt'):
            manager = TemporaryArtifactManager(root)
            caught = None
            try:
                with manager as workspace:
                    paths.append(workspace.path)
                    workspace.artifact('partial.mp4').write_bytes(b'partial')
                    if case == 'render_failure':
                        raise ValueError('injected failure')
                    if case == 'timeout':
                        raise TimeoutError('injected timeout')
            except (ValueError, TimeoutError) as error:
                caught = type(error).__name__
            expected = {'render_failure': 'ValueError', 'timeout': 'TimeoutError'}.get(case)
            records.append({'case': case, 'passed': manager.cleanup_verified and not manager.path.exists() and caught == expected, 'cleanup_verified': manager.cleanup_verified, 'exception_type': caught})
        records.append({'case': 'workspace_isolation', 'passed': len(set(paths)) == len(paths)})
        records.append({'case': 'original_files_preserved', 'passed': source.read_bytes() == b'original' and final.read_bytes() == b'previous output'})
    return {'phase': '118.5.3', 'simulated': True, 'experiments': len(records), 'passed': sum(r['passed'] for r in records), 'records': records, 'production_execution_authorized': False, 'rendering_verified': False}


class Tests(unittest.TestCase):
    def test_experiments(self):
        result = experiments()
        self.assertEqual(result['passed'], result['experiments'])

    def test_invalid_names(self):
        with TemporaryArtifactManager() as workspace:
            for name in ('../source.mp4', '/tmp/file', 'C:\\file', '..', '', 'a/b'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    workspace.artifact(name)

    def test_single_use(self):
        manager = TemporaryArtifactManager()
        with manager:
            pass
        with self.assertRaises(RuntimeError):
            with manager:
                pass

    def test_cleanup_failure(self):
        from unittest.mock import patch
        manager = TemporaryArtifactManager()
        manager.__enter__()
        try:
            with patch.object(manager._temp, 'cleanup', side_effect=PermissionError('injected')):
                with self.assertRaises(CleanupError):
                    manager.__exit__(None, None, None)
                self.assertFalse(manager.cleanup_verified)
        finally:
            manager._temp.cleanup()

    def test_exception_propagation(self):
        manager = TemporaryArtifactManager()
        with self.assertRaisesRegex(ValueError, 'original failure'):
            with manager:
                raise ValueError('original failure')
        self.assertTrue(manager.cleanup_verified)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', default='output/temporary_artifact_cleanup.json')
    args = parser.parse_args()
    if args.self_test:
        return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
    result = experiments()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print({k: v for k, v in result.items() if k != 'records'})
    return 0 if result['passed'] == result['experiments'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
