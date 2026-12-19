"""118.5.4: diagnostic recovery, never production authorization."""
import argparse
import json
import subprocess
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from .bounded_retry import execute as retry, RetryPolicy
from .temporary_artifact_manager import TemporaryArtifactManager
from .runtime_error_classifier import classify_report
from .controlled_execution import execute as controlled


def recover(operation, *, scene_id, policy=RetryPolicy(), sleep=time.sleep):
    """Operation receives a workspace; must be diagnostic-only and replay-safe."""
    workspaces = []
    def attempt():
        manager = TemporaryArtifactManager()
        row = {'attempt': len(workspaces)+1, 'cleanup_verified': False}
        workspaces.append(row)
        try:
            with manager as workspace:
                return operation(workspace)
        finally:
            row['cleanup_verified'] = manager.cleanup_verified
    value, audit = retry(attempt, replay_safe=scene_id is not None,
                         policy=policy, sleep=sleep, operation_name='diagnostic')
    clean = bool(workspaces) and all(r['cleanup_verified'] for r in workspaces)
    decision = classify_report(value) if audit['status']=='returned' else None
    passed = (clean and decision is not None and decision.code=='NO_FAILURE'
              and scene_id is not None and value.get('scene_id')==scene_id)
    status = ('diagnostic_completed' if passed else 'cleanup_unverified' if not clean
              else 'blocked' if decision and decision.code=='EXECUTION_BLOCKED' else 'failed')
    return dict(phase='118.5.4', stage=status, scene_id=scene_id,
                diagnostic_execution_passed=passed, cleanup_verified=clean,
                workspaces=workspaces, retry_audit=audit,
                classification=asdict(decision) if decision else None,
                execution_report=value, production_execution_authorized=False,
                rendering_verified=False, source_identity_verified=False)


def run(source, report, metadata, scene_id, ratio='9:16'):
    # Existing probe owns its inner media temporary directory. Outer workspace
    # records attempt lifecycle; no permanent media is published.
    return recover(lambda workspace: controlled(source, report, metadata, ratio,
                   scene_id, propagate_timeout=True), scene_id=scene_id)


class Tests(unittest.TestCase):
    def test_recovery(self):
        paths=[]; waits=[]
        def op(w):
            paths.append(w.path); w.artifact('partial.mp4').write_bytes(b'x')
            if len(paths)==1: raise subprocess.TimeoutExpired('synthetic',1)
            return dict(phase='118.4.6',stage='diagnostic_completed',scene_id=2,
                        diagnostic_execution_passed=True,production_execution_authorized=False,
                        rendering_verified=False,source_identity_verified=False)
        r=recover(op,scene_id=2,sleep=waits.append)
        self.assertTrue(r['diagnostic_execution_passed']); self.assertEqual(waits,[1])
        self.assertEqual(len(set(paths)),2); self.assertTrue(all(not p.exists() for p in paths))
    def test_blocked(self):
        r=recover(lambda w: dict(phase='118.4.6',stage='blocked'),scene_id=1)
        self.assertEqual(r['stage'],'blocked'); self.assertEqual(r['retry_audit']['attempts'],1)
    def test_flattened(self):
        r=recover(lambda w: dict(phase='118.4.6',stage='failed',reason='TimeoutExpired'),scene_id=2)
        self.assertEqual(r['retry_audit']['retries'],0); self.assertFalse(r['diagnostic_execution_passed'])
    def test_exhausted(self):
        def op(w): raise subprocess.TimeoutExpired('synthetic',1)
        r=recover(op,scene_id=2,sleep=lambda _:None)
        self.assertEqual(r['retry_audit']['status'],'exhausted'); self.assertTrue(r['cleanup_verified'])
    def test_full(self):
        def op(w): raise subprocess.TimeoutExpired('synthetic',1)
        self.assertEqual(recover(op,scene_id=None)['retry_audit']['retries'],0)
    def test_cleanup_failure(self):
        from unittest.mock import patch
        from .temporary_artifact_manager import CleanupError
        with patch.object(TemporaryArtifactManager,'__exit__',side_effect=CleanupError('injected')):
            r=recover(lambda w: None,scene_id=2)
        self.assertEqual(r['stage'],'cleanup_unverified'); self.assertEqual(r['retry_audit']['retries'],0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--scene',type=int)
    p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--report',default='output/intent_reuse_result.json')
    p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json')
    p.add_argument('--ratio',default='9:16',choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--output',default='output/execution_failure_recovery.json'); a=p.parse_args()
    if a.self_test: unittest.main(argv=['recovery'],verbosity=2); return
    dest=Path(a.output)
    if dest.suffix.lower()!='.json' or dest.resolve() in {Path(x).resolve() for x in (a.source,a.report,a.metadata)}: p.error('Separate JSON output required')
    r=run(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),json.loads(Path(a.metadata).read_text(encoding='utf-8')),a.scene,a.ratio)
    dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in r.items() if k not in ('execution_report','retry_audit')})
    if not r['diagnostic_execution_passed']: raise SystemExit(1)

if __name__=='__main__': main()
