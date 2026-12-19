"""118.5.5: deterministic fault injection across diagnostic recovery boundaries."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from . import execution_failure_recovery as recovery
from . import controlled_execution as controller
from . import runtime_capability_verifier as verifier
from .temporary_artifact_manager import TemporaryArtifactManager, CleanupError


def benchmark():
    records = []
    with tempfile.TemporaryDirectory() as root:
        source = Path(root) / 'source.mp4'
        final = Path(root) / 'existing.mp4'
        source.write_bytes(b'original source'); final.write_bytes(b'previous output')
        report = {'scenes': [{'scene_id': 2, 'stage': 'planned', 'result': {'artifacts': {'recovery': {'plan': {'layout': 'fit_with_blur', 'background_effect': 'blur', 'aspect_ratio': '9:16'}}}}}]}
        for case, expected, attempts, delays in [
            ('timeout_recovery', 'diagnostic_completed', 2, [1]),
            ('timeout_exhaustion', 'failed', 3, [1, 2]),
            ('invalid_input', 'failed', 1, []),
            ('unknown_error', 'failed', 1, []),
            ('blocked_preflight', 'blocked', 1, []),
            ('cleanup_failure', 'cleanup_unverified', 1, []),
            ('full_mode', 'blocked', 1, []),
            ('success', 'diagnostic_completed', 1, [])]:
            waits, paths, media_paths = [], [], []
            sid = None if case == 'full_mode' else 2
            checks = [dict(check=n, scene_id=s, passed=True) for n,s in [('source_file_available',None),('global_consistency',None),('scene_planned',2),('geometry_replay',2)]]
            if case == 'blocked_preflight': checks[-1]['passed'] = False
            evidence = dict(capability_probe_passed=True, verified_configurations=[dict(scene_id=2,ratio='9:16')], production_execution_authorized=False, rendering_verified=False, source_identity_verified=False)
            def writer(*args):
                p = args[-1]; media_paths.append(p.parent); p.write_bytes(b'partial media')
                if case == 'timeout_exhaustion' or (case == 'timeout_recovery' and len(media_paths)==1):
                    raise subprocess.TimeoutExpired('injected', 1)
                if case == 'invalid_input': raise ValueError('injected')
                if case == 'unknown_error': raise RuntimeError('injected')
                return {}  # successful probe is mocked separately below
            def probe(*args, **kwargs):
                if case in ('success','cleanup_failure') or (case=='timeout_recovery' and media_paths): return evidence
                return verifier.verify(*args, **kwargs)
            def operation(w):
                paths.append(w.path); w.artifact('partial.mp4').write_bytes(b'partial')
                return controller.execute(source, report, {}, scene_id=sid, propagate_timeout=True)
            original_exit = TemporaryArtifactManager.__exit__
            def exit_workspace(self, *args):
                result = original_exit(self, *args)
                if case == 'cleanup_failure':
                    self.cleanup_verified = False
                    raise CleanupError('injected after physical cleanup')
                return result
            start = time.perf_counter()
            with patch.object(controller,'preflight',return_value={'checks':checks}) as pre, patch.object(controller,'verify',side_effect=probe) as pr, patch.object(verifier,'write_scene',side_effect=writer), patch.object(TemporaryArtifactManager,'__exit__',exit_workspace):
                r = recovery.recover(operation,scene_id=sid,sleep=waits.append)
            audit=r['retry_audit']
            expected_probes=0 if case in ('blocked_preflight','full_mode') else attempts
            tests=dict(stage=r['stage']==expected, attempts=audit['attempts']==attempts, delays=waits==delays, fresh_preflight=pre.call_count==attempts, probe_calls=pr.call_count==expected_probes, isolated=len(set(paths))==len(paths)==attempts, artifacts_removed=all(not p.exists() for p in paths+media_paths), originals_preserved=source.read_bytes()==b'original source' and final.read_bytes()==b'previous output', cleanup_flag=r['cleanup_verified'] is (case!='cleanup_failure'), diagnostic_flag=r['diagnostic_execution_passed'] is (expected=='diagnostic_completed'), safety=all(r[k] is False for k in ('production_execution_authorized','rendering_verified','source_identity_verified')))
            records.append(dict(case=case,passed=all(tests.values()),checks=tests,stage=r['stage'],attempts=audit['attempts'],retries=audit['retries'],simulated_waits=waits,preflight_calls=pre.call_count,probe_calls=pr.call_count,media_failure_calls=len(media_paths),processing_seconds=time.perf_counter()-start))
    return dict(phase='118.5.5',simulated=True,experiments=len(records),passed=sum(r['passed'] for r in records),checks=sum(len(r['checks']) for r in records),passed_checks=sum(sum(r['checks'].values()) for r in records),records=records,production_execution_authorized=False,rendering_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='output/fault_injection_benchmark.json'); a=p.parse_args()
    dest=Path(a.output)
    if dest.suffix.lower()!='.json': p.error('JSON output required')
    result=benchmark(); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='records'})
    if result['passed']!=result['experiments']: raise SystemExit(1)

if __name__=='__main__': main()
