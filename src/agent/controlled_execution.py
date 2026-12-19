"""118.4.6: scoped diagnostic controller; full production remains disabled."""
import argparse
import subprocess
import json
from pathlib import Path
from time import perf_counter
import unittest
from unittest.mock import patch
from .execution_preflight import preflight
from .runtime_capability_verifier import verify


def execute(source, report, metadata, ratio='9:16', scene_id=None, *, propagate_timeout=False):
    start = perf_counter()
    result = dict(phase='118.4.6', mode='full' if scene_id is None else 'diagnostic',
                  scene_id=scene_id, stage='initialized', history=['initialized'],
                  diagnostic_execution_passed=False, production_execution_authorized=False,
                  rendering_verified=False, source_identity_verified=False)
    def stage(name):
        result['stage'] = name
        result['history'].append(name)
    try:
        audit = preflight(report, metadata, ratio, source)
        result['preflight'] = audit
        stage('preflight_reviewed')
        if scene_id is None:
            stage('blocked')
            result['reason'] = 'Full production execution disabled; complete plan and production gates required'
        else:
            checks = audit['checks']
            def passed(name, sid=None):
                rows = [c for c in checks if c['check']==name and c['scene_id']==sid]
                return len(rows)==1 and rows[0]['passed'] is True
            required = [('source_file_available',None), ('global_consistency',None),
                        ('scene_planned',scene_id), ('geometry_replay',scene_id)]
            if not all(passed(n,s) for n,s in required) or any(c['check']=='preflight_input_or_validation_error' for c in checks):
                stage('blocked')
                result['reason'] = 'Scoped diagnostic preflight failed'
            else:
                stage('diagnostic_running')
                evidence = verify(source, report, metadata, scene_id, propagate_timeout=True) if propagate_timeout is True else verify(source, report, metadata, scene_id)
                result['runtime_evidence'] = evidence
                configs = evidence.get('verified_configurations',[])
                if (evidence.get('capability_probe_passed') is True and len(configs)==1
                    and configs[0]['scene_id']==scene_id and configs[0]['ratio']==ratio
                    and all(evidence.get(k) is False for k in ('production_execution_authorized','rendering_verified','source_identity_verified'))):
                    result['diagnostic_execution_passed'] = True
                    stage('diagnostic_completed')
                else:
                    stage('failed')
                    result['reason'] = 'Fresh runtime verification failed'
    except Exception as exc:
        if propagate_timeout is True and isinstance(exc, subprocess.TimeoutExpired):
            raise
        stage('failed')
        result['reason'] = f'{type(exc).__name__}: {exc}'
    result['processing_seconds'] = perf_counter()-start
    return result


class Tests(unittest.TestCase):
    def test_full_never_executes(self):
        with patch(__name__+'.preflight',return_value={}), patch(__name__+'.verify') as probe:
            self.assertEqual(execute('x',{}, {})['stage'],'blocked')
            probe.assert_not_called()
    def test_missing_checks(self):
        with patch(__name__+'.preflight',return_value={'checks':[]}), patch(__name__+'.verify') as probe:
            self.assertEqual(execute('x',{}, {},scene_id=2)['stage'],'blocked')
            probe.assert_not_called()
    def test_diagnostic(self):
        checks=[dict(check=n,scene_id=s,passed=True) for n,s in [('source_file_available',None),('global_consistency',None),('scene_planned',2),('geometry_replay',2)]]
        evidence=dict(capability_probe_passed=True,verified_configurations=[dict(scene_id=2,ratio='9:16')],production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
        with patch(__name__+'.preflight',return_value={'checks':checks}), patch(__name__+'.verify',return_value=evidence):
            r=execute('x',{}, {},scene_id=2)
            self.assertTrue(r['diagnostic_execution_passed'])
            self.assertFalse(r['production_execution_authorized'])
            evidence['capability_probe_passed']=False
            self.assertEqual(execute('x',{}, {},scene_id=2)['stage'],'failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='input/test2.mp4')
    p.add_argument('--report',default='output/intent_reuse_result.json')
    p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json')
    p.add_argument('--ratio',default='9:16',choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--scene',type=int)
    p.add_argument('--output',default='output/controlled_execution_result.json')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        unittest.main(argv=['controller'],verbosity=2); return
    dest=Path(a.output)
    if dest.suffix.lower()!='.json' or dest.resolve() in {Path(x).resolve() for x in (a.source,a.report,a.metadata)}:
        raise ValueError('Separate JSON output required')
    r=execute(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),json.loads(Path(a.metadata).read_text(encoding='utf-8')),a.ratio,a.scene)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in r.items() if k not in ('preflight','runtime_evidence')})
    if not r['diagnostic_execution_passed']: raise SystemExit(1)

if __name__=='__main__': main()
