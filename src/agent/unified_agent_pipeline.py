"""119.1: fresh planning or explicit replay, followed by scoped diagnostic execution."""
import argparse
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from .global_consistency_validator import validate_video
from .execution_failure_recovery import run
from .source_video_verifier import fingerprint

METADATA = Path('output/semantic_metadata/unified_scene_metadata.json')
SAFETY = ('production_execution_authorized', 'rendering_verified', 'source_identity_verified')


def fresh_plan(metadata, instruction, ratio):
    from .scene_pipeline import build_agent
    from .ollama_provider import OllamaProvider
    from .intent_reuse_planner import plan_video
    report, _ = plan_video(build_agent(OllamaProvider()), metadata, instruction, ratio)
    return report


def pipeline(source, metadata, instruction, ratio, scene_id, *, saved_plan=None):
    start = time.perf_counter()
    result = dict(phase='119.1', stage='initialized', history=['initialized'],
                  mode='replay' if saved_plan is not None else 'fresh',
                  instruction=instruction, aspect_ratio=ratio, scene_id=scene_id,
                  diagnostic_execution_passed=False, **dict.fromkeys(SAFETY, False))
    def stage(name):
        result['stage'] = name
        result['history'].append(name)
    try:
        source = Path(source)
        if not instruction.strip() or ratio not in ('9:16','16:9','1:1','4:5'):
            raise ValueError('Invalid instruction or ratio')
        if type(scene_id) is not int or scene_id not in [s['scene_id'] for s in metadata['scenes']]:
            raise ValueError('Select an existing diagnostic scene')
        before = fingerprint(source)
        result['source_sha256'] = before
        t = time.perf_counter()
        report = saved_plan if saved_plan is not None else fresh_plan(metadata, instruction, ratio)
        result['planning_or_load_seconds'] = time.perf_counter()-t
        result['planning_report'] = report
        stage('planned')
        if report.get('instruction') != instruction:
            raise ValueError('Planning instruction mismatch')
        validation = validate_video(report, metadata, ratio)
        result['global_validation'] = validation
        if validation.get('global_consistency_verified') is not True:
            stage('blocked')
            result['reason'] = 'Global planning consistency failed'
        else:
            stage('planning_validated')
            t = time.perf_counter()
            execution = run(source, report, metadata, scene_id, ratio)
            result['execution_seconds'] = time.perf_counter()-t
            result['execution'] = execution
            stage('execution_reviewed')
            if any(execution.get(k) is not False for k in SAFETY):
                raise ValueError('Unexpected execution safety flags')
            if execution.get('scene_id') != scene_id:
                raise ValueError('Execution scene mismatch')
            if execution.get('stage') == 'diagnostic_completed' and execution.get('diagnostic_execution_passed') is True and execution.get('cleanup_verified') is True:
                stage('diagnostic_completed')
                result['diagnostic_execution_passed'] = True
            else:
                stage('blocked' if execution.get('stage') == 'blocked' else 'failed')
                result['reason'] = execution.get('stage')
        result['source_preserved'] = fingerprint(source) == before
        if not result['source_preserved']:
            raise ValueError('Source content changed')
    except Exception as exc:
        stage('failed')
        result['diagnostic_execution_passed'] = False
        result['reason'] = f'{type(exc).__name__}: {exc}'
    result['processing_seconds'] = time.perf_counter()-start
    return result


class Tests(unittest.TestCase):
    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'source'; source.write_bytes(b'test')
            metadata = {'scenes':[{'scene_id':2}]}
            report = {'instruction':'test'}
            good = dict(stage='diagnostic_completed', scene_id=2, diagnostic_execution_passed=True, cleanup_verified=True, **dict.fromkeys(SAFETY,False))
            with patch(__name__+'.validate_video', return_value={'global_consistency_verified':True}) as validate, patch(__name__+'.run',return_value=good) as execute, patch(__name__+'.fresh_plan',return_value=report) as plan:
                for replay in (None,report):
                    with self.subTest(replay=replay is not None):
                        self.assertTrue(pipeline(source,metadata,'test','9:16',2,saved_plan=replay)['diagnostic_execution_passed'])
                self.assertEqual(plan.call_count,1)
                execute.reset_mock()
                self.assertEqual(pipeline(source,metadata,'wrong','9:16',2,saved_plan=report)['stage'],'failed')
                execute.assert_not_called()
                validate.return_value={'global_consistency_verified':False}
                self.assertEqual(pipeline(source,metadata,'test','9:16',2,saved_plan=report)['stage'],'blocked')
                execute.assert_not_called()
                validate.return_value={'global_consistency_verified':True}
                execute.return_value=dict(good,production_execution_authorized=True)
                self.assertFalse(pipeline(source,metadata,'test','9:16',2,saved_plan=report)['diagnostic_execution_passed'])
                execute.return_value=dict(good,stage='blocked',diagnostic_execution_passed=False)
                self.assertEqual(pipeline(source,metadata,'test','9:16',2,saved_plan=report)['stage'],'blocked')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--source',type=Path,default=Path('input/test2.mp4'))
    p.add_argument('--instruction'); p.add_argument('--ratio',default='9:16',choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--scene',type=int); p.add_argument('--saved-plan',type=Path)
    p.add_argument('--output',type=Path,default=Path('output/unified_agent_pipeline.json'))
    a=p.parse_args()
    if a.self_test:
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful())
    if not a.instruction or a.scene is None: p.error('--instruction and --scene required')
    inputs=[a.source,METADATA]+([a.saved_plan] if a.saved_plan else [])
    if a.output.suffix.lower()!='.json' or a.output.resolve() in {x.resolve() for x in inputs}: p.error('Separate JSON output required')
    metadata=json.loads(METADATA.read_text(encoding='utf-8'))
    saved=json.loads(a.saved_plan.read_text(encoding='utf-8')) if a.saved_plan else None
    result=pipeline(a.source,metadata,a.instruction,a.ratio,a.scene,saved_plan=saved)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=a.output.parent,delete=False) as f:
            tmp=Path(f.name); json.dump(result,f,indent=2,allow_nan=False)
        os.replace(tmp,a.output)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    print({k:result[k] for k in ('phase','mode','stage','diagnostic_execution_passed','processing_seconds',*SAFETY)})
    raise SystemExit(not result['diagnostic_execution_passed'])

if __name__=='__main__': main()
