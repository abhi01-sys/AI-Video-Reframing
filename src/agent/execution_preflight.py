"""118.3: Offline, fail-closed execution preflight. No rendering authority."""
import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .global_consistency_validator import validate_video
from .renderer_capability_registry import RendererCapabilityRegistry
from .geometry_execution_validator import ExecutionFeasibilityValidator, GeometryPlanValidator


def preflight(report, metadata, ratio, source_path):
    checks = []
    scenes = []
    def check(name, passed, detail='', scene_id=None):
        checks.append(dict(check=name, passed=passed is True,
                           detail=detail, scene_id=scene_id))
    registry = RendererCapabilityRegistry()
    caps = registry.validator_capabilities()
    try:
        path = Path(source_path)
        available = path.is_file() and path.stat().st_size > 0
        check('source_file_available', available, str(path))
        # Existence does not prove decoding or correspondence to metadata.
        for key in ('source_video_verified', 'renderer_verified',
                    'output_writer_verified', 'audio_pipeline_verified'):
            check(key, caps.get(key) is True, 'Runtime verification pending')
        audit = validate_video(report, metadata, ratio)
        check('global_consistency', audit['global_consistency_verified'])
        check('complete_video_plan', audit['video_planning_gate_passed'])
        index = {s['scene_id']: s for s in metadata['scenes']}
        for row in report['scenes']:
            sid = row['scene_id']
            item = dict(scene_id=sid, planning_stage=row['stage'],
                        reason=row.get('reason'))
            scenes.append(item)
            check('scene_planned', row['stage']=='planned', row.get('reason'), sid)
            if row['stage'] != 'planned':
                continue
            recovery = row['result']['artifacts']['recovery']
            plan, trajectory = recovery['plan'], recovery['trajectory']
            assessment = registry.assess(plan['layout'], plan['background_effect'], ratio)
            item['capability_assessment'] = assessment
            check('capabilities_verified', assessment['capabilities_verified'], assessment['reason'], sid)
            geometry = GeometryPlanValidator().validate_trajectory(trajectory, index[sid], metadata['video_info'])
            item['geometry_validation'] = geometry.to_dict()
            check('geometry_replay', geometry.status.value=='passed', scene_id=sid)
            execution = ExecutionFeasibilityValidator().validate_trajectory(trajectory, caps, plan['background_effect'])
            item['execution_validation'] = execution.to_dict()
            check('execution_feasibility', execution.status.value=='passed', scene_id=sid)
    except Exception as exc:
        check('preflight_input_or_validation_error', False, f'{type(exc).__name__}: {exc}')
    return dict(phase='118.3', checks=checks, scenes=scenes,
                total_checks=len(checks), passed_checks=sum(c['passed'] for c in checks),
                failed_checks=[c for c in checks if not c['passed']],
                preflight_passed=False, production_execution_authorized=False,
                rendering_verified=False, physical_identity_verified=False)


class TestPreflight(unittest.TestCase):
    def test_invalid_input(self):
        r = preflight({}, {}, '9:16', 'missing.mp4')
        self.assertFalse(r['preflight_passed'])
        self.assertTrue(any(c['check']=='preflight_input_or_validation_error' for c in r['failed_checks']))

    def test_file_presence_not_verification(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'fake.mp4'; p.write_bytes(b'not video')
            r = preflight({}, {}, '9:16', p)
            self.assertTrue(next(c['passed'] for c in r['checks'] if c['check']=='source_file_available'))
            self.assertFalse(next(c['passed'] for c in r['checks'] if c['check']=='source_video_verified'))

    def test_missing_file(self):
        with TemporaryDirectory() as d:
            r = preflight({}, {}, '9:16', Path(d)/'missing.mp4')
            self.assertFalse(r['checks'][0]['passed'])

    def test_no_authority(self):
        r = preflight({'production_execution_authorized':True}, {}, '9:16', 'missing.mp4')
        self.assertIs(r['production_execution_authorized'], False)
        self.assertIs(r['rendering_verified'], False)
        json.dumps(r, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', default='output/intent_reuse_result.json')
    p.add_argument('--metadata', default='output/semantic_metadata/unified_scene_metadata.json')
    p.add_argument('--source', default='input/test2.mp4')
    p.add_argument('--ratio', default='9:16', choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--output', default='output/execution_preflight_result.json')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        unittest.main(argv=['preflight'], verbosity=2); return
    try:
        report = json.loads(Path(args.report).read_text(encoding='utf-8'))
        metadata = json.loads(Path(args.metadata).read_text(encoding='utf-8'))
        result = preflight(report, metadata, args.ratio, args.source)
    except Exception as exc:
        result = dict(phase='118.3', preflight_passed=False, production_execution_authorized=False, rendering_verified=False, error=f'{type(exc).__name__}: {exc}')
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print({k:v for k,v in result.items() if k not in ('checks','scenes','failed_checks')})
    print('Failed checks:', [(c['check'], c['scene_id']) for c in result.get('failed_checks',[])])
    print('Report:', out)

if __name__ == '__main__':
    main()
