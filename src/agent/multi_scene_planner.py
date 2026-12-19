"""Chapter 117.1: sequential, planning-only video orchestration."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import unittest

METADATA = Path('output/semantic_metadata/unified_scene_metadata.json')


class MultiScenePlanner:
    def __init__(self, agent, metadata):
        self.agent = agent
        total = metadata['video_info']['total_frames']
        if type(total) is not int or total <= 0:
            raise ValueError('Invalid total frame count')
        self.scenes = []
        ids = set()
        for scene in metadata['scenes']:
            sid, start, end = (scene[k] for k in ('scene_id', 'start_frame', 'end_frame'))
            if any(type(v) is not int for v in (sid, start, end)) or sid <= 0 or sid in ids or not 0 <= start < end <= total:
                raise ValueError('Invalid scene interval or duplicate ID')
            ids.add(sid)
            self.scenes.append(dict(scene_id=sid, start_frame=start, end_frame=end))
        self.scenes.sort(key=lambda s: s['start_frame'])
        cursor = 0
        for scene in self.scenes:
            if scene['start_frame'] != cursor:
                raise ValueError('Scene timeline contains a gap or overlap')
            cursor = scene['end_frame']
        if cursor != total:
            raise ValueError('Scene timeline does not cover the video')
        self.total_frames = total

    def plan_video(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('Instruction must be nonempty')
        started = time.perf_counter()
        records = []
        for scene in self.scenes:
            sid = scene['scene_id']
            tick = time.perf_counter()
            result = None
            try:
                candidate = self.agent.plan_scene(instruction, sid)
                if (type(candidate['scene_id']) is not int or candidate['scene_id'] != sid or
                    candidate['instruction'] != instruction or
                    candidate['production_execution_authorized'] is not False or
                    candidate['rendering_verified'] is not False):
                    raise ValueError('Scene identity or safety contract failed')
                stage = candidate['stage']
                decision = candidate['artifacts']['decision']
                if stage not in ('planned', 'abstained', 'blocked') or decision['planning_gate_passed'] is not (stage == 'planned'):
                    raise ValueError('Invalid terminal state or planning gate')
                # Reject non-serializable results before adding them to the report.
                json.dumps(candidate, allow_nan=False)
                result = candidate
                reason = decision['reason']
            except Exception as exc:
                stage = 'blocked'
                reason = f'{type(exc).__name__}: {exc}'
            records.append(dict(**scene, stage=stage, reason=reason,
                                elapsed_seconds=time.perf_counter()-tick, result=result))
        counts = Counter(r['stage'] for r in records)
        planned_frames = sum(r['end_frame']-r['start_frame'] for r in records if r['stage']=='planned')
        return dict(schema_version='1.0', phase='117.1', instruction=instruction,
                    total_scenes=len(records), total_frames=self.total_frames,
                    status_counts={k: counts[k] for k in ('planned','abstained','blocked')},
                    planned_frames=planned_frames,
                    planned_frame_percent=100*planned_frames/self.total_frames,
                    all_scene_gates_passed=counts['planned']==len(records),
                    global_consistency_verified=False, video_planning_gate_passed=False,
                    production_execution_authorized=False, rendering_verified=False,
                    processing_seconds=time.perf_counter()-started, scenes=records)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {'video_info': {'total_frames': 6}, 'scenes': [
            {'scene_id': 2, 'start_frame': 3, 'end_frame': 6},
            {'scene_id': 1, 'start_frame': 0, 'end_frame': 3}]}

    def run_fixture(self, outcomes):
        class Agent:
            def plan_scene(self, instruction, sid):
                stage = outcomes[sid-1]
                if stage == 'exception':
                    raise RuntimeError('fixture failure')
                return dict(scene_id=sid, instruction=instruction, stage=stage,
                            artifacts={'decision': {'reason': stage, 'planning_gate_passed': stage=='planned'}},
                            production_execution_authorized=stage=='unsafe', rendering_verified=False)
        return MultiScenePlanner(Agent(), self.metadata).plan_video('test')

    def test_order(self):
        self.assertEqual([r['scene_id'] for r in self.run_fixture(['planned','planned'])['scenes']], [1,2])

    def test_all_planned(self):
        r = self.run_fixture(['planned','planned'])
        self.assertTrue(r['all_scene_gates_passed'])
        self.assertFalse(r['video_planning_gate_passed'])
        self.assertEqual(r['planned_frames'],6)

    def test_abstention(self):
        self.assertEqual(self.run_fixture(['abstained','planned'])['planned_frame_percent'],50)

    def test_exception_isolation(self):
        self.assertEqual(self.run_fixture(['exception','planned'])['status_counts'], {'planned':1,'abstained':0,'blocked':1})

    def test_unsafe(self):
        self.assertIsNone(self.run_fixture(['unsafe','planned'])['scenes'][0]['result'])

    def test_gap(self):
        self.metadata['scenes'][0]['start_frame']=4
        with self.assertRaises(ValueError): MultiScenePlanner(None,self.metadata)

    def test_overlap(self):
        self.metadata['scenes'][0]['start_frame']=2
        with self.assertRaises(ValueError): MultiScenePlanner(None,self.metadata)

    def test_duplicate(self):
        self.metadata['scenes'][0]['scene_id']=1
        with self.assertRaises(ValueError): MultiScenePlanner(None,self.metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruction')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('output/multi_scene_planning_result.json'))
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(PlannerTests)
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    if not args.instruction or not args.instruction.strip():
        parser.error('--instruction is required')
    from .scene_pipeline import build_agent
    from .ollama_provider import OllamaProvider
    metadata = json.loads(METADATA.read_text(encoding='utf-8'))
    report = MultiScenePlanner(build_agent(OllamaProvider()), metadata).plan_video(args.instruction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    for r in report['scenes']:
        print(f"Scene {r['scene_id']}: {r['stage']} | {r['reason']}")
    print('Status counts:', report['status_counts'])
    print('Planned frame percent:', report['planned_frame_percent'])
    print('Production execution authorized:', report['production_execution_authorized'])
    print('Report:', args.output)


if __name__ == '__main__':
    main()
