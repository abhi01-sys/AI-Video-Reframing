"""117.3: request-local intent reuse, sequential planning only."""
import argparse
import json
import time
import unittest
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from .multi_scene_planner import MultiScenePlanner, METADATA
from .intent_schema import UserIntent, validate_intent
from .global_consistency_validator import validate_video

class SharedIntentParser:
    def __init__(self, parser, instruction):
        self.instruction = instruction
        self.calls = self.requests = 0
        self.error = self.snapshot = None
        start = time.perf_counter()
        try:
            self.calls += 1
            intent, response = parser.parse(instruction)
            validate_intent(intent)
            if intent.original_instruction != instruction:
                raise ValueError('Instruction mismatch')
            self.snapshot = deepcopy((intent, response))
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        self.seconds = time.perf_counter() - start

    def parse(self, instruction):
        self.requests += 1
        if instruction != self.instruction:
            raise ValueError('Shared instruction mismatch')
        if self.error is not None:
            raise ValueError('Global parse failed: ' + self.error)
        return deepcopy(self.snapshot)


def plan_video(agent, metadata, instruction, ratio):
    instruction = instruction.strip()
    if not instruction:
        raise ValueError('Empty instruction')
    start = time.perf_counter()
    scoped = copy(agent)
    planner = MultiScenePlanner(scoped, metadata)
    shared = SharedIntentParser(agent.parser, instruction)
    scoped.parser = shared
    report = planner.plan_video(instruction)
    report['phase'] = '117.3'
    report['processing_seconds'] = time.perf_counter() - start
    report['intent_reuse'] = dict(parser_calls=shared.calls, scene_parser_requests=shared.requests,
        parsing_seconds=shared.seconds, parse_error=shared.error,
        shared_intent=asdict(shared.snapshot[0]) if shared.snapshot else None,
        subject_reasoning_llm_calls=sum((r.get('result') or {}).get('artifacts',{}).get('subject_selection',{}).get('llm_calls',0) for r in report['scenes']))
    validation = validate_video(report, metadata, ratio)
    return report, validation


def signature(report):
    result = []
    for r in report['scenes']:
        a = (r.get('result') or {}).get('artifacts',{})
        rec = a.get('recovery',{})
        result.append((r['scene_id'],r['start_frame'],r['end_frame'],r['stage'],r['reason'],a.get('intent'),a.get('subject_selection',{}).get('selected_objects'),rec.get('plan'),rec.get('trajectory',{}).get('frames')))
    return result

class Tests(unittest.TestCase):
    def parser(self):
        return SimpleNamespace(parse=lambda x:(UserIntent(x),None))
    def test_isolation(self):
        p=SharedIntentParser(self.parser(),'test')
        a,_=p.parse('test'); a.ambiguities.append('changed')
        self.assertEqual(p.parse('test')[0].ambiguities,[])
        self.assertEqual((p.calls,p.requests),(1,2))
    def test_mismatch(self):
        p=SharedIntentParser(self.parser(),'test')
        with self.assertRaises(ValueError): p.parse('other')
    def test_failure(self):
        def fail(x): raise RuntimeError('offline')
        p=SharedIntentParser(SimpleNamespace(parse=fail),'test')
        for _ in range(7):
            with self.assertRaises(ValueError): p.parse('test')
        self.assertEqual(p.calls,1)
    def test_new_request(self):
        p=self.parser()
        self.assertEqual(SharedIntentParser(p,'new').parse('new')[0].original_instruction,'new')
    def test_invalid(self):
        p=SharedIntentParser(SimpleNamespace(parse=lambda x:(UserIntent(x,aspect_ratio='bad'),None)),'test')
        with self.assertRaises(ValueError): p.parse('test')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--instruction'); p.add_argument('--ratio',choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--baseline',type=Path,default=Path('output/multi_scene_planning_result.json'))
    args=p.parse_args()
    if args.self_test:
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful())
    if not args.instruction or not args.ratio: p.error('--instruction and --ratio required')
    from .scene_pipeline import build_agent
    from .ollama_provider import OllamaProvider
    metadata=json.loads(METADATA.read_text(encoding='utf-8'))
    report, validation=plan_video(build_agent(OllamaProvider()),metadata,args.instruction,args.ratio)
    if args.baseline.exists():
        baseline=json.loads(args.baseline.read_text(encoding='utf-8'))
        same=baseline['instruction']==report['instruction']
        elapsed=report['processing_seconds']
        report['baseline_comparison']=dict(same_instruction=same, exact_planning_artifacts_match=same and signature(baseline)==signature(report),baseline_seconds=baseline['processing_seconds'],speedup=baseline['processing_seconds']/elapsed if same and elapsed>0 else None)
    for name,data in [('intent_reuse_result.json',report),('intent_reuse_validation.json',validation)]:
        path=Path('output')/name; path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print('Status:',report['status_counts'])
    print('Intent reuse:',report['intent_reuse'])
    print('Total seconds:',report['processing_seconds'])
    print('Baseline:',report.get('baseline_comparison'))
    print('Global validation:',validation['passed_checks'],'/',validation['total_checks'])
    print('Video planning gate:',validation['video_planning_gate_passed'])

if __name__=='__main__': main()
