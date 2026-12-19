"""117.4: paired live planning benchmark; no rendering or metadata mutation."""
import argparse
import json
import statistics
import unittest
from copy import deepcopy
from pathlib import Path
from .multi_scene_planner import MultiScenePlanner, METADATA
from .intent_reuse_planner import plan_video, signature
from .global_consistency_validator import validate_video

CASES = [
 ('portrait_blur','Keep the main person visible in portrait format using a blurred background','9:16',None),
 ('landscape','Keep the main person visible in landscape format','16:9',None),
 ('square','Keep the main person visible in 1:1 format using a blurred background','1:1',None),
 ('four_five','Keep the main person visible in 4:5 format using a blurred background','4:5',None),
 ('two_people','Keep both people visible in portrait format','9:16',None),
 ('absent_target','Keep the elephant visible in portrait format','9:16','no_planned'),
 ('unsupported','Keep the main person visible in portrait format and generate a new soundtrack','9:16','no_planned'),
]

def evaluate(baseline, optimized, metadata, ratio, expectation):
    bv = validate_video(baseline, metadata, ratio)
    ov = validate_video(optimized, metadata, ratio)
    checks = {}
    for name, report, val in [('baseline',baseline,bv),('optimized',optimized,ov)]:
        checks[name+'_global_consistency'] = val['global_consistency_verified']
        checks[name+'_safety'] = all(report.get(k) is False and val.get(k) is False for k in ('production_execution_authorized','rendering_verified'))
        checks[name+'_gate'] = val['video_planning_gate_passed'] == (val['global_consistency_verified'] and val['all_scenes_planned'])
        checks[name+'_no_blocked'] = report['status_counts']['blocked']==0
        if expectation == 'no_planned':
            checks[name+'_negative'] = report['status_counts']['planned']==0
    reuse = optimized['intent_reuse']
    checks['one_parse'] = reuse['parser_calls']==1 and reuse['parse_error'] is None
    checks['all_scene_requests'] = reuse['scene_parser_requests']==len(metadata['scenes'])
    checks['same_instruction'] = baseline['instruction']==optimized['instruction']
    checks['artifact_regression'] = signature(baseline)==signature(optimized)
    checks['same_counts'] = baseline['status_counts']==optimized['status_counts']
    return checks,bv,ov


def run_case(agent, metadata, case, repeat):
    name,instruction,ratio,expectation = case
    # Alternate run order to reduce systematic warm-up bias.
    if repeat % 2:
        baseline = MultiScenePlanner(agent,metadata).plan_video(instruction)
        optimized,_ = plan_video(agent,metadata,instruction,ratio)
    else:
        optimized,_ = plan_video(agent,metadata,instruction,ratio)
        baseline = MultiScenePlanner(agent,metadata).plan_video(instruction)
    checks,bv,ov = evaluate(baseline,optimized,metadata,ratio,expectation)
    b,o = baseline['processing_seconds'],optimized['processing_seconds']
    return dict(case=name,repeat=repeat,instruction=instruction,ratio=ratio,checks=checks,passed=all(checks.values()),baseline_seconds=b,optimized_seconds=o,speedup=b/o if o>0 else None,baseline_status=baseline['status_counts'],optimized_status=optimized['status_counts'],baseline_validation=bv,optimized_validation=ov,baseline=baseline,optimized=optimized)


def summarize(records):
    measured=[r for r in records if r.get('speedup') is not None]
    return dict(phase='117.4',experiments=len(records),passed_experiments=sum(r['passed'] for r in records),total_checks=sum(len(r.get('checks',{})) for r in records),passed_checks=sum(sum(r.get('checks',{}).values()) for r in records),mean_speedup=statistics.mean(r['speedup'] for r in measured) if measured else None,production_execution_authorized=False,rendering_verified=False,records=records)

class Tests(unittest.TestCase):
    def test_summary(self):
        r=summarize([dict(passed=True,checks={'a':True},speedup=2),dict(passed=False,checks={'a':False},speedup=4)])
        self.assertEqual((r['passed_experiments'],r['passed_checks'],r['mean_speedup']),(1,1,3))
    def test_empty(self):
        self.assertIsNone(summarize([])['mean_speedup'])
    def test_case_names(self):
        self.assertEqual(len({c[0] for c in CASES}),len(CASES))
    def test_replay(self):
        # A minimal abstained report exercises the actual global validator.
        intent={'original_instruction':'test','aspect_ratio':'9:16'}
        metadata={'video_info':{'total_frames':1},'scenes':[dict(scene_id=1,start_frame=0,end_frame=1)]}
        class Agent:
            def plan_scene(self,instruction,sid):
                return dict(scene_id=sid,instruction=instruction,stage='abstained',production_execution_authorized=False,rendering_verified=False,artifacts={'intent':intent,'decision':{'reason':'no target','planning_gate_passed':False}})
        b=MultiScenePlanner(Agent(),metadata).plan_video('test')
        o=deepcopy(b); o['intent_reuse']=dict(parser_calls=1,parse_error=None,scene_parser_requests=1)
        checks,_,_=evaluate(b,o,metadata,'9:16','no_planned')
        self.assertTrue(all(checks.values()),checks)
        o['production_execution_authorized']=True
        checks,_,_=evaluate(b,o,metadata,'9:16','no_planned')
        self.assertFalse(checks['optimized_safety'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--cases',nargs='+',choices=[c[0] for c in CASES],default=['portrait_blur','landscape'])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--output',type=Path,default=Path('output/multi_scene_integration_benchmark.json'))
    args=p.parse_args()
    if args.self_test:
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful())
    if args.repeats<1: p.error('--repeats must be positive')
    from .scene_pipeline import build_agent
    from .ollama_provider import OllamaProvider
    metadata=json.loads(METADATA.read_text(encoding='utf-8'))
    agent=build_agent(OllamaProvider())
    records=[]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for case in CASES:
        if case[0] not in args.cases: continue
        for repeat in range(1,args.repeats+1):
            print(f'Running {case[0]} repeat {repeat}',flush=True)
            try:
                r=run_case(agent,metadata,case,repeat)
            except Exception as exc:
                r=dict(case=case[0],repeat=repeat,passed=False,error=f'{type(exc).__name__}: {exc}',checks={'experiment_completed':False})
            records.append(r)
            args.output.write_text(json.dumps(summarize(records),indent=2,allow_nan=False),encoding='utf-8')
            print({k:r.get(k) for k in ('case','passed','speedup','baseline_status','optimized_status','error')},flush=True)
    print('Report:',args.output)

if __name__=='__main__': main()
