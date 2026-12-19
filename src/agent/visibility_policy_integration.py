"""Regression test of the isolated policy against saved geometry and coverage."""
import argparse
import json
from pathlib import Path
from itertools import groupby
from collections import Counter
if __package__:
    from .adaptive_visibility_policy import VisibilityPolicy, maximum_visibility, evaluate_scene
else:
    from adaptive_visibility_policy import VisibilityPolicy, maximum_visibility, evaluate_scene


def analyze(data, reference):
    n = data['total_frames']
    rows = sorted(data['frame_metrics'], key=lambda r: r['frame_id'])
    if n != reference['total_frames'] or [r['frame_id'] for r in rows] != list(range(n)):
        raise ValueError('Frame sequence mismatch')
    cw, ch = data['crop_resolution']
    groups = [(sid, list(g)) for sid, g in groupby(rows, key=lambda r: r['scene_id'])]
    if len({sid for sid, _ in groups}) != len(groups):
        raise ValueError('Noncontiguous scene')
    refs = {r['threshold_pct']: r for r in reference['results']}
    results = []
    for name, threshold, partial, fallback in [('strict',100,False,False),('balanced',85,True,False),('flexible',65,True,True)]:
        policy = VisibilityPolicy(threshold/100, partial, fallback, reference['min_run_frames'])
        scenes, frames = [], []
        for sid, group in groups:
            values = [None if r['status']=='missing_geometry' else maximum_visibility(r['width'],r['height'],cw,ch) for r in group]
            decisions = evaluate_scene(values, policy)
            for r,d in zip(group,decisions):
                frames.append(dict(frame_id=r['frame_id'],scene_id=sid,**d))
            e = [d['eligible'] for d in decisions]; t = [d['retained'] for d in decisions]
            switches = lambda a: sum(x!=y for x,y in zip(a,a[1:]))
            scenes.append(dict(scene_id=sid,frames=len(group),eligible=sum(e),retained=sum(t),switches=switches(e),filtered_switches=switches(t)))
        ref = refs[threshold]
        checks = []
        for s, expected in zip(scenes,ref['scenes']):
            checks.append(all(expected[k]==v for k,v in s.items()))
        totals = {k:sum(s[k] for s in scenes) for k in ('eligible','retained','switches','filtered_switches')}
        passed = len(scenes)==len(ref['scenes']) and all(checks) and all(ref[k]==v for k,v in totals.items())
        results.append(dict(policy=name,threshold_pct=threshold,**totals,coverage_pct=100*totals['retained']/n,decision_counts=dict(Counter(d['decision'] for d in frames)),reason_counts=dict(Counter(d['reason'] for d in frames)),reference_match=passed,scenes=scenes,frame_decisions=frames))
    return dict(phase='121.3.1.3.2',total_frames=n,benchmark_passed=all(r['reference_match'] for r in results),rendering_verified=False,production_execution_authorized=False,results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',default='output/benchmarks/crop_feasibility.json'); p.add_argument('--reference',default='output/benchmarks/visibility_coverage.json'); p.add_argument('--output',default='output/benchmarks/visibility_policy_integration.json'); a=p.parse_args()
    result=analyze(json.loads(Path(a.input).read_text()),json.loads(Path(a.reference).read_text()))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(result,f,indent=2)
    for r in result['results']: print(r['policy'],r['eligible'],r['retained'],r['filtered_switches'],r['reference_match'],r['decision_counts'])
    print('benchmark_passed:',result['benchmark_passed'])
    raise SystemExit(0 if result['benchmark_passed'] else 1)
