"""Independent diagnostic; does not authorize rendering or change planner."""
import argparse, json, math, statistics
from pathlib import Path

def viewport(b, W, H, w, h):
    x1,y1,x2,y2=b
    if not (0<=x1<x2<=W and 0<=y1<y2<=H and 0<w<=W and 0<h<=H):
        raise ValueError('Invalid geometry')
    x=max(0,min(W-w,round((x1+x2-w)/2)))
    y=max(0,min(H-h,round((y1+y2-h)/2)))
    c=[x,y,x+w,y+h]
    v=max(0,min(x2,c[2])-max(x1,x))*max(0,min(y2,c[3])-max(y1,y))/((x2-x1)*(y2-y1))
    return c,v

def analyze(g, plan, policy):
    W,H=g.frame_width,g.frame_height
    k=min(W//9,H//16); w,h=9*k,16*k
    boxes={}
    for s in plan['scenes']:
        sid=s['scene_id']; ids=s['result']['artifacts']['subject_selection']['selected_objects']
        if len(ids)!=1: raise ValueError('Expected one subject')
        track=g.extract_track_geometry(sid,ids[0])['frames']
        for f in range(s['start_frame'],s['end_frame']):
            if f in boxes: raise ValueError('Duplicate frame')
            boxes[f]=(sid,track.get(f))
    results=[]
    for p in policy['results']:
        rows=[]; threshold=p['threshold_pct']/100
        if [r['frame_id'] for r in p['frame_decisions']]!=sorted(boxes): raise ValueError('Frame mismatch')
        for r in p['frame_decisions']:
            sid,b=boxes[r['frame_id']]
            if sid!=r['scene_id']: raise ValueError('Scene mismatch')
            if r['decision']!='crop_candidate': continue
            if b is None: raise ValueError('Missing candidate geometry')
            c,v=viewport(b['bbox'],W,H,w,h)
            rows.append(dict(frame_id=r['frame_id'],scene_id=sid,bbox=b['bbox'],viewport=c,visibility=v,passed=v+1e-9>=threshold))
        if len(rows)!=p['retained']: raise ValueError('Candidate count mismatch')
        results.append(dict(policy=p['policy'],threshold=threshold,candidates=len(rows),passed=sum(r['passed'] for r in rows),mean_visibility=statistics.mean(r['visibility'] for r in rows) if rows else None,min_visibility=min((r['visibility'] for r in rows),default=None),frames=rows))
    return dict(phase='121.3.1.3.3',crop_resolution=[w,h],benchmark_passed=all(r['passed']==r['candidates'] for r in results),rendering_verified=False,production_execution_authorized=False,results=results)

def main():
    from .subject_geometry_analyzer import SubjectGeometryAnalyzer
    p=argparse.ArgumentParser();p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json');p.add_argument('--plan',default='output/benchmarks/scene_tracking/planning_report.json');p.add_argument('--policy',default='output/benchmarks/visibility_policy_integration.json');p.add_argument('--output',default='output/benchmarks/visibility_viewport.json');a=p.parse_args()
    load=lambda f:json.loads(Path(f).read_text(encoding='utf-8-sig'))
    r=analyze(SubjectGeometryAnalyzer(a.metadata),load(a.plan),load(a.policy));out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps({**r,'results':[{k:v for k,v in x.items() if k!='frames'} for x in r['results']]},indent=2))
if __name__=='__main__':main()
