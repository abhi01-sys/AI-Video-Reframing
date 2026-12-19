import argparse, json, math
from pathlib import Path
from itertools import groupby

def analyze(data, fps=30, min_run=15):
    cw,ch=data['crop_resolution']; rows=sorted(data['frame_metrics'],key=lambda r:r['frame_id']); n=data['total_frames']
    if [r['frame_id'] for r in rows]!=list(range(n)): raise ValueError('Invalid frame sequence')
    if fps<=0 or min_run<1: raise ValueError('Invalid parameters')
    result=[]
    for t in (100,95,90,85,80,75,70,65,60,55):
        scenes=[]
        for sid,group in groupby(rows,key=lambda r:r['scene_id']):
            frames=list(group); states=[]
            for r in frames:
                if r['status']=='missing_geometry': states.append(False); continue
                w,h=r['width'],r['height']
                if w<=0 or h<=0: raise ValueError('Invalid bbox')
                states.append(100*min(1,cw/w)*min(1,ch/h)+1e-9>=t)
            runs=[]; offset=0
            for eligible,g in groupby(states):
                length=len(list(g))
                if eligible: runs.append({'start':frames[offset]['frame_id'],'end':frames[offset+length-1]['frame_id'],'length':length})
                offset+=length
            retained=[False]*len(frames)
            for run in runs:
                if run['length']>=min_run:
                    for i in range(run['start']-frames[0]['frame_id'],run['end']-frames[0]['frame_id']+1): retained[i]=True
            switches=lambda s:sum(a!=b for a,b in zip(s,s[1:]))
            scenes.append(dict(scene_id=sid,frames=len(frames),eligible=sum(states),retained=sum(retained),switches=switches(states),filtered_switches=switches(retained),runs=runs))
        result.append(dict(threshold_pct=t,eligible=sum(s['eligible'] for s in scenes),retained=sum(s['retained'] for s in scenes),fully_eligible_scenes=sum(s['eligible']==s['frames'] for s in scenes),switches=sum(s['switches'] for s in scenes),filtered_switches=sum(s['filtered_switches'] for s in scenes),scenes=scenes))
    return dict(phase='121.3.1.2.5',total_frames=n,fps_assumed=fps,min_run_frames=min_run,min_run_seconds=min_run/fps,rendering_verified=False,results=result)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',default='output/benchmarks/crop_feasibility.json'); p.add_argument('--output',default='output/benchmarks/visibility_coverage.json'); p.add_argument('--fps',type=float,default=30); p.add_argument('--min-run',type=int,default=15); a=p.parse_args(); result=analyze(json.loads(Path(a.input).read_text()),a.fps,a.min_run); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(result,f,indent=2)
    for r in result['results']: print(r['threshold_pct'],r['eligible'],r['retained'],r['fully_eligible_scenes'],r['switches'],r['filtered_switches'])
