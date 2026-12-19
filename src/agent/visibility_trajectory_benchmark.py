import argparse,json,math,statistics
from pathlib import Path
from fractions import Fraction

def visibility(b,c):
    x,y,X,Y=b; a,d,A,D=c
    return max(0,min(X,A)-max(x,a))*max(0,min(Y,D)-max(y,d))/((X-x)*(Y-y))

def evaluate(rows,t,alpha,W=1920,H=1140,w=639,h=1136):
    out=[]; prev=None; velocity=None; steps=[]; acc=[]; vs=[]; violations=0
    for r in rows:
        b=r['bbox']; x,y,X,Y=b; raw=r['viewport']; a,d=raw[:2]
        assert 0<=x<X<=W and 0<=y<Y<=H
        assert 0<=a<=W-w and 0<=d<=H-h and raw[2:]==[a+w,d+h]
        # Keep vertical position fixed; derive exact integer horizontal overlap requirement.
        overlap_y=max(0,min(Y,d+h)-max(y,d))
        assert overlap_y>0
        required=math.ceil(Fraction(str(t))*(X-x)*(Y-y)/overlap_y)
        lo=max(0,x+required-w); hi=min(W-w,X-required)
        assert required<=min(w,X-x) and lo<=a<=hi
        contiguous=prev is not None and r['scene_id']==prev['scene_id'] and r['frame_id']==prev['frame_id']+1
        proposed=round(alpha*a+(1-alpha)*prev['viewport'][0]) if contiguous else a
        p=max(lo,min(hi,proposed)); c=[p,d,p+w,d+h]; v=visibility(b,c)
        violations+=int(v+1e-12<t); vs.append(v)
        if contiguous:
            delta=p-prev['viewport'][0]; steps.append(abs(delta))
            if velocity is not None: acc.append(abs(delta-velocity))
            velocity=delta
        else: velocity=None
        item={'frame_id':r['frame_id'],'scene_id':r['scene_id'],'viewport':c,'visibility':v,'allowed_x':[lo,hi],'projected':p!=proposed};out.append(item);prev=item
    return {'alpha':alpha,'frames':len(rows),'steps':len(steps),'mean_displacement':statistics.mean(steps),'max_displacement':max(steps),'p95_displacement':sorted(steps)[math.ceil(.95*len(steps))-1],'mean_abs_acceleration':statistics.mean(acc),'mean_visibility':statistics.mean(vs),'min_visibility':min(vs),'violations':violations,'frames_detail':out}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='output/benchmarks/visibility_viewport.json');p.add_argument('--output',default='output/benchmarks/visibility_trajectory.json');args=p.parse_args()
    data=json.loads(Path(args.input).read_text());assert data['benchmark_passed'] and data['crop_resolution']==[639,1136]
    results=[]
    for policy in data['results']:
        rows=policy['frames']; assert len(rows)==policy['candidates'] and len({r['frame_id'] for r in rows})==len(rows)
        assert rows==sorted(rows,key=lambda r:r['frame_id'])
        runs=[evaluate(rows,policy['threshold'],a) for a in [.1,.2,.25,.3,.5,1.0]]
        assert all(r['violations']==0 for r in runs)
        results.append({'policy':policy['policy'],'threshold':policy['threshold'],'runs':runs})
        print(policy['policy'],[(r['alpha'],round(r['mean_displacement'],3),r['max_displacement'],round(r['mean_abs_acceleration'],3),round(r['mean_visibility']*100,3)) for r in runs])
    report={'phase':'121.3.1.3.4','benchmark_passed':True,'rendering_verified':False,'production_execution_authorized':False,'results':results}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
