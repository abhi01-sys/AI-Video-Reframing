"""Read-only diagnostic using existing geometry and layout modules."""
import argparse,json
from pathlib import Path
from statistics import mean

def analyze(metadata, report, geometry, planner):
    g=geometry.SubjectGeometryAnalyzer(metadata)
    W,H=g.frame_width,g.frame_height
    cw,ch=planner.calculate_integer_crop(W,H,'9:16')
    rows=[]; scenes=[]
    for s in report['scenes']:
        sid=s['scene_id']; ids=s['result']['artifacts']['subject_selection']['selected_objects']
        if len(ids)!=1: raise ValueError(f'Expected single subject in scene {sid}')
        obj=ids[0]; track=g.extract_track_geometry(sid,obj); scene=g.get_scene(sid)
        if (s['start_frame'],s['end_frame'])!=(scene['start_frame'],scene['end_frame']): raise ValueError('Scene interval mismatch')
        local=[]
        for f in range(s['start_frame'],s['end_frame']):
            b=track['frames'].get(f); r={'scene_id':sid,'frame_id':f,'subject_id':obj}
            if b is None: r['status']='missing_geometry'
            else:
                p=planner.plan_frame(b['bbox'],W,H,'9:16')
                r.update(width=b['width'],height=b['height'],width_overflow=max(0,b['width']-cw),height_overflow=max(0,b['height']-ch),status=p['padding_status'] if p['layout']=='single_subject' else 'raw_crop_infeasible',applied_padding=p['applied_padding'])
            local.append(r)
        rows.extend(local); valid=[r for r in local if 'width' in r]; counts={k:sum(r['status']==k for r in local) for k in ['missing_geometry','raw_crop_infeasible','full_padding','reduced_padding']}
        scenes.append(dict(scene_id=sid,subject_id=obj,frames=len(local),**counts,mean_width=mean(r['width'] for r in valid) if valid else None,max_width=max((r['width'] for r in valid),default=None),max_height=max((r['height'] for r in valid),default=None),planning_reason=s['reason'],track_geometry_status=track['geometry_status']))
    return dict(source_resolution=[W,H],crop_resolution=[cw,ch],total_frames=len(rows),scenes=scenes,frame_metrics=rows,execution_verified=False)

def main():
    from src.agent import subject_geometry_analyzer as geometry, single_subject_layout_planner as planner
    p=argparse.ArgumentParser(); p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json'); p.add_argument('--plan',default='output/benchmarks/scene_tracking/planning_report.json'); p.add_argument('--output',default='output/benchmarks/crop_feasibility.json'); a=p.parse_args()
    result=analyze(a.metadata,json.loads(Path(a.plan).read_text(encoding='utf-8-sig')),geometry,planner)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='frame_metrics'},indent=2))
if __name__=='__main__': main()
