"""118.6.2: offline audit of recorded execution benchmark evidence."""
import argparse
import copy
import hashlib
import json
import math
import statistics as st
import tempfile
from pathlib import Path

LIVE = set('stage diagnostic cleanup safety source_preserved attempts evidence'.split())
SIM = set('stage attempts delays fresh_preflight probe_calls isolated artifacts_removed originals_preserved cleanup_flag diagnostic_flag safety'.split())
CASES = {'positive':2,'rejection':1,'full':None}
FAULTS = {'timeout_recovery':('diagnostic_completed',2,[1],2,1), 'timeout_exhaustion':('failed',3,[1,2],3,3), 'invalid_input':('failed',1,[],1,1), 'unknown_error':('failed',1,[],1,1), 'blocked_preflight':('blocked',1,[],0,0), 'cleanup_failure':('cleanup_unverified',1,[],1,0), 'full_mode':('blocked',1,[],0,0), 'success':('diagnostic_completed',1,[],1,0)}
FLAGS = ('production_execution_authorized','rendering_verified','source_identity_verified')

def number(x):
    return type(x) in (int,float) and math.isfinite(x) and x >= 0

def close(a,b):
    return number(a) and number(b) and math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9)

def audit(data):
    checks=[]; metrics={}
    def check(name,ok):
        checks.append({'check':name,'passed':ok is True})
    def count(value,expected):
        return type(value) is int and value==expected
    def assertions(row,keys):
        return set(row['checks'])==keys and all(v is True for v in row['checks'].values()) and row['passed'] is True
    try:
        check('benchmark_phase',data['phase']=='118.6.1')
        check('benchmark_claim',data['benchmark_passed'] is True)
        check('top_level_safety',all(data.get(k) is False for k in FLAGS))
        live=data['live']; sim=data['simulated']; rows=live['records']; faults=sim['records']
        check('live_coverage',len(rows)==9 and {(r['case'],r['repeat']) for r in rows}=={(c,i) for c in CASES for i in range(1,4)})
        check('simulated_coverage',len(faults)==8 and {r['case'] for r in faults}==set(FAULTS))
        check('simulation_scope',sim['phase']=='118.5.5' and sim['simulated'] is True and all(sim.get(k) is False for k in FLAGS[:2]))
        for section,records,keys,n in [(live,rows,LIVE,9),(sim,faults,SIM,8)]:
            check('record_counts_'+str(n),all(count(section[k],v) for k,v in [('experiments',len(records)),('passed',sum(r['passed'] is True for r in records)),('checks',sum(len(r['checks']) for r in records)),('passed_checks',sum(sum(v is True for v in r['checks'].values()) for r in records))]) and len(records)==n)
        for r in rows:
            c=r['case']; tag=f"{c}_{r['repeat']}"; pos=c=='positive'; e=r['elapsed_seconds']; t=r['controller_seconds']; p=r['probe_seconds']; f=r['frames']; d=r['render_seconds']
            check(tag+'_assertions',assertions(r,LIVE))
            check(tag+'_scope',r['scene_id']==CASES[c] and type(r['repeat']) is int and count(r['attempts'],1) and count(r['retries'],0))
            check(tag+'_timing',number(e) and number(t) and e>=t>0 and close(r['recovery_wrapper_seconds'],e-t))
            check(tag+'_media',number(p) and t>=p>=d>0 and count(f,29) and close(r['controller_excluding_probe_seconds'],t-p) and close(r['transform_fps'],f/d) and close(r['end_to_end_fps'],f/e) if pos else count(f,0) and d==0 and all(r[k] is None for k in ('probe_seconds','controller_excluding_probe_seconds','transform_fps','end_to_end_fps')))
        for c in CASES:
            group=[r for r in rows if r['case']==c]; times=[r['elapsed_seconds'] for r in group]; s=live['summary'][c]
            check(c+'_summary',count(s['runs'],len(group)) and count(s['passed'],sum(r['passed'] is True for r in group)) and all(close(s[k],v) for k,v in [('mean_seconds',st.mean(times)),('median_seconds',st.median(times)),('min_seconds',min(times)),('max_seconds',max(times))]))
        for r in faults:
            c=r['case']; stage,n,delays,probes,failures=FAULTS[c]
            check(c+'_assertions',assertions(r,SIM))
            check(c+'_behavior',r['stage']==stage and count(r['attempts'],n) and count(r['retries'],n-1) and r['simulated_waits']==delays and count(r['preflight_calls'],n) and count(r['probe_calls'],probes) and count(r['media_failure_calls'],failures) and number(r['processing_seconds']))
        pos=[r for r in rows if r['case']=='positive']; mean=lambda k:st.mean(r[k] for r in pos)
        latency=mean('elapsed_seconds'); overhead=mean('controller_excluding_probe_seconds')+mean('recovery_wrapper_seconds')
        metrics=dict(live_experiments=len(rows),simulated_experiments=len(faults),recorded_assertions=sum(len(r['checks']) for r in rows+faults),recorded_passed_assertions=sum(sum(v is True for v in r['checks'].values()) for r in rows+faults),mean_diagnostic_seconds=latency,mean_probe_seconds=mean('probe_seconds'),mean_controller_overhead_seconds=mean('controller_excluding_probe_seconds'),mean_recovery_wrapper_seconds=mean('recovery_wrapper_seconds'),management_overhead_percent=100*overhead/latency,mean_transform_fps=mean('transform_fps'),mean_end_to_end_fps=mean('end_to_end_fps'),frames=sum(r['frames'] for r in pos),simulated_processing_seconds=sum(r['processing_seconds'] for r in faults))
    except (KeyError,TypeError,ValueError,ArithmeticError,AttributeError) as exc:
        check('malformed_evidence_'+type(exc).__name__,False)
    passed=bool(checks) and all(c['passed'] for c in checks)
    return dict(phase='118.6.2',audit_passed=passed,diagnostic_integration_ready=passed,checks=checks,total_checks=len(checks),passed_checks=sum(c['passed'] for c in checks),metrics=metrics,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False,evidence_scope='Offline consistency audit; no media replay or independent source identity verification')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',default='output/execution_management_benchmark.json'); p.add_argument('--output',default='output/final_execution_management_audit.json'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    src=Path(a.input); dest=Path(a.output)
    if dest.suffix.lower()!='.json' or src.resolve()==dest.resolve(): p.error('Separate JSON output required')
    raw=src.read_bytes(); data=json.loads(raw); result=audit(data)
    if a.self_test:
        assert result['audit_passed'], 'Valid benchmark fixture required'
        mutations=[lambda d:d.update(benchmark_passed=False),lambda d:d['live']['records'].pop(),lambda d:d['live']['records'][0]['checks'].update(cleanup=False),lambda d:d['live']['records'][0].update(transform_fps=999),lambda d:d['simulated']['records'][0].update(retries=0),lambda d:d.update(production_execution_authorized=True),lambda d:d['live']['summary']['positive'].update(mean_seconds=999),lambda d:d.update(live=None)]
        for mutate in mutations:
            fixture=copy.deepcopy(data); mutate(fixture); assert not audit(fixture)['audit_passed']
        print('9/9 fixture-based tests passed'); return
    result['benchmark_sha256']=hashlib.sha256(raw).hexdigest(); dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path=Path(tmp)/'audit.json'; path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8'); path.replace(dest)
    print({k:v for k,v in result.items() if k not in ('checks','metrics')})
    if not result['audit_passed']: raise SystemExit(1)

if __name__=='__main__': main()
