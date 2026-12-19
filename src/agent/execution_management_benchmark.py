"""118.6.1: live diagnostic timings and separate simulated fault benchmark."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from .execution_failure_recovery import run
from .fault_injection_benchmark import benchmark as faults

FLAGS = ('production_execution_authorized', 'rendering_verified', 'source_identity_verified')

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def measure(source, report, metadata, repeats=3, runner=run):
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError('repeats must be 1..20')
    rows = []
    original = digest(source)
    for repeat in range(1, repeats+1):
        for case, sid, expected in [('positive', 2, 'diagnostic_completed'), ('rejection', 1, 'blocked'), ('full', None, 'blocked')]:
            start = time.perf_counter()
            r = runner(source, report, metadata, sid)
            elapsed = time.perf_counter()-start
            audit = r['retry_audit']
            execution = r.get('execution_report') or {}
            evidence = execution.get('runtime_evidence') or {}
            writer = evidence.get('writer_evidence') or {}
            frames = writer.get('frames_written', 0)
            render = writer.get('render_seconds', 0)
            controller = execution.get('processing_seconds')
            probe = evidence.get('processing_seconds')
            positive = expected == 'diagnostic_completed'
            checks = dict(stage=r['stage']==expected, diagnostic=r['diagnostic_execution_passed'] is positive,
                          cleanup=r['cleanup_verified'] is True, safety=all(r.get(k) is False for k in FLAGS),
                          source_preserved=digest(source)==original,
                          attempts=audit['attempts']==1 and audit['retries']==0,
                          evidence=(evidence.get('capability_probe_passed') is True and frames>0 and render>0) if positive else not evidence)
            rows.append(dict(case=case, repeat=repeat, scene_id=sid, passed=all(checks.values()), checks=checks,
                             elapsed_seconds=elapsed, attempts=audit['attempts'], retries=audit['retries'],
                             controller_seconds=controller, probe_seconds=probe,
                             controller_excluding_probe_seconds=controller-probe if controller is not None and probe is not None else None,
                             recovery_wrapper_seconds=elapsed-controller if controller is not None and audit['attempts']==1 else None,
                             frames=frames, render_seconds=render, transform_fps=frames/render if render>0 else None,
                             end_to_end_fps=frames/elapsed if positive and frames and elapsed>0 else None))
    summary = {}
    for case in ('positive','rejection','full'):
        group = [r for r in rows if r['case']==case]
        times = [r['elapsed_seconds'] for r in group]
        summary[case] = dict(runs=len(group), passed=sum(r['passed'] for r in group), mean_seconds=statistics.mean(times), median_seconds=statistics.median(times), min_seconds=min(times), max_seconds=max(times))
    return dict(records=rows, summary=summary, experiments=len(rows), passed=sum(r['passed'] for r in rows), checks=sum(len(r['checks']) for r in rows), passed_checks=sum(sum(r['checks'].values()) for r in rows))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--report',default='output/intent_reuse_result.json'); p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json'); p.add_argument('--output',default='output/execution_management_benchmark.json'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--simulated-only',action='store_true')
    a=p.parse_args(); dest=Path(a.output)
    if dest.suffix.lower()!='.json' or dest.resolve() in {Path(x).resolve() for x in (a.source,a.report,a.metadata)}: p.error('Separate JSON output required')
    live=None if a.simulated_only else measure(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),json.loads(Path(a.metadata).read_text(encoding='utf-8')),a.repeats)
    simulated=faults()
    passed=live is not None and live['passed']==live['experiments'] and simulated['passed']==simulated['experiments']
    result=dict(phase='118.6.1',live=live,simulated=simulated,benchmark_passed=passed,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
    dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(dict(phase=result['phase'],live_experiments=live['experiments'] if live else 0,live_passed=live['passed'] if live else 0,simulated_experiments=simulated['experiments'],simulated_passed=simulated['passed'],benchmark_passed=passed))
    if not passed and not (a.simulated_only and simulated['passed']==simulated['experiments']): raise SystemExit(1)

if __name__=='__main__': main()
