"""117.5: offline audit and consolidation; never authorizes execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from .multi_scene_integration_benchmark import CASES, evaluate, summarize
from .global_consistency_validator import validate_video
from .intent_reuse_planner import signature


def load(path, sources):
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def audit(output):
    sources, checks, records = {}, [], []
    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
    def read(path):
        return load(output / path, sources)
    metadata = read('semantic_metadata/unified_scene_metadata.json')
    baseline = read('multi_scene_planning_result.json')
    optimized = read('intent_reuse_result.json')
    for name, report, saved in [('baseline', baseline, 'global_consistency_result.json'),
                                ('optimized', optimized, 'intent_reuse_validation.json')]:
        actual = validate_video(report, metadata, '9:16')
        check(name + ': global audit', actual['global_consistency_verified'])
        check(name + ': saved validation matches', actual == read(saved))
    check('117.3 regression', signature(baseline) == signature(optimized))
    reuse = optimized['intent_reuse']
    check('117.3 intent reuse', reuse['parser_calls'] == 1 and reuse['parse_error'] is None and reuse['scene_parser_requests'] == len(metadata['scenes']))
    expected = {c[0]: c[1:] for c in CASES}
    seen = set()
    for filename in ('multi_scene_integration_benchmark.json', 'multi_scene_integration_remaining.json'):
        report = read(filename)
        rows = report['records']
        check(filename + ': summary', summarize(rows) == report)
        check(filename + ': nonempty', bool(rows))
        for r in rows:
            name = r['case']
            instruction, ratio, expectation = expected[name]
            b, o = r['baseline'], r['optimized']
            actual, bv, ov = evaluate(b, o, metadata, ratio, expectation)
            check(name + ': unique case', name not in seen)
            seen.add(name)
            check(name + ': instruction and ratio', r['instruction'] == b['instruction'] == o['instruction'] == instruction and r['ratio'] == ratio)
            check(name + ': integration replay', actual == r['checks'] and all(actual.values()) and r['passed'] is True)
            check(name + ': global replay', bv == r['baseline_validation'] and ov == r['optimized_validation'])
            bt, ot = b['processing_seconds'], o['processing_seconds']
            check(name + ': timing', math.isfinite(bt) and math.isfinite(ot) and bt > 0 and ot > 0 and r['baseline_seconds'] == bt and r['optimized_seconds'] == ot and math.isclose(r['speedup'], bt / ot))
            check(name + ': status summary', r['baseline_status'] == b['status_counts'] and r['optimized_status'] == o['status_counts'])
            records.append(dict(case=name, baseline_seconds=bt, optimized_seconds=ot, speedup=bt/ot,
                status=o['status_counts'], planned_frames=ov['planned_frames'], total_frames=ov['total_frames'],
                integration_checks=len(actual), global_checks=bv['total_checks']+ov['total_checks'],
                parser_calls=o['intent_reuse']['parser_calls'], video_planning_gate_passed=ov['video_planning_gate_passed'],
                abstentions=[dict(scene_id=s['scene_id'], reason=s['reason']) for s in o['scenes'] if s['stage']!='planned']))
    check('all seven cases covered', seen == set(expected))
    passed = all(c['passed'] for c in checks)
    return dict(phase='117.5', source_sha256=sources, checks=checks, audit_passed=passed,
        benchmark_complete=passed, experiments=len(records), mean_speedup=mean(r['speedup'] for r in records),
        mean_latency_reduction_percent=mean(100*(1-1/r['speedup']) for r in records),
        records=records, all_benchmark_videos_planned=all(r['video_planning_gate_passed'] for r in records),
        production_execution_authorized=False, rendering_verified=False, physical_identity_verified=False,
        phase_9_8_audits_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=Path('output'))
    args=p.parse_args()
    try:
        result=audit(args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        result=dict(phase='117.5', audit_passed=False, benchmark_complete=False, error=f'{type(exc).__name__}: {exc}', production_execution_authorized=False, rendering_verified=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path=args.output_dir/'final_video_planning_report.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    lines=['# Video-level planning report', '', f"Audit passed: {result['audit_passed']}", '', 'Production execution authorized: False', 'Rendering verified: False']
    if 'error' in result: lines.append(result['error'])
    for r in result.get('records', []):
        lines.append(f"- {r['case']}: {r['speedup']:.2f}x; {r['planned_frames']}/{r['total_frames']} frames planned; {r['status']}")
    (args.output_dir/'final_video_planning_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print({k:v for k,v in result.items() if k not in ('records','checks','source_sha256')})
    if not result['audit_passed']: raise SystemExit(1)

if __name__=='__main__': main()
