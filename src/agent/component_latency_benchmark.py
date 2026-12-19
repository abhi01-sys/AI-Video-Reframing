"""120.1: repeated live diagnostic latency, using existing lifecycle timestamps."""
import argparse
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

FLAGS = dict(production_execution_authorized=False, rendering_verified=False,
             source_identity_verified=False)
STAGES = ('intent', 'evidence', 'subject_selection', 'layout', 'trajectory', 'recovery')


def stage_times(report):
    totals = dict.fromkeys(STAGES + ('terminal_decision', 'scene_overhead'), 0.0)
    calls = dict.fromkeys(STAGES, 0)
    for row in report['scenes']:
        prev = 0.0
        for event in row['result']['history']:
            now = event['elapsed_seconds']
            if not math.isfinite(now) or now < prev:
                raise ValueError('Invalid lifecycle timestamps')
            target = event['to']
            key = target if target in STAGES else 'terminal_decision'
            totals[key] += now - prev
            if target in calls:
                calls[target] += 1
            prev = now
        overhead = row['elapsed_seconds'] - prev
        if overhead < -1e-6:
            raise ValueError('Scene elapsed time inconsistent')
        totals['scene_overhead'] += max(0, overhead)
    return totals, calls


def measure(source, metadata, directory, repeats):
    from .unified_agent_pipeline import fresh_plan
    from .global_consistency_validator import validate_video
    from .full_video_execution import execute
    from .source_video_verifier import fingerprint
    from .end_to_end_output_validator import validate
    instruction = 'Keep the main person visible in 9:16 format using a blurred background'
    digest = fingerprint(source)
    rows = []
    for i in range(1, repeats + 1):
        start = perf_counter()
        row = dict(run=i, **FLAGS)
        try:
            t = perf_counter(); report = fresh_plan(metadata, instruction, '9:16')
            planning = perf_counter()-t
            stages, calls = stage_times(report)
            reuse = report['intent_reuse']; parse = reuse['parsing_seconds']
            if reuse['parser_calls'] != 1 or reuse['parse_error'] is not None:
                raise ValueError('Intent reuse failed')
            t = perf_counter(); audit = validate_video(report, metadata, '9:16')
            global_time = perf_counter()-t
            if audit['global_consistency_verified'] is not True:
                raise ValueError('Global validation failed')
            intent = reuse['shared_intent']
            if intent['aspect_ratio'] != '9:16' or intent['background_effect'] != 'blur':
                raise ValueError('Intent mismatch')
            output = directory / f'run_{i}.mp4'
            t = perf_counter(); execution = execute(source, report, metadata, output, '9:16', 'fit_blur', digest)
            execution_wall = perf_counter()-t
            report_path = directory / f'run_{i}.json'
            report_path.write_text(json.dumps(dict(stage='diagnostic_completed', aspect_ratio='9:16', background_effect='blur', policy='fit_blur', planning_report=report, execution=execution, **FLAGS), indent=2), encoding='utf-8')
            t = perf_counter(); validation = validate(source, output, report_path)
            validation_wall = perf_counter()-t
            if validation['audit_passed'] is not True or fingerprint(source) != digest:
                raise ValueError('Independent validation or source integrity failed')
            transform = execution['render_seconds']; audio = execution['audio_evidence']['processing_seconds']
            planning_other = planning-parse-sum(stages.values())
            execution_other = execution_wall-transform-audio
            if min(planning_other, execution_other) < -1e-6:
                raise ValueError('Timing accounting inconsistent')
            row.update(status='passed', planning_seconds=planning, execution_seconds=execution_wall,
                       stage_completed_counts=calls, planned_frames=execution['planned_frames'],
                       fallback_frames=execution['fallback_frames'], frames=execution['frames_written'],
                       validation=validation, components=dict(intent_parsing=parse, **stages,
                       planning_other=max(0,planning_other), extra_global_validation=global_time,
                       frame_transformation=transform, audio_mux_and_checks=audio,
                       execution_other=max(0,execution_other), independent_validation=validation_wall))
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        row['wall_seconds'] = perf_counter()-start
        rows.append(row)
        print(f"Run {i}: {row['status']} ({row['wall_seconds']:.2f}s)", flush=True)
    good = [r for r in rows if r['status']=='passed']
    stats = {}
    if good:
        for key in good[0]['components']:
            values = [r['components'][key] for r in good]
            stats[key] = dict(mean=statistics.mean(values), median=statistics.median(values), min=min(values), max=max(values))
    return dict(phase='120.1', runs=rows, successful_runs=len(good), requested_runs=repeats,
                benchmark_passed=len(good)==repeats, component_statistics=stats,
                source_sha256=digest, source_preserved=fingerprint(source)==digest, **FLAGS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('input/test2.mp4'))
    p.add_argument('--metadata',type=Path,default=Path('output/semantic_metadata/unified_scene_metadata.json'))
    p.add_argument('--directory',type=Path,default=Path('output/component_latency_120_1'))
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if not 1<=args.repeats<=20: p.error('repeats must be 1–20')
    metadata=json.loads(args.metadata.read_text(encoding='utf-8'))
    args.directory.mkdir(parents=True,exist_ok=False)
    result=measure(args.source,metadata,args.directory,args.repeats)
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print({k:result[k] for k in ('phase','successful_runs','requested_runs','benchmark_passed','source_preserved')})
    raise SystemExit(0 if result['benchmark_passed'] and result['source_preserved'] else 1)

if __name__=='__main__': main()
