"""119.4: fresh aspect-ratio planning and guarded full-video diagnostics."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from .unified_agent_pipeline import fresh_plan, METADATA
from .global_consistency_validator import validate_video
from .full_video_execution import prepare, execute, RESOLUTIONS
from .source_video_verifier import fingerprint

SAFETY = dict(production_execution_authorized=False, rendering_verified=False,
              source_identity_verified=False)
RATIOS = ('9:16', '16:9', '1:1', '4:5')
CASES = [(f'A{i+1}', ratio, blur) for i, (blur, ratio) in enumerate(
    (b, r) for b in (True, False) for r in RATIOS)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate(source, metadata, directory, case, digest, planner=fresh_plan,
             renderer=execute):
    cid, ratio, blur = case
    effect = 'blur' if blur else 'none'
    policy = 'fit_blur' if blur else 'strict'
    instruction = (f'Keep the main person visible in {ratio} format '
                   + ('using a blurred background' if blur else 'without background blur'))
    start = perf_counter()
    row = dict(case_id=cid, aspect_ratio=ratio, background_effect=effect,
               instruction=instruction, policy=policy, **SAFETY)
    try:
        report = planner(metadata, instruction, ratio)
        row['planning_seconds'] = perf_counter() - start
        row['planning_report'] = report
        audit = validate_video(report, metadata, ratio)
        row['global_validation'] = audit
        require(report['instruction'] == instruction and
                audit['global_consistency_verified'] is True, 'Planning consistency failed')
        row['status_counts'] = report['status_counts']
        row['planned_frame_percent'] = report['planned_frame_percent']
        row['intent_reuse'] = report.get('intent_reuse')
        for scene in report['scenes']:
            artifacts = scene['result']['artifacts']
            intent = artifacts['intent']
            require(intent['aspect_ratio'] == ratio and intent['background_effect'] == effect,
                    'Parsed ratio or background differs from request')
            if scene['stage'] == 'planned':
                plan = artifacts['recovery']['plan']
                require(plan['aspect_ratio'] == ratio and plan['background_effect'] == effect,
                        'Accepted plan differs from requested ratio or background')
        try:
            prepare(report, metadata, ratio, policy)
        except ValueError as exc:
            row.update(stage='preflight_rejected', reason=str(exc))
        else:
            output = directory / (cid + '.mp4')
            evidence = renderer(source, report, metadata, output, ratio, policy, digest)
            row['execution'] = evidence
            w, h = RESOLUTIONS[ratio]
            total = metadata['video_info']['total_frames']
            require(evidence['diagnostic_execution_passed'] is True and
                    all(evidence.get(k) is False for k in SAFETY) and
                    (evidence['width'], evidence['height']) == (w, h) and
                    evidence['frames_written'] == total and evidence['dropped_frames'] == 0 and
                    evidence['planned_frames'] + evidence['fallback_frames'] == total and
                    (blur or evidence['fallback_frames'] == 0) and
                    evidence['source_sha256'] == digest and
                    fingerprint(output) == evidence['output_sha256'] and
                    all(evidence['audio_evidence'][k] is True for k in
                        ('audio_preserved', 'stream_timing_verified', 'video_content_unchanged')),
                    'Output evidence failed')
            row['stage'] = 'diagnostic_completed'
    except Exception as exc:
        row.update(stage='failed', error=f'{type(exc).__name__}: {exc}')
    row['source_preserved'] = fingerprint(source) == digest
    if not row['source_preserved']:
        row.update(stage='failed', error='Source fingerprint changed')
    row['processing_seconds'] = perf_counter() - start
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='input/test2.mp4')
    p.add_argument('--directory', default='output/aspect_ratio_integration_119_4')
    a = p.parse_args()
    source, directory = Path(a.source).resolve(), Path(a.directory).resolve()
    metadata = json.loads(METADATA.read_text(encoding='utf-8-sig'))
    digest = fingerprint(source)
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in CASES:
        row = evaluate(source, metadata, directory, case, digest)
        rows.append(row)
        (directory / (case[0] + '.json')).write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
        print(case[0], case[1], row['stage'], row.get('status_counts'), flush=True)
        if not row['source_preserved']:
            break
    summary = dict(phase='119.4', source_sha256=digest, experiments=len(rows),
                   expected_experiments=len(CASES),
                   diagnostic_completed=sum(r['stage']=='diagnostic_completed' for r in rows),
                   preflight_rejected=sum(r['stage']=='preflight_rejected' for r in rows),
                   failed=sum(r['stage']=='failed' for r in rows),
                   cases=[{k:v for k,v in r.items() if k not in ('planning_report','global_validation')} for r in rows], **SAFETY)
    (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print({k:v for k,v in summary.items() if k!='cases'})


if __name__ == '__main__':
    main()
