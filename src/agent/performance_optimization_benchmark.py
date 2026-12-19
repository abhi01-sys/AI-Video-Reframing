"""120.4: paired diagnostic comparison of fresh parsing and session-local intent reuse."""
import argparse
import json
import statistics
from copy import deepcopy
from pathlib import Path
from time import perf_counter

FLAGS = dict(production_execution_authorized=False, rendering_verified=False,
             source_identity_verified=False)
INSTRUCTION = 'Keep the main person visible in 9:16 format using a blurred background'


class SessionParser:
    """One parser instance, one session; exact instruction keys, no persistent cache."""
    def __init__(self, parser, validator):
        self.parser = parser
        self.validator = validator
        self.cache = {}
        self.hits = self.misses = 0

    def parse(self, instruction):
        if instruction in self.cache:
            self.hits += 1
            return deepcopy(self.cache[instruction])
        self.misses += 1
        intent, response = self.parser.parse(instruction)
        self.validator(intent)
        if intent.original_instruction != instruction:
            raise ValueError('Instruction mismatch')
        if not intent.ambiguities and not intent.unsupported_requests:
            self.cache[instruction] = deepcopy((intent, response))
        return deepcopy((intent, response))


def benchmark(source, metadata, directory, repeats):
    from .scene_pipeline import build_agent
    from .ollama_provider import OllamaProvider
    from .intent_schema import validate_intent
    from .intent_reuse_planner import plan_video, signature
    from .global_consistency_validator import validate_video
    from .full_video_execution import execute
    from .source_video_verifier import fingerprint
    from .end_to_end_output_validator import validate
    digest = fingerprint(source)
    # Same provider configuration throughout this short, sequential session.
    agent = build_agent(OllamaProvider())
    original = agent.parser
    cached = SessionParser(original, validate_intent)
    rows = []
    def run(mode, i):
        start = perf_counter()
        agent.parser = original if mode == 'fresh' else cached
        before = cached.hits
        t = perf_counter()
        report, _ = plan_video(agent, metadata, INSTRUCTION, '9:16')
        planning = perf_counter()-t
        if report['intent_reuse']['parse_error'] is not None:
            raise ValueError('Parsing failed')
        intent = report['intent_reuse']['shared_intent']
        if intent['aspect_ratio'] != '9:16' or intent['background_effect'] != 'blur':
            raise ValueError('Intent mismatch')
        if not validate_video(report, metadata, '9:16')['global_consistency_verified']:
            raise ValueError('Global validation failed')
        output = directory / f'{mode}_{i}.mp4'
        t = perf_counter()
        execution = execute(source, report, metadata, output, '9:16', 'fit_blur', digest)
        execution_time = perf_counter()-t
        path = output.with_suffix('.json')
        path.write_text(json.dumps(dict(stage='diagnostic_completed', aspect_ratio='9:16',
            background_effect='blur', policy='fit_blur', planning_report=report,
            execution=execution, **FLAGS), indent=2), encoding='utf-8')
        t = perf_counter()
        audit = validate(source, output, path)
        validation_time = perf_counter()-t
        if audit['audit_passed'] is not True or fingerprint(source) != digest:
            raise ValueError('Independent validation or source integrity failed')
        row = dict(mode=mode, pair=i, planning_seconds=planning,
            parsing_seconds=report['intent_reuse']['parsing_seconds'],
            execution_seconds=execution_time, validation_seconds=validation_time,
            cache_hit=cached.hits>before, output_sha256=fingerprint(output),
            validation=audit, wall_seconds=perf_counter()-start, **FLAGS)
        print(mode, i, round(row['wall_seconds'], 3), 'seconds', flush=True)
        return row, signature(report)
    # Prime only the intent cache; record its cost separately.
    t = perf_counter()
    cached.parse(INSTRUCTION)
    priming = perf_counter()-t
    for i in range(1, repeats+1):
        pair = {}
        for mode in (('fresh','cached') if i%2 else ('cached','fresh')):
            pair[mode] = run(mode,i)
        a, sa = pair['fresh']; b, sb = pair['cached']
        rows.append(dict(fresh=a, cached=b, planning_equivalent=sa==sb,
                         output_hash_equal=a['output_sha256']==b['output_sha256']))
    fresh = statistics.mean(r['fresh']['wall_seconds'] for r in rows)
    optimized = statistics.mean(r['cached']['wall_seconds'] for r in rows)
    preserved = fingerprint(source)==digest
    passed = preserved and all(r['planning_equivalent'] and r['output_hash_equal'] and r['cached']['cache_hit'] for r in rows)
    return dict(phase='120.4', pairs=rows, benchmark_passed=passed,
        source_preserved=preserved, priming_seconds=priming, cache_hits=cached.hits,
        cache_misses=cached.misses, fresh_mean_seconds=fresh, cached_mean_seconds=optimized,
        speedup=fresh/optimized, reduction_percent=100*(1-optimized/fresh),
        cached_mean_including_amortized_priming=optimized+priming/repeats, **FLAGS)


def self_test():
    from types import SimpleNamespace
    calls = []
    def parse(x):
        calls.append(x)
        return SimpleNamespace(original_instruction=x, ambiguities=['vague'] if x=='vague' else [], unsupported_requests=[]), None
    p = SessionParser(SimpleNamespace(parse=parse), lambda x: None)
    a,_ = p.parse('test'); a.ambiguities.append('mutation')
    assert p.parse('test')[0].ambiguities == []
    p.parse('other'); p.parse('vague'); p.parse('vague')
    assert calls == ['test','other','vague','vague']
    assert (p.hits,p.misses)==(1,4)
    print('Cache isolation, exact keys, ambiguous bypass and counters passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('input/test2.mp4'))
    p.add_argument('--metadata', type=Path, default=Path('output/semantic_metadata/unified_scene_metadata.json'))
    p.add_argument('--directory', type=Path, default=Path('output/performance_optimization_120_4'))
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not 1<=args.repeats<=20: p.error('repeats must be 1–20')
    metadata = json.loads(args.metadata.read_text(encoding='utf-8'))
    args.directory.mkdir(parents=True, exist_ok=False)
    try:
        result = benchmark(args.source, metadata, args.directory, args.repeats)
    except Exception as exc:
        result = dict(phase='120.4', benchmark_passed=False, error=f'{type(exc).__name__}: {exc}', **FLAGS)
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='pairs'})
    raise SystemExit(0 if result['benchmark_passed'] else 1)

if __name__=='__main__': main()
