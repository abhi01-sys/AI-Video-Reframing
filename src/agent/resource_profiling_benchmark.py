"""120.2: sample resource usage while running the existing 120.1 benchmark."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import statistics
import psutil


def discover_ollama(processes, excluded):
    """Identify local Ollama processes and descendants; retain attribution evidence."""
    found, evidence = {}, {}
    for p in processes:
        try:
            info = p.info
            name = (info.get('name') or '').lower()
            exe = (info.get('exe') or '').lower().replace('\\', '/')
            args = info.get('cmdline') or []
            executable = str(args[0]).lower().replace('\\', '/') if args else ''
            paths = (exe, executable)
            reason = None
            if 'ollama' in name:
                reason = 'process_name'
            elif any('/ollama/' in x or x.rsplit('/', 1)[-1] in ('ollama', 'ollama.exe') for x in paths):
                reason = 'executable_path'
            if reason is None:
                continue
            for q in [p] + p.children(recursive=True):
                if q.pid in excluded:
                    continue
                try:
                    qname = q.name()
                    qargs = q.cmdline()
                    worker = ('runner' in qname.lower() or 'llama' in qname.lower().replace('ollama', '') or any(str(a).lower() == 'runner' for a in qargs[1:]))
                    found[q.pid] = q
                    evidence[q.pid] = dict(pid=q.pid, name=qname, created=q.create_time(), reason=reason if q.pid == p.pid else 'ollama_descendant', worker_candidate=worker)
                except psutil.Error:
                    continue
        except psutil.Error:
            continue
    return found, list(evidence.values())


def sample_run(command, directory, interval):
    directory.mkdir(parents=True, exist_ok=False)
    samples, cache = [], {}
    logical = psutil.cpu_count() or 1
    psutil.cpu_percent(None)
    start = time.perf_counter()
    with (directory / 'benchmark.log').open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        root = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                groups = {'python_tree': {}, 'ollama': {}}
                try:
                    for p in [root] + root.children(recursive=True):
                        groups['python_tree'][p.pid] = p
                except psutil.Error:
                    pass
                groups['ollama'], attribution = discover_ollama(
                    psutil.process_iter(['name', 'exe', 'cmdline'], ad_value=None),
                    groups['python_tree'])
                row = {'elapsed_seconds': time.perf_counter()-start,
                       'system_cpu_percent': psutil.cpu_percent(None),
                       'system_ram_percent': psutil.virtual_memory().percent}
                row['ollama_attribution'] = attribution
                active = set()
                for name, processes in groups.items():
                    rss = cpu = count = measured = 0
                    for pid, p in processes.items():
                        try:
                            key = (pid, p.create_time()); active.add(key)
                            old = cache.get(key)
                            if old is None:
                                p.cpu_percent(None); cache[key] = p
                            else:
                                cpu += old.cpu_percent(None); measured += 1
                            rss += p.memory_info().rss; count += 1
                        except psutil.Error:
                            continue
                    row[name] = dict(rss_mib=rss/1048576, cpu_percent=cpu/logical,
                                     processes=count, cpu_measured_processes=measured)
                cache = {k:v for k,v in cache.items() if k in active}
                samples.append(row)
                time.sleep(interval)
        finally:
            if child.poll() is None:
                child.terminate(); child.wait()
        code = child.wait()
    stats = {}
    for name in ('python_tree', 'ollama'):
        for metric in ('rss_mib', 'cpu_percent'):
            values = [s[name][metric] for s in samples if s[name]['processes'] and (metric != 'cpu_percent' or s[name]['cpu_measured_processes'])]
            stats[f'{name}_{metric}'] = dict(mean=statistics.mean(values), peak=max(values), samples=len(values)) if values else None
    for metric in ('system_cpu_percent','system_ram_percent'):
        values = [s[metric] for s in samples[1:]]
        stats[metric] = dict(mean=statistics.mean(values), peak=max(values), samples=len(values)) if values else None
    workers = {(p['pid'], p['created']): p for row in samples for p in row['ollama_attribution'] if p['worker_candidate']}
    return dict(worker_candidates=list(workers.values()), worker_candidate_detected=bool(workers), attribution_verified=False, exit_code=code, elapsed_seconds=time.perf_counter()-start, sample_count=len(samples), statistics=stats, samples=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('output/resource_profiling_120_2_v2'))
    p.add_argument('--source', type=Path, default=Path('input/test2.mp4'))
    p.add_argument('--metadata', type=Path, default=Path('output/semantic_metadata/unified_scene_metadata.json'))
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--interval', type=float, default=0.5)
    a = p.parse_args()
    if not 1 <= a.repeats <= 20 or not 0.1 <= a.interval <= 10: p.error('Invalid repeats or interval')
    target = a.directory / 'latency'
    cmd = [sys.executable, '-m', 'src.agent.component_latency_benchmark', '--source', str(a.source), '--metadata', str(a.metadata), '--directory', str(target), '--repeats', str(a.repeats)]
    result = sample_run(cmd, a.directory, a.interval)
    summary = target / 'summary.json'
    baseline = json.loads(summary.read_text(encoding='utf-8')) if summary.exists() else {}
    result.update(phase='120.2', logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False), ram_mib=psutil.virtual_memory().total/1048576, interval_seconds=a.interval, benchmark_passed=result['exit_code']==0 and baseline.get('benchmark_passed') is True and baseline.get('source_preserved') is True and result['sample_count']>1, latency_summary=baseline, production_execution_authorized=False, rendering_verified=False, source_identity_verified=False)
    (a.directory/'resource_profile.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print({k:result[k] for k in ('phase','benchmark_passed','sample_count','elapsed_seconds','worker_candidate_detected')})
    raise SystemExit(0 if result['benchmark_passed'] else 1)

if __name__ == '__main__': main()
