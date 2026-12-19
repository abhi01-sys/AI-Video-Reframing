"""118.5.2: bounded retries for explicitly replay-safe diagnostic operations."""
import argparse
import json
import math
import subprocess
import time
import unittest
from dataclasses import dataclass, asdict
from pathlib import Path
from .runtime_error_classifier import classify_exception


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_delay: float = 1.0
    multiplier: float = 2.0
    max_delay: float = 8.0

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 10:
            raise ValueError('max_attempts must be 1..10')
        for value in (self.initial_delay, self.multiplier, self.max_delay):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Finite numeric policy required')
        if not 0 <= self.initial_delay <= self.max_delay <= 60 or not 1 <= self.multiplier <= 10:
            raise ValueError('Invalid backoff bounds')


def execute(operation, *, replay_safe=False, policy=RetryPolicy(), sleep=time.sleep, operation_name='unknown'):
    """Return (value, audit); on operation failure value is None. Caller must inspect audit.

    Only use with isolated diagnostic operations that clean up after failure.
    A returned value is not independently validated here.
    """
    if not callable(operation) or not callable(sleep) or not isinstance(policy, RetryPolicy):
        raise TypeError('Invalid retry arguments')
    history = []
    start = time.perf_counter()
    delay = policy.initial_delay
    def finish(status, value=None):
        return value, dict(phase='118.5.2', status=status, attempts=len(history),
            retries=max(0, len(history)-1), history=history, policy=asdict(policy),
            processing_seconds=time.perf_counter()-start,
            production_execution_authorized=False, rendering_verified=False)
    for attempt in range(1, policy.max_attempts+1):
        try:
            value = operation()
        except Exception as exc:
            decision = classify_exception(exc, operation_name)
            row = dict(attempt=attempt, status='failed', exception_type=type(exc).__name__,
                       classification=asdict(decision), scheduled_delay=0.0)
            history.append(row)
            if not decision.retry_eligible or replay_safe is not True:
                return finish('not_retryable')
            if attempt == policy.max_attempts:
                return finish('exhausted')
            row['scheduled_delay'] = delay
            try:
                sleep(delay)
            except Exception as wait_error:
                row['wait_failure'] = type(wait_error).__name__
                return finish('backoff_failed')
            delay = min(policy.max_delay, delay * policy.multiplier)
        else:
            history.append(dict(attempt=attempt, status='returned', scheduled_delay=0.0))
            return finish('returned', value)


def simulate(failures, *, replay_safe=True, policy=RetryPolicy()):
    pending = iter(failures)
    waits = []
    def operation():
        error = next(pending, None)
        if error is not None:
            raise error
        return 'synthetic result'
    _, audit = execute(operation, replay_safe=replay_safe, policy=policy, sleep=waits.append)
    audit['simulated_waits'] = waits
    return audit


def timeout():
    return subprocess.TimeoutExpired('synthetic', 1)


class Tests(unittest.TestCase):
    def test_success(self): self.assertEqual(simulate([])['attempts'], 1)
    def test_recovery(self):
        r = simulate([timeout(), timeout()]); self.assertEqual((r['status'], r['simulated_waits']), ('returned', [1, 2]))
    def test_exhaustion(self):
        r = simulate([timeout()]*3); self.assertEqual((r['status'], r['attempts']), ('exhausted', 3))
    def test_validation(self): self.assertEqual(simulate([ValueError('invalid')])['retries'], 0)
    def test_unknown(self): self.assertEqual(simulate([RuntimeError('timeout')])['retries'], 0)
    def test_unsafe(self): self.assertEqual(simulate([timeout()], replay_safe=False)['retries'], 0)
    def test_cap(self): self.assertEqual(simulate([timeout()]*4, policy=RetryPolicy(5, 1, 2, 3))['simulated_waits'], [1,2,3,3])
    def test_invalid_policy(self):
        for kwargs in ({'max_attempts':0}, {'initial_delay':float('nan')}, {'multiplier':0}, {'max_delay':61}):
            with self.assertRaises(ValueError): RetryPolicy(**kwargs)
    def test_wait_failure(self):
        def fail(): raise timeout()
        def wait(_): raise OSError('wait failed')
        self.assertEqual(execute(fail, replay_safe=True, sleep=wait)[1]['status'], 'backoff_failed')
    def test_returned_failure_not_retried(self):
        value, audit = execute(lambda: {'stage':'blocked'}, replay_safe=True)
        self.assertEqual((value['stage'], audit['attempts']), ('blocked', 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--output', type=Path, default=Path('output/bounded_retry_result.json'))
    a = p.parse_args()
    if a.self_test:
        unittest.main(argv=['retry'], verbosity=2); return
    cases = [('recovery', [timeout(),timeout()], True, 'returned',3),
             ('exhaustion',[timeout()]*3,True,'exhausted',3),
             ('validation',[ValueError('invalid geometry')],True,'not_retryable',1),
             ('unsafe',[timeout()],False,'not_retryable',1),
             ('unknown',[RuntimeError('timeout')],True,'not_retryable',1)]
    records = []
    for name, errors, safe, status, attempts in cases:
        r = simulate(errors, replay_safe=safe)
        records.append(dict(case=name, passed=r['status']==status and r['attempts']==attempts and r['simulated_waits']==([1,2] if attempts==3 else []), audit=r))
    result = dict(phase='118.5.2', simulated=True, experiments=len(records), passed=sum(r['passed'] for r in records), records=records, production_execution_authorized=False, rendering_verified=False)
    if a.output.suffix.lower() != '.json': p.error('JSON output required')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='records'})
    if result['passed'] != len(records): raise SystemExit(1)

if __name__ == '__main__': main()
