"""118.5.1: conservative runtime failure classification, no execution or retry."""
import argparse
import errno
import json
import subprocess
import unittest
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Decision:
    category: str
    code: str
    retry_eligible: bool
    action: str


def classify_exception(exc, operation='unknown'):
    """Classify live exceptions; operation is supplied by the calling component."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return Decision('transient', 'PROCESS_TIMEOUT', True, 'bounded_retry')
    if isinstance(exc, FileNotFoundError):
        if operation in ('ffmpeg_launch', 'ffprobe_launch'):
            return Decision('dependency', 'TOOL_MISSING', False, 'install_dependency')
        if operation == 'source_read':
            return Decision('input', 'SOURCE_MISSING', False, 'correct_source_path')
        return Decision('input', 'FILE_MISSING', False, 'inspect_missing_path')
    if isinstance(exc, PermissionError):
        return Decision('permission', 'ACCESS_DENIED', False, 'correct_permissions')
    if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno == errno.ENOMEM):
        return Decision('resource', 'MEMORY_EXHAUSTED', False, 'reduce_resource_usage')
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return Decision('resource', 'DISK_FULL', False, 'free_disk_space')
    if isinstance(exc, OSError) and exc.errno in (errno.EAGAIN, errno.EINTR):
        return Decision('transient', 'TEMPORARY_OS_FAILURE', True, 'bounded_retry')
    if isinstance(exc, subprocess.CalledProcessError):
        return Decision('process', 'PROCESS_FAILED', False, 'inspect_process_failure')
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return Decision('validation', 'INVALID_DATA', False, 'inspect_input_or_validation')
    return Decision('unknown', 'UNKNOWN_FAILURE', False, 'investigate')


def classify_report(report):
    """Existing controller reports flatten exceptions to text. Never infer retry from text."""
    if not isinstance(report, dict) or report.get('phase') != '118.4.6':
        return Decision('validation', 'INVALID_REPORT', False, 'inspect_report')
    stage = report.get('stage')
    if stage == 'blocked':
        return Decision('validation', 'EXECUTION_BLOCKED', False, 'resolve_preflight')
    if stage == 'diagnostic_completed' and report.get('diagnostic_execution_passed') is True and all(report.get(k) is False for k in ('production_execution_authorized','rendering_verified','source_identity_verified')):
        return Decision('none', 'NO_FAILURE', False, 'none')
    if stage == 'failed':
        evidence = report.get('runtime_evidence')
        if isinstance(evidence, dict):
            checks = evidence.get('diagnostic_checks', [])
            if isinstance(checks, list) and any(isinstance(c, dict) and c.get('passed') is False and c.get('check') in ('writer_verified','audio_verified','frame_count_preserved','source_fingerprint_chain','output_fingerprint_chain','diagnostic_only') for c in checks):
                return Decision('integrity', 'DIAGNOSTIC_CHECK_FAILED', False, 'reject_output')
        return Decision('unknown', 'UNSTRUCTURED_RUNTIME_FAILURE', False, 'inspect_original_exception')
    return Decision('validation', 'INVALID_REPORT_STATE', False, 'inspect_report')


class Tests(unittest.TestCase):
    def test_timeout(self): self.assertTrue(classify_exception(subprocess.TimeoutExpired('ffmpeg', 1)).retry_eligible)
    def test_temporary(self): self.assertTrue(classify_exception(OSError(errno.EAGAIN, 'busy')).retry_eligible)
    def test_missing_source(self): self.assertEqual(classify_exception(FileNotFoundError(), 'source_read').code, 'SOURCE_MISSING')
    def test_missing_tool(self): self.assertEqual(classify_exception(FileNotFoundError(), 'ffmpeg_launch').code, 'TOOL_MISSING')
    def test_disk(self): self.assertEqual(classify_exception(OSError(errno.ENOSPC, 'full')).code, 'DISK_FULL')
    def test_memory(self): self.assertFalse(classify_exception(MemoryError()).retry_eligible)
    def test_permission(self): self.assertEqual(classify_exception(PermissionError()).category, 'permission')
    def test_process(self): self.assertFalse(classify_exception(subprocess.CalledProcessError(1,'ffmpeg')).retry_eligible)
    def test_validation(self): self.assertFalse(classify_exception(ValueError('bad geometry')).retry_eligible)
    def test_unknown(self): self.assertFalse(classify_exception(RuntimeError()).retry_eligible)
    def test_blocked(self): self.assertEqual(classify_report({'phase':'118.4.6','stage':'blocked'}).code,'EXECUTION_BLOCKED')
    def test_flattened_timeout(self): self.assertFalse(classify_report({'phase':'118.4.6','stage':'failed','reason':'TimeoutExpired'}).retry_eligible)
    def test_integrity(self): self.assertEqual(classify_report({'phase':'118.4.6','stage':'failed','runtime_evidence':{'diagnostic_checks':[{'check':'audio_verified','passed':False}]}}).category,'integrity')
    def test_success(self): self.assertEqual(classify_report(dict(phase='118.4.6',stage='diagnostic_completed',diagnostic_execution_passed=True,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)).code,'NO_FAILURE')
    def test_malformed(self): self.assertEqual(classify_report(None).code,'INVALID_REPORT')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--report',type=Path,default=Path('output/controlled_rejection_result.json'))
    p.add_argument('--output',type=Path,default=Path('output/runtime_error_classification.json'))
    a=p.parse_args()
    if a.self_test:
        unittest.main(argv=['classifier'],verbosity=2); return
    if a.output.suffix.lower()!='.json' or a.output.resolve()==a.report.resolve():
        p.error('Separate JSON output required')
    report=json.loads(a.report.read_text(encoding='utf-8'))
    result=dict(phase='118.5.1',classification=asdict(classify_report(report)),production_execution_authorized=False,retry_performed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
