"""118.4.1: Decode and verify source video properties; no rendering authority."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

import cv2
import numpy as np


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(source, metadata):
    started = perf_counter()
    checks = []
    observed = {}
    expected = {}
    decoded = 0
    invalid = 0
    digest = None
    cap = None

    def check(name, passed, detail=''):
        checks.append(dict(check=name, passed=bool(passed), detail=detail))

    try:
        path = Path(source)
        info = metadata['video_info']
        for key in ('width', 'height', 'total_frames'):
            value = info[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f'Invalid metadata: {key}')
            expected[key] = value
        fps = info['fps']
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid metadata FPS')
        expected['fps'] = fps
        check('metadata_valid', True)
        available = path.is_file() and path.stat().st_size > 0
        check('source_file_available', available)
        if not available:
            raise ValueError('Missing or empty source file')
        digest = fingerprint(path)
        cap = cv2.VideoCapture(str(path))
        check('decoder_opened', cap.isOpened())
        if not cap.isOpened():
            raise ValueError('OpenCV could not open source')
        for key, prop in [('width', cv2.CAP_PROP_FRAME_WIDTH),
                          ('height', cv2.CAP_PROP_FRAME_HEIGHT),
                          ('fps', cv2.CAP_PROP_FPS),
                          ('reported_frame_count', cv2.CAP_PROP_FRAME_COUNT)]:
            value = cap.get(prop)
            observed[key] = value if math.isfinite(value) else None
        for key in ('width', 'height'):
            check(f'{key}_matches', observed[key] == expected[key])
        check('fps_matches', observed['fps'] is not None and
              math.isclose(observed['fps'], fps, rel_tol=0, abs_tol=0.01),
              'Absolute tolerance: 0.01 FPS')
        # Decode sequentially; stop early if metadata frame count is exceeded.
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1
            if (frame is None or frame.shape != (expected['height'], expected['width'], 3)
                    or frame.dtype != np.uint8):
                invalid += 1
            if decoded > expected['total_frames']:
                break
        check('decoded_frame_count_matches', decoded == expected['total_frames'])
        check('frame_integrity', decoded > 0 and invalid == 0)
        check('source_hash_unchanged', fingerprint(path) == digest)
    except Exception as exc:
        check('verification_error', False, f'{type(exc).__name__}: {exc}')
    finally:
        if cap is not None:
            cap.release()
    passed = len(checks) == 9 and all(c['passed'] for c in checks)
    return dict(phase='118.4.1', source=str(source), expected=expected,
                observed=observed, decoded_frames=decoded, invalid_frames=invalid,
                source_sha256=digest, checks=checks, total_checks=len(checks),
                passed_checks=sum(c['passed'] for c in checks),
                source_video_verified=passed, source_identity_verified=False,
                production_execution_authorized=False, rendering_verified=False,
                processing_seconds=perf_counter()-started)


class TestVerifier(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'sample.avi'
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
        if not writer.isOpened():
            self.fail('MJPG test writer unavailable')
        try:
            for i in range(5):
                writer.write(np.full((48, 64, 3), i*30, dtype=np.uint8))
        finally:
            writer.release()
        self.metadata = {'video_info': dict(width=64, height=48, fps=10, total_frames=5)}

    def test_valid(self):
        r = verify_source(self.path, self.metadata)
        self.assertTrue(r['source_video_verified'], r)
        self.assertEqual(r['decoded_frames'], 5)
        self.assertFalse(r['production_execution_authorized'])
        self.assertFalse(r['source_identity_verified'])

    def test_missing(self):
        self.assertFalse(verify_source(self.path.with_name('missing.avi'), self.metadata)['source_video_verified'])

    def test_corrupt(self):
        self.path.write_bytes(b'not a video')
        self.assertFalse(verify_source(self.path, self.metadata)['source_video_verified'])

    def test_dimensions(self):
        self.metadata['video_info']['width'] = 32
        self.assertFalse(verify_source(self.path, self.metadata)['source_video_verified'])

    def test_fps(self):
        self.metadata['video_info']['fps'] = 30
        self.assertFalse(verify_source(self.path, self.metadata)['source_video_verified'])

    def test_frame_count(self):
        for count in (4, 6):
            self.metadata['video_info']['total_frames'] = count
            self.assertFalse(verify_source(self.path, self.metadata)['source_video_verified'])

    def test_invalid_metadata(self):
        self.assertFalse(verify_source(self.path, {})['source_video_verified'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='input/test2.mp4')
    parser.add_argument('--metadata', default='output/semantic_metadata/unified_scene_metadata.json')
    parser.add_argument('--output', default='output/source_video_verification.json')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=['source_video_verifier'], verbosity=2)
        return
    try:
        metadata = json.loads(Path(args.metadata).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        parser.error(f'Cannot load metadata: {exc}')
    result = verify_source(args.source, metadata)
    output = Path(args.output)
    if output.resolve() in {Path(args.source).resolve(), Path(args.metadata).resolve()}:
        parser.error('Output must not overwrite source or metadata')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print({k: result[k] for k in ('source_video_verified', 'decoded_frames', 'invalid_frames', 'total_checks', 'passed_checks', 'production_execution_authorized')})
    print('Report:', output)


if __name__ == '__main__':
    main()
