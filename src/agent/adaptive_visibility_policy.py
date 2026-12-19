"""Isolated experimental eligibility policy; does not authorize rendering."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class VisibilityPolicy:
    threshold: float = 1.0
    allow_partial: bool = False
    allow_fallback: bool = False
    min_run: int = 15

    def __post_init__(self):
        if not isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError('threshold must be in (0, 1]')
        if type(self.allow_partial) is not bool or type(self.allow_fallback) is not bool:
            raise ValueError('authorization must be boolean')
        if self.threshold < 1 and not self.allow_partial:
            raise ValueError('partial cropping requires explicit authorization')
        if type(self.min_run) is not int or self.min_run < 1:
            raise ValueError('min_run must be a positive integer')

def maximum_visibility(width, height, crop_width, crop_height):
    if any(not isfinite(v) or v <= 0 for v in (width,height,crop_width,crop_height)):
        raise ValueError('dimensions must be finite and positive')
    return min(1, crop_width/width)*min(1,crop_height/height)

def evaluate_scene(visibility, policy=VisibilityPolicy()):
    """One scene, consecutive frames, fractions or None for missing geometry."""
    values = list(visibility)
    for v in values:
        if v is not None and (not isfinite(v) or not 0 <= v <= 1):
            raise ValueError('invalid visibility')
    eligible = [v is not None and v >= policy.threshold for v in values]
    retained = [False]*len(values)
    i = 0
    while i < len(values):
        if not eligible[i]:
            i += 1
            continue
        j = i+1
        while j < len(values) and eligible[j]:
            j += 1
        if j-i >= policy.min_run:
            retained[i:j] = [True]*(j-i)
        i = j
    return [{'visibility_upper_bound':v,'eligible':e,'retained':r,
             'decision':'crop_candidate' if r else ('fallback_candidate' if policy.allow_fallback else 'abstain'),
             'reason':'retained' if r else ('missing_geometry' if v is None else ('short_interval' if e else 'below_threshold'))}
            for v,e,r in zip(values,eligible,retained)]

def self_test():
    import unittest
    class Tests(unittest.TestCase):
        def test_strict(self):
            self.assertEqual(evaluate_scene([.99]*15)[0]['decision'],'abstain')
        def test_authorization(self):
            with self.assertRaises(ValueError): VisibilityPolicy(.85)
        def test_partial(self):
            self.assertTrue(all(r['retained'] for r in evaluate_scene([.85]*15,VisibilityPolicy(.85,True))))
        def test_short(self):
            self.assertFalse(any(r['retained'] for r in evaluate_scene([1]*14)))
        def test_missing(self):
            self.assertFalse(any(r['retained'] for r in evaluate_scene([1]*8+[None]+[1]*8)))
        def test_fallback(self):
            self.assertEqual(evaluate_scene([None],VisibilityPolicy(allow_fallback=True))[0]['decision'],'fallback_candidate')
        def test_geometry(self):
            self.assertAlmostEqual(maximum_visibility(971,1000,639,1136),639/971)
        def test_invalid(self):
            with self.assertRaises(ValueError): evaluate_scene([float('nan')])
            with self.assertRaises(ValueError): maximum_visibility(0,1,1,1)
        def test_empty(self): self.assertEqual(evaluate_scene([]),[])
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return result.wasSuccessful()

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true',required=True)
    parser.parse_args()
    raise SystemExit(0 if self_test() else 1)
