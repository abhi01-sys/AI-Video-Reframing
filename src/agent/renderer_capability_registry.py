"""118.2: Conservative renderer capability inventory; no execution authority."""
import unittest
from dataclasses import dataclass
from enum import Enum


class CapabilityStatus(str, Enum):
    UNVERIFIED = 'unverified'
    DEFERRED = 'deferred'


# Candidate features are not claims of implemented renderer support.
FEATURES = {
    'layout': {'single_subject': CapabilityStatus.UNVERIFIED,
               'multi_subject': CapabilityStatus.UNVERIFIED,
               'split_screen': CapabilityStatus.DEFERRED,
               'fit_with_blur': CapabilityStatus.UNVERIFIED},
    'effect': {'none': CapabilityStatus.UNVERIFIED,
               'blur': CapabilityStatus.UNVERIFIED,
               'remove': CapabilityStatus.DEFERRED},
    'ratio': dict.fromkeys(('9:16', '16:9', '1:1', '4:5'),
                           CapabilityStatus.UNVERIFIED),
}


@dataclass(frozen=True)
class RendererCapabilityRegistry:
    """Inventory only. Verification must come from future runtime probes."""

    def status(self, category, feature):
        if category not in FEATURES or feature not in FEATURES[category]:
            raise ValueError(f'Unknown capability: {category}/{feature}')
        return FEATURES[category][feature].value

    def validator_capabilities(self):
        # Exact keys consumed by ExecutionFeasibilityValidator.
        # Source and audio checks are request-specific, not static features.
        return {
            'source_video_verified': False,
            'renderer_verified': False,
            'output_writer_verified': False,
            'audio_pipeline_verified': False,
            'supported_layouts': [],
            'supported_effects': [],
        }

    def assess(self, layout, effect, ratio):
        requested = {'layout': layout, 'effect': effect, 'ratio': ratio}
        statuses = {k: self.status(k, v) for k, v in requested.items()}
        return {'requested': requested, 'statuses': statuses,
                'capabilities_verified': False,
                'reason': 'Runtime renderer verification is pending',
                'production_execution_authorized': False}

    def to_dict(self):
        return {'phase': '118.2', 'schema_version': '1.0',
                'inventory': {k: {n: s.value for n, s in v.items()}
                              for k, v in FEATURES.items()},
                'validator_capabilities': self.validator_capabilities(),
                'production_execution_authorized': False,
                'rendering_verified': False}


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = RendererCapabilityRegistry()

    def test_default_flags(self):
        caps = self.registry.validator_capabilities()
        self.assertTrue(all(v is False for k, v in caps.items()
                            if k.endswith('_verified')))

    def test_no_verified_layouts(self):
        self.assertEqual(self.registry.validator_capabilities()['supported_layouts'], [])

    def test_no_verified_effects(self):
        self.assertEqual(self.registry.validator_capabilities()['supported_effects'], [])

    def test_unknown_feature(self):
        with self.assertRaises(ValueError):
            self.registry.status('layout', 'unknown')

    def test_unknown_category(self):
        with self.assertRaises(ValueError):
            self.registry.status('unknown', 'blur')

    def test_deferred_remove(self):
        self.assertEqual(self.registry.status('effect', 'remove'), 'deferred')

    def test_assessment(self):
        result = self.registry.assess('fit_with_blur', 'blur', '9:16')
        self.assertFalse(result['capabilities_verified'])
        self.assertFalse(result['production_execution_authorized'])

    def test_isolation(self):
        caps = self.registry.validator_capabilities()
        caps['supported_layouts'].append('single_subject')
        self.assertEqual(self.registry.validator_capabilities()['supported_layouts'], [])

    def test_serialization(self):
        import json
        json.dumps(self.registry.to_dict(), allow_nan=False)

    def test_all_ratios(self):
        for ratio in ('9:16', '16:9', '1:1', '4:5'):
            self.assertEqual(self.registry.status('ratio', ratio), 'unverified')


if __name__ == '__main__':
    unittest.main(verbosity=2)
