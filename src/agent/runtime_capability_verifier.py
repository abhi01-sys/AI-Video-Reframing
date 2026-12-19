"""118.4.5: fresh diagnostic capability probe, never production authority."""
import argparse
import subprocess
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from .renderer_capability_registry import RendererCapabilityRegistry
from .scene_video_writer import write_scene
from .scene_audio_muxer import mux
from .source_video_verifier import fingerprint


def verify(source, report, metadata, scene_id, *, propagate_timeout=False):
    started = perf_counter()
    source = Path(source)
    registry = RendererCapabilityRegistry()
    result = dict(phase='118.4.5', scene_id=scene_id,
                  inventory=registry.to_dict()['inventory'],
                  verified_configurations=[], diagnostic_checks=[],
                  validator_capabilities=registry.validator_capabilities(),
                  capability_probe_passed=False, production_execution_authorized=False,
                  rendering_verified=False, source_identity_verified=False)
    def require(name, condition):
        result['diagnostic_checks'].append(dict(check=name, passed=condition is True))
        if condition is not True:
            raise ValueError(name)
    try:
        rows = [r for r in report['scenes'] if r['scene_id']==scene_id]
        require('unique_planned_scene', len(rows)==1 and rows[0]['stage']=='planned')
        plan = rows[0]['result']['artifacts']['recovery']['plan']
        config = {k:plan[v] for k,v in [('layout','layout'),('effect','background_effect'),('ratio','aspect_ratio')]}
        require('known_configuration', all(registry.status(k,v)=='unverified' for k,v in config.items()))
        require('supported_probe_scope', (config['layout'],config['effect']) in [('fit_with_blur','blur'),('single_subject','none')])
        with TemporaryDirectory() as tmp:
            silent, final = Path(tmp)/'silent.mp4', Path(tmp)/'audio.mp4'
            writer = write_scene(source, report, metadata, scene_id, silent)
            result['writer_evidence'] = writer
            require('writer_verified', writer['output_video_verified'] is True and writer['frames_written']==writer['decoded_output_frames'] and writer['invalid_output_frames']==0)
            audio = mux(source, silent, writer, final)
            result['audio_evidence'] = audio
            require('audio_verified', all(audio[k] is True for k in ('audio_preserved','stream_timing_verified','video_content_unchanged')))
            require('frame_count_preserved', audio['decoded_video_frames']==writer['frames_written'])
            require('source_fingerprint_chain', fingerprint(source)==writer['source_sha256']==audio['source_sha256'])
            require('output_fingerprint_chain', fingerprint(silent)==writer['output_sha256']==audio['rendered_input_sha256'] and fingerprint(final)==audio['output_sha256'])
            require('diagnostic_only', all(r[k] is False for r in (writer,audio) for k in ('production_execution_authorized','rendering_verified','source_identity_verified')))
        result['verified_configurations'].append(dict(**config, scene_id=scene_id, source_sha256=writer['source_sha256'], width=writer['width'], height=writer['height'], fps=writer['fps'], frames=writer['frames_written'], status='diagnostic_verified'))
        result['capability_probe_passed']=True
    except Exception as exc:
        if propagate_timeout is True and isinstance(exc, subprocess.TimeoutExpired):
            raise
        result['error']=f'{type(exc).__name__}: {exc}'
    result['processing_seconds']=perf_counter()-started
    return result


class Tests(unittest.TestCase):
    def test_missing_scene(self):
        r=verify('missing.mp4', {'scenes':[]}, {}, 2)
        self.assertFalse(r['capability_probe_passed'])
        self.assertEqual(r['verified_configurations'],[])
    def test_abstained(self):
        r=verify('missing.mp4', {'scenes':[{'scene_id':2,'stage':'abstained'}]}, {}, 2)
        self.assertFalse(r['capability_probe_passed'])
        self.assertFalse(r['production_execution_authorized'])
    def test_invalid_report(self):
        r=verify('missing.mp4', {}, {}, 2)
        self.assertFalse(r['capability_probe_passed'])
        self.assertFalse(r['validator_capabilities']['renderer_verified'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--source',default='input/test2.mp4')
    p.add_argument('--report',default='output/intent_reuse_result.json')
    p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json')
    p.add_argument('--scene',type=int,default=2)
    p.add_argument('--output',default='output/runtime_capability_verification.json')
    a=p.parse_args()
    if a.self_test:
        unittest.main(argv=['capability'],verbosity=2); return
    dest=Path(a.output)
    if dest.resolve() in {Path(x).resolve() for x in (a.source,a.report,a.metadata)}:
        raise ValueError('Output conflicts with input')
    r=verify(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),json.loads(Path(a.metadata).read_text(encoding='utf-8')),a.scene)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in r.items() if k not in ('inventory','writer_evidence','audio_evidence')})
    if not r['capability_probe_passed']: raise SystemExit(1)

if __name__=='__main__': main()
