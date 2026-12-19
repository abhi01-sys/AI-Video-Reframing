# Original synthetic demonstration

[Comparison](comparison.mp4) · [Source animation](source_animation.mp4) · [Baseline crop](baseline_crop.mp4) · [Guided crop](guided_crop.mp4)

![Frame preview showing source, baseline and guided portrait crop](comparison_preview.png)

This six-second animated clip has two fictional characters: A (target) and B (deliberately larger distractor). A changes clothes in the second scene. The actual baseline and Phase 130.2 guided planners replay the identical synthetic cache. The program supplies manual boxes in the second scene, then calls the real crop renderer and verifies media. This is **not** actual YOLO inference, identity recognition, or a representative performance benchmark.

All 144 guided frames are true portrait crops and the media report verifies source audio preservation. The baseline intentionally follows the larger distractor. Both source and audio were generated from original code, with no third-party film/music.

- source_animation.mp4: original 1024 × 576 clip.
- baseline_crop.mp4: persistent-largest-track baseline, 360 × 640.
- guided_crop.mp4: reference-guided crop, 360 × 640.
- comparison.mp4 / comparison.gif: presentation montage with source crop windows.
- demo_report.json: media checks and synthetic coverage.
- synthetic_geometry.json: synthetic cache, known reference boxes and programmatically supplied anchors; no real person data.

Reproduce from the repository root with:

```bash
python scripts/generate_portfolio_demo.py --directory output/portfolio_demo
```

This requires the Phase 130.2 app package, Pillow, FFmpeg and FFprobe, but does not require detector weights.
