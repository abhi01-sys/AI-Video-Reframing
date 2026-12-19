# Technical notes, design decisions and roadmap

## Problem statement

Convert a source video to a requested aspect ratio while retaining the desired subject, natural camera motion, timing and audio. Resizing a wide video to portrait distorts the image. Fitting a landscape video onto a blurred portrait canvas preserves context but is not a true subject-following crop.

## Architecture and modules

| Module | Responsibility |
|---|---|
| app.py / static/ | Local FastAPI job management; prompt and interactive scene review UI |
| tracking_cache.py | Media identity binding, scene heuristic and one-pass YOLO/ByteTrack inference |
| semantic_selection.py | Scene-local evidence scoring for configured visual targets |
| instruction_parser.py | Supported-clause grammar, validation and conflict detection |
| planning.py | Scene-primary ranking, constrained viewport placement and baseline replay |
| crop_first.py | Crop-only trajectory with bounded same-scene gaps |
| review_selection.py | Explicit track segments, manual XYXY keyframes and evidence-aware interpolation |
| advanced_layouts.py | Layout planners and validator routing |
| formats.py / policy_geometry_validator.py | Exact aspect ratio, geometry and bbox visibility |
| rendering.py / media.py | Actual frame rendering, FFmpeg encode/mux, media and source verification |

### Design choices

- **Frame geometry:** source-space integer XYXY boxes and viewports. Use the largest exact-ratio crop fitting the source bounds; resize the crop rather than distort the whole source.
- **Scene scope:** frame-thumbnail difference heuristic identifies potential cuts and camera smoothing is reset at scene boundaries. IDs are not treated as persistent identity across independent shots.
- **Selection:** main target ranking uses track evidence, optional semantic scoring uses bounded samples, and guided mode uses explicit confirmations. There is no biometric identity database or inferred cross-scene identity.
- **Recovery:** interpolate between known manual/detected boxes, or hold nearest geometry at scene edges. Maximum missing run = min(15, max(1, floor(FPS × 0.5))). Never interpolate across a scene cut. Longer gaps require another reference rather than silent fallback.
- **Temporal smoothing:** exponential moving average controls responsiveness. Crop position is constrained to feasible visibility intervals. Crop-first may reduce relaxed coverage when the requested threshold is geometrically impossible; strict full coverage can block.
- **Evidence:** actual detections, manual references and estimated geometry are separately labeled and counted.
- **Media verification:** FFprobe checks dimensions, duration, frame count and timing; FFmpeg output audio packet hashes and timing are compared to the source. Encoding success is not visual-quality certification.

Coverage = area(reference box intersect viewport) / area(reference box). Bounding-box geometry is a proxy for the retained person. It is affected by imperfect boxes, occlusion and fit layouts and must be interpreted with crop share and occupancy.

## Limitations and future improvements

| Current limitation | Future work | Evaluation |
|---|---|---|
| Frame-difference cut detection | Better shot boundaries and manual scene edits | Cut precision/recall on independent labels |
| Fragmented or swapped local IDs | Partial-person detection, temporal evidence, corrective references | Human-labeled selection error and continuity |
| Wardrobe change | Better non-biometric visual descriptors and explicit references | Per-scene target selection |
| Completely absent target | Explicit user-selected absent-target policy | Transparent absent-target state; no silent substitution |
| Long detection gaps | Motion-aware recovery with quality gates | Recovery error and abstention |
| Narrow portrait composition | Composition-aware zoom and crop controls | True-crop share, coverage and human review |
| CPU latency | Profiling, compatible optimized runtimes and caching | Matched-hardware, matched-scope throughput |
| Limited real-world evaluation | Diverse authorized annotated dataset | Reproducible evidence and failure analysis |
| Local-only prototype | Auth, isolated workers, queueing, quotas, HTTPS, monitoring, licensing review | Security/load test acceptance |

## Interview revision notes

**Q: Why YOLO and ByteTrack?**  
YOLO produces person bounding boxes; ByteTrack links observations into temporal tracks. A detector alone does not maintain associations through time.

**Q: What does CLIP contribute?**  
It compares sampled visual crops to supported text descriptions. Similarity scores are not calibrated identity probabilities, and changing clothes can defeat matching.

**Q: Why constrain camera smoothing?**  
Unconstrained smoothing can lag behind the subject or place the viewport outside the image. Constrained smoothing respects feasible visibility and source bounds.

**Q: What is an ablation study?**  
A controlled comparison in which a component or policy changes while other inputs and conditions are fixed. The historical replay uses a shared detection cache.

**Q: Why does 100% coverage not prove better portrait composition?**  
Full-source fit can retain a complete bbox while making the subject small and producing no true crop. Coverage must be accompanied by layout fractions and occupancy.

**Q: Why add human-guided scene review?**  
A semantic selector can fail when a track is fragmented or clothing changes. Frame references communicate the desired person explicitly and provide geometry for bounded short-gap interpolation.

**Q: Is the application production-ready?**  
No. It is a local CPU research prototype. Its upload/job limits are not a complete multi-user security architecture, and real-video visual quality needs more evaluation.

## Data and privacy

Use authorized inputs. Do not publish private clips, personal tracking data, arbitrary face data, downloaded weights or credentials. This portfolio includes only original synthetic media and anonymized historical benchmark aggregates.
