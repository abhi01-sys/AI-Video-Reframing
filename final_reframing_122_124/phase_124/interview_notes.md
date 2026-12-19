# Revision and interview notes

## Architecture
Video probe and hash → YOLO/ByteTrack or imported scene trajectories → source-bound track cache → scene-level subject ranking → crop feasibility → constrained EMA → mixed or scene-hold fallback policy → render → packet/timeline verification → reports.

## Formal definitions

**Bounding-box coverage:** Ratio of area shared by a reference subject box and source viewport to total reference box area. It is not mask recall, detector accuracy or semantic subject correctness.

**Constrained EMA:** Exponential moving average trajectory proposed for each frame and projected to the feasible crop coordinate intervals. The geometry constraint takes precedence over the smooth proposal.

**Ablation study:** Controlled experiment in which one component or policy is changed while the other evidence and settings remain fixed. All variants use the same detector cache.

**Scene-hold fallback:** When authorized, choose full-source fit for the entire scene if any crop interval would be unresolved; this prevents layout-mode switches inside that scene, at possible cost of subject prominence.

**Provenance:** Evidence linking input files, model configuration, frame timelines and output artifacts through their hashes and recorded parameters. Source identity cannot be retroactively proven for previously unbound metadata.

## Interview Q&A

1. Why not crop the biggest detected person on every frame?
   - Track switching and camera jumps increase. Scene-level priority and identity persistence reduce these; actual semantic intent still requires independent evaluation.

2. Why use a shared detector cache?
   - It removes repeated inference and holds object observations fixed for ablations. It does not prove full online pipeline latency improvement.

3. How does the crop constraint work?
   - Compute required intersection area from the subject bbox and policy threshold. Determine feasible integer x/y intervals using available overlap, then project the EMA viewport into those intervals.

4. Why not score all fallback frames as superior?
   - Full-source foreground can geometrically include a reference bbox but make it tiny. Report subject occupancy, fit/crop fractions and visual quality separately.

5. Why exclude scene cuts in motion metrics?
   - Cut-induced camera position changes are not within-shot jitter. Layout transitions are also separate.

6. Why can mean coverage improve while most frames are slightly worse?
   - Reducing a few severe failures can dominate the mean. Report median, paired differences, per-scene results and sample counts.

7. How do you protect the audio?
   - Stream-copy original audio, compare the source/output compressed packet hashes and timestamps, and verify output audio decodes.

8. Why isn't this paper ready yet?
   - Multi-video results require local execution; proxy references are not independently annotated; no perceptual review or sufficient related-work citations are established; the original semantic stack and new controlled replay differ.

9. Time complexity?
   - Tracking dominates and runs once per clip for cached ablations. With N frames and D detections, deterministic replay is O(N+D) per variant, and per-frame rendering scales with decoded/output pixels. Track cache and plans store O(N+D) metadata, while media output streams.

10. What are your known limitations?
    - CPU inference speed, CFR/square-pixel restriction, heuristic scene cuts and subject ranking, fallback prominence and layout-quality tradeoffs, incomplete source provenance for imported old metadata.
