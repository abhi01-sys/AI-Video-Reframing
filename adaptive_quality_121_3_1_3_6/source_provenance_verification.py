"""121.3.1.3.6.5: Verify available hashes and media without retroactive provenance claims."""
from pathlib import Path
from policy_geometry_validator import require
from output_audio_verifier import sha256, inspect_video, compare_packets
from fractions import Fraction

def verify_report_links(audit, baseline_summary, paths, plan):
    hashes={k:sha256(v) for k,v in paths.items()}
    require(audit["phase"]=="121.3.1.3.5.5" and audit["diagnostic_execution_passed"] is True
            and audit["diagnostic_rendering_verified"] is True and audit["production_execution_authorized"] is False,
            "Invalid adaptive diagnostic report")
    require(audit["upstream_report_sha256"]=={k:hashes[k] for k in ("integration","viewport","trajectory")},
            "Adaptive upstream hash mismatch")
    require(audit["policy"]==plan["policy"] and audit["alpha"]==plan["alpha"] and audit["threshold"]==plan["threshold"],
            "Policy/smoothing configuration differs from diagnostic")
    require(audit["frames_written"]==plan["total_frames"] and audit["dropped_frames"]==0
            and audit["decision_counts"]==plan["decision_counts"] and audit["segments"]==plan["segments"],
            "Diagnostic timeline differs from reconstructed plan")
    av=audit["output_audio_verification"]
    require(av["phase"]=="121.3.1.3.5.6" and av["output_video_verified"] is True and av["source_preserved"] is True
            and av["frames_verified"]==plan["total_frames"] and
            [av["width"],av["height"]]==plan["output_size"] and av["stream_timing_verified"] is True
            and av["video_content_unchanged_by_mux"] is True and
            (av["audio_status"]=="no_source_audio" or av["audio_preserved"] is True),
            "Invalid prior output/audio verification")
    require(audit["source_hash_matches_expected"] is True and baseline_summary["source_sha256"]==av["source_sha256"],
            "Different reported sources for baseline and adaptive")
    return dict(phase="121.3.1.3.6.5",input_sha256=hashes,
                diagnostic_upstream_hashes_match=True,reported_source_sha256=av["source_sha256"],
                expected_adaptive_output_sha256=av["output_sha256"],
                baseline_log_associated_by_report_consistency=True,
                original_baseline_log_hash_embedded_in_summary=False,
                original_geometry_source_hash_embedded=False,
                source_identity_verified=False,baseline_output_link_verified=False,
                media_files_checked=False)

def verify_media(source,adaptive,baseline,plan,audit,report_links):
    """Do not infer upstream provenance even when all current media hashes are confirmed."""
    s,a,b=(Path(x) for x in (source,adaptive,baseline))
    require(len({x.resolve() for x in (s,a,b)})==3,"Media inputs must be distinct")
    sh,ah,bh=(sha256(x) for x in (s,a,b))
    require(sh==report_links["reported_source_sha256"],"Source video hash mismatch")
    require(ah==report_links["expected_adaptive_output_sha256"],"Adaptive output hash mismatch")
    sm,am,bm=(inspect_video(x) for x in (s,a,b))
    expected_fps=Fraction(str(audit["output_audio_verification"]["fps"]))
    for m,size in ((sm,plan["source_size"]),(am,plan["output_size"]),(bm,plan["output_size"])):
        require(m["frames"]==plan["total_frames"] and [m["width"],m["height"]]==size and m["fps"]==expected_fps,
                "Media dimensions, frame count or FPS mismatch")
        require(abs(m["duration"]-sm["duration"])<=max(m["time_base"],sm["time_base"]),
                "Media duration mismatch")
    audio=compare_packets(s,a,"a")
    require(len(audio)==len(sm["audio"])==len(am["audio"]),"Adaptive audio stream count mismatch")
    return dict(report_links,media_files_checked=True,actual_source_sha256=sh,
                actual_adaptive_output_sha256=ah,actual_baseline_output_sha256=bh,
                actual_source_hash_matches_report=True,actual_adaptive_hash_matches_report=True,
                baseline_output_format_timeline_verified=True,
                media_frame_count=sm["frames"],media_fps=float(sm["fps"]),
                adaptive_audio_packet_records=audio,adaptive_audio_payload_timing_verified=True)

def verify_unchanged(source,adaptive,baseline,provenance):
    for p,k in ((source,"actual_source_sha256"),(adaptive,"actual_adaptive_output_sha256"),(baseline,"actual_baseline_output_sha256")):
        require(sha256(p)==provenance[k],"Media changed during evaluation")
