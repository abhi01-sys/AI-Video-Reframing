"""121.3.1.3.5.5: Render complete opt-in diagnostic video and verify before publishing."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image
from adaptive_frame_renderer import render_frame
from mixed_layout_trajectory import add_inputs, plan_from_args
from policy_geometry_validator import authorize, require, validate_frame
from output_audio_verifier import sha256, inspect_video, verify_output, run

def read_exact(pipe,n):
    data=bytearray()
    while len(data)<n:
        chunk=pipe.read(n-len(data))
        if not chunk: break
        data.extend(chunk)
    return bytes(data)

def render_silent(source,silent,plan,policy,info,tmp):
    w,h=plan["source_size"]; ow,oh=plan["output_size"]; fps=str(info["fps"])
    decode=["ffmpeg","-nostdin","-v","error","-xerror","-noautorotate","-i",str(source),
            "-map","0:v:0","-an","-sn","-dn","-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    encode=["ffmpeg","-nostdin","-v","error","-xerror","-f","rawvideo","-pix_fmt","rgb24",
            "-video_size",f"{ow}x{oh}","-framerate",fps,"-i","pipe:0","-an",
            "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
            "-threads","2","-movflags","+faststart",str(silent)]
    # File-backed stderr avoids a pipe deadlock in long videos.
    with (tmp/"decode.log").open("w+b") as dl, (tmp/"encode.log").open("w+b") as el:
        dec=enc=None; frames=0; render_seconds=0.0
        try:
            dec=subprocess.Popen(decode,stdout=subprocess.PIPE,stderr=dl)
            enc=subprocess.Popen(encode,stdin=subprocess.PIPE,stderr=el)
            for job in plan["frames"]:
                data=read_exact(dec.stdout,w*h*3)
                require(len(data)==w*h*3,f"Source ended at frame {frames}")
                start=perf_counter()
                out=render_frame(Image.frombytes("RGB",(w,h),data),job,policy,(w,h),(ow,oh))
                render_seconds+=perf_counter()-start
                enc.stdin.write(out.tobytes()); frames+=1
                if frames%30==0: print(f"Rendered {frames}/{plan['total_frames']} frames",flush=True)
            require(not dec.stdout.read(1),"Source contains extra decoded frames")
            enc.stdin.close(); dec.stdout.close()
            require(dec.wait()==0 and enc.wait()==0,"FFmpeg decode/encode failed")
        except Exception as exc:
            for process in (dec,enc):
                if process is not None and process.poll() is None:
                    process.kill()
            for process in (dec,enc):
                if process is not None:
                    if process.stdout: process.stdout.close()
                    if process.stdin:
                        try: process.stdin.close()
                        except (OSError, ValueError): pass
                    process.wait()
            dl.seek(0); el.seek(0)
            detail=(dl.read()+el.read()).decode(errors="replace")[-2000:]
            raise RuntimeError(f"{exc}: {detail}") from exc
    return frames,render_seconds

def execute(source,output,plan,policy,expected_sha256):
    start=perf_counter()
    source,output=Path(source).resolve(),Path(output).resolve()
    require(source.is_file() and output.suffix.lower()==".mp4" and
            source!=output and not output.exists(),"New separate MP4 destination required")
    require(re.fullmatch(r"[0-9a-fA-F]{64}",expected_sha256 or "") is not None,
            "Independent expected source SHA256 required")
    expected_sha256=expected_sha256.lower()
    require(plan["policy"]==policy.name and plan["threshold"]==policy.threshold and
            plan["production_execution_authorized"] is False and plan["complete_renderable"] is True,
            "Timeline blocked: unresolved abstentions or policy mismatch")
    require([j["frame_id"] for j in plan["frames"]]==list(range(plan["total_frames"])),"Incomplete or unordered timeline")
    counts=dict(Counter(j["decision"] for j in plan["frames"]))
    require(counts==plan["decision_counts"] and not counts.get("abstain"),"Invalid decision totals")
    for job in plan["frames"]: validate_frame(job,plan["source_size"],policy,plan["output_size"])
    require(sha256(source)==expected_sha256,"Source hash mismatch")
    info=inspect_video(source)
    require((info["width"],info["height"])==tuple(plan["source_size"]) and info["frames"]==plan["total_frames"],
            "Source video does not match diagnostic timeline")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp=Path(folder); silent=tmp/"silent.mp4"; final=tmp/"final.mp4"
        frames,seconds=render_silent(source,silent,plan,policy,info,tmp)
        require(frames==info["frames"],"Render frame count mismatch")
        run(["ffmpeg","-nostdin","-v","error","-xerror","-i",silent,"-i",source,
             "-map","0:v:0","-map","1:a?","-c","copy","-map_metadata","-1",
             "-avoid_negative_ts","disabled","-movflags","+faststart",final])
        audit=verify_output(source,silent,final,info,expected_sha256,plan["output_size"])
        require(not output.exists(),"Output destination appeared during execution")
        # Atomic same-volume publication without clobbering an existing path.
        if os.name=="nt":
            final.rename(output)  # Windows rename refuses to replace an existing file.
        else:
            os.link(final,output)
    return dict(phase="121.3.1.3.5.5",diagnostic_execution_passed=True,
                diagnostic_rendering_verified=True,policy=policy.name,alpha=plan["alpha"],
                threshold=policy.threshold,frames_written=frames,decision_counts=counts,
                dropped_frames=0,segments=plan["segments"],render_seconds=seconds,
                elapsed_seconds=perf_counter()-start,source_hash_matches_expected=True,
                source_identity_verified=False, # Prior geometry files have no embedded source hash.
                output=str(output),output_audio_verification=audit,
                production_execution_authorized=False,rendering_verified=False)

def main():
    p=argparse.ArgumentParser(description=__doc__); add_inputs(p)
    p.add_argument("--source",required=True,type=Path); p.add_argument("--expected-sha256",required=True)
    p.add_argument("--output",required=True,type=Path); p.add_argument("--audit",required=True,type=Path)
    a=p.parse_args()
    paths=[getattr(a,k).resolve() for k in ("source","integration","viewport","trajectory","output","audit")]
    require(len(set(paths))==len(paths) and not a.audit.exists() and not a.output.exists(),
            "Use distinct input/output paths and new destinations")
    try:
        input_hashes={k:sha256(getattr(a,k)) for k in ("integration","viewport","trajectory")}
        plan=plan_from_args(a)
        require(all(sha256(getattr(a,k))==v for k,v in input_hashes.items()),"Upstream report changed during planning")
        report=execute(a.source,a.output,plan,authorize(a.policy,allow_partial=a.allow_partial,allow_fallback=a.allow_fallback),a.expected_sha256)
        report["upstream_report_sha256"]=input_hashes
        report["upstream_source_provenance"]="User-supplied linked artifacts; source hash is not embedded in upstream reports"
    except Exception as exc:
        report=dict(phase="121.3.1.3.5.5",diagnostic_execution_passed=False,
                    diagnostic_rendering_verified=False,error=f"{type(exc).__name__}: {exc}",
                    production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
    a.audit.parent.mkdir(parents=True,exist_ok=True)
    with a.audit.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!="segments"},indent=2))
    return 0 if report["diagnostic_execution_passed"] else 1
if __name__=="__main__": raise SystemExit(main())
