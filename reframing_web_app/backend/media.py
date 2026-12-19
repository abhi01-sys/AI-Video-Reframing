"""121.3.1.3.5.6: Verify frame count, dimensions, timing, stream-copy and source integrity."""
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from .policy_geometry_validator import require

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def run(args):
    proc=subprocess.run([str(x) for x in args],capture_output=True,check=False,timeout=180)
    if proc.returncode:
        raise RuntimeError(f"{Path(str(args[0])).name}: {proc.stderr.decode(errors='replace')[-2500:]}")
    return proc.stdout

def probe(path, *args):
    return json.loads(run(["ffprobe","-v","error",*args,"-of","json",path]))

def inspect_video(path):
    info=probe(path,"-show_streams","-show_format")
    videos=[s for s in info["streams"] if s["codec_type"]=="video"]
    require(len(videos)==1,"Expected exactly one video stream")
    v=videos[0]; fps=Fraction(v["avg_frame_rate"]); tb=Fraction(v["time_base"])
    require(fps>0 and tb>0,"Invalid video timing")
    require(v.get("sample_aspect_ratio","1:1") in ("1:1","N/A"),"Non-square video pixels unsupported")
    require(not any(float(s.get("rotation",0))!=0 for s in v.get("side_data_list",[]))
            and float(v.get("tags",{}).get("rotate",0))==0,"Rotated source unsupported")
    raw=probe(path,"-select_streams","v:0","-show_frames","-show_entries",
              "frame=best_effort_timestamp")["frames"]
    pts=[int(f["best_effort_timestamp"])*tb for f in raw]
    require(bool(pts) and abs(pts[0])<=tb,"Video must start at zero")
    require(all(abs(t-pts[0]-Fraction(i,1)/fps)<=tb for i,t in enumerate(pts)),
            "Variable or discontinuous frame timing unsupported")
    duration=Fraction(v["duration_ts"])*tb if "duration_ts" in v else Fraction(v["duration"])
    require(abs(duration-Fraction(len(pts),1)/fps)<=max(tb,1/fps),"Unexpected video duration")
    return dict(width=int(v["width"]),height=int(v["height"]),fps=fps,frames=len(pts),
                time_base=tb,duration=duration,codec=v["codec_name"],audio=[s for s in info["streams"] if s["codec_type"]=="audio"])

def packet_groups(path, selector):
    d=probe(path,"-select_streams",selector,"-show_streams","-show_packets","-show_data_hash","sha256",
            "-show_entries","stream=index,time_base,codec_name,codec_type,sample_rate,channels:packet=stream_index,pts,dts,duration,size,data_hash")
    groups=[]
    for s in d.get("streams",[]):
        packets=[p for p in d.get("packets",[]) if p["stream_index"]==s["index"]]
        require(packets and all("data_hash" in p for p in packets),"Missing stream packet evidence")
        groups.append((s,packets))
    return groups

def compare_packets(original, copied, selector):
    left,right=packet_groups(original,selector),packet_groups(copied,selector)
    require(len(left)==len(right),"Stream count changed")
    records=[]
    for (s,a),(t,b) in zip(left,right):
        for k in ("codec_name","sample_rate","channels"):
            require(s.get(k)==t.get(k),f"Stream {k} changed")
        require(len(a)==len(b),"Packet count changed")
        ta,tb=Fraction(s["time_base"]),Fraction(t["time_base"])
        tolerance=max(ta,tb)
        for p,q in zip(a,b):
            require(p["data_hash"]==q["data_hash"] and p["size"]==q["size"],"Stream packet payload changed")
            for k in ("pts","dts","duration"):
                require((k in p)==(k in q),f"Packet {k} missing")
                if k in p: require(abs(int(p[k])*ta-int(q[k])*tb)<=tolerance,f"Packet {k} changed")
        records.append(dict(codec=s["codec_name"],packets=len(a),payload_sha256_match=True,
                            timing_match=True,sample_rate=s.get("sample_rate"),channels=s.get("channels")))
    return records

def verify_output(source,silent,final,source_info,expected_source_hash,output_size):
    require(sha256(source)==expected_source_hash,"Source content changed")
    v=inspect_video(silent); f=inspect_video(final)
    for i in (v,f):
        require((i["width"],i["height"])==tuple(output_size),"Output dimensions mismatch")
        require(i["fps"]==source_info["fps"] and i["frames"]==source_info["frames"],"Output FPS/frame count mismatch")
        require(abs(i["duration"]-source_info["duration"])<=max(i["time_base"],source_info["time_base"]),
                "Output duration differs from source video")
    require(not v["audio"],"Silent intermediate has audio")
    audio=compare_packets(source,final,"a")
    video=compare_packets(silent,final,"v:0")
    require(len(audio)==len(source_info["audio"])==len(f["audio"]) and len(video)==1,
            "Unexpected final stream count")
    # Verify decodability of all final audio streams as well as the packet hashes.
    if audio:
        run(["ffmpeg","-nostdin","-v","error","-xerror","-i",final,"-map","0:a","-vn","-f","null","-"])
    require(sha256(source)==expected_source_hash,"Source content changed during verification")
    return dict(phase="121.3.1.3.5.6",output_video_verified=True,
                source_preserved=True,frames_verified=f["frames"],fps=float(f["fps"]),
                width=f["width"],height=f["height"],duration_seconds=float(f["duration"]),
                video_codec=f["codec"],video_content_unchanged_by_mux=True,
                audio_status="preserved" if audio else "no_source_audio",
                audio_present=bool(audio),audio_preserved=bool(audio) if source_info["audio"] else None,
                stream_timing_verified=True,audio_streams=audio,video_stream=video[0],
                source_sha256=expected_source_hash,output_sha256=sha256(final),
                production_execution_authorized=False,rendering_verified=False)
