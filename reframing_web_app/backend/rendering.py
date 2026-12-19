"""Streaming diagnostic renderer, atomic output publication and verified audio copy."""
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from threading import Timer,Event
from PIL import Image
from .adaptive_frame_renderer import fit_with_blur
from .media import run,sha256,inspect_video,verify_output
from .policy_geometry_validator import require
from .advanced_layouts import validate_any_plan
from .background_effects import full_fit_black, foreground_blur, LocalSAM
from .formats import DEFAULT_OUTPUT_SIZE, validate_output_size

OUT=DEFAULT_OUTPUT_SIZE

def read_exact(pipe,n):
    data=bytearray()
    while len(data)<n:
        chunk=pipe.read(n-len(data))
        if not chunk: break
        data.extend(chunk)
    return bytes(data)

def image_render(image,job,output_size=OUT,effect="none",segmenter=None):
    output_size=validate_output_size(output_size)
    if effect!="none":
        image=foreground_blur(image,job.get("subject_boxes") or [job.get("bbox")],effect,segmenter)
    if job["layout"] in ("single_subject","group_crop"):
        return image.crop(tuple(job["viewport"])).resize(output_size,Image.Resampling.BILINEAR)
    if job["layout"]=="fit_with_blur": return fit_with_blur(image,output_size)
    if job["layout"]=="fit_with_black":return full_fit_black(image,output_size)
    if job["layout"]=="split_screen":
        canvas=Image.new("RGB",output_size)
        x=y=0
        for tile in job["tiles"]:
            target=tuple(tile["size"]);canvas.paste(image.crop(tuple(tile["viewport"])).resize(target,Image.Resampling.BILINEAR),(x,y))
            if output_size[0]>=output_size[1]:x+=target[0]
            else:y+=target[1]
        return canvas
    raise ValueError("Abstention cannot render")

def render_movie(source,cache,plan,output,sam_model=None):
    source=Path(source).resolve();output=Path(output).resolve()
    require(output.suffix.lower()==".mp4" and output!=source and not output.exists(),"New MP4 output required")
    counts=validate_any_plan(cache,plan)
    output_size=validate_output_size(plan.get("output_size",OUT))
    require(not counts.get("abstain"),"Abstentions block full-video rendering")
    require(sha256(source)==cache["source_sha256"],"Source SHA256 mismatch")
    info=inspect_video(source); w,h=cache["width"],cache["height"]
    require((info["width"],info["height"],info["frames"],str(info["fps"]))==(w,h,cache["total_frames"],cache["fps"]),
            "Source timeline mismatch")
    effect=plan.get("effect","none")
    segmenter=LocalSAM(sam_model) if effect=="sam_blur" else None
    output.parent.mkdir(parents=True,exist_ok=True); start=perf_counter()
    with TemporaryDirectory(dir=output.parent) as name:
        tmp=Path(name);silent=tmp/"silent.mp4";final=tmp/"final.mp4"
        decode=["ffmpeg","-nostdin","-v","error","-xerror","-noautorotate","-i",str(source),
                "-map","0:v:0","-an","-sn","-dn","-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
        encode=["ffmpeg","-nostdin","-v","error","-xerror","-f","rawvideo","-pix_fmt","rgb24",
                "-video_size",f"{output_size[0]}x{output_size[1]}","-framerate",cache["fps"],"-i","pipe:0","-an","-c:v","libx264",
                "-preset","fast","-crf","18","-pix_fmt","yuv420p","-threads","2","-movflags","+faststart",str(silent)]
        with (tmp/"decode.log").open("w+b") as dl,(tmp/"encode.log").open("w+b") as el:
            dec=enc=None;watchdog=None;timed_out=Event()
            def stop_render():
                timed_out.set()
                for proc in (dec,enc):
                    if proc is not None and proc.poll() is None:
                        try:proc.kill()
                        except OSError:pass
            try:
                dec=subprocess.Popen(decode,stdout=subprocess.PIPE,stderr=dl)
                enc=subprocess.Popen(encode,stdin=subprocess.PIPE,stderr=el)
                watchdog=Timer(1800 if effect=="sam_blur" else 600,stop_render);watchdog.daemon=True;watchdog.start()
                for job in plan["frames"]:
                    raw=read_exact(dec.stdout,w*h*3)
                    require(len(raw)==w*h*3,"Unexpected end of source")
                    out=image_render(Image.frombytes("RGB",(w,h),raw),job,output_size,effect,segmenter)
                    require(out.mode=="RGB" and out.size==output_size,"Renderer returned unexpected geometry")
                    enc.stdin.write(out.tobytes())
                    if (job["frame_id"]+1)%60==0: print(f"Rendering {output.name}: {job['frame_id']+1}/{cache['total_frames']}",flush=True)
                require(not dec.stdout.read(1),"Extra decoded frames")
                enc.stdin.close(); dec.stdout.close()
                require(dec.wait()==0 and enc.wait()==0 and not timed_out.is_set(),"FFmpeg decode/encode failed or timed out")
            except Exception as exc:
                for p in (dec,enc):
                    if p is not None and p.poll() is None: p.kill()
                for p in (dec,enc):
                    if p is not None:
                        for stream in (p.stdin,p.stdout):
                            if stream:
                                try: stream.close()
                                except (OSError,ValueError): pass
                        p.wait()
                dl.seek(0);el.seek(0)
                raise RuntimeError(f"{exc}: {(dl.read()+el.read()).decode(errors='replace')[-1500:]}") from exc
            finally:
                if watchdog is not None:watchdog.cancel()
        run(["ffmpeg","-nostdin","-v","error","-xerror","-i",silent,"-i",source,
             "-map","0:v:0","-map","1:a?","-c","copy","-map_metadata","-1",
             "-avoid_negative_ts","disabled","-movflags","+faststart",final])
        verified=verify_output(source,silent,final,info,cache["source_sha256"],output_size)
        require(not output.exists(),"Output appeared during rendering")
        if os.name=="nt": final.rename(output)
        else: os.link(final,output)
    return dict(diagnostic_execution_passed=True,render_seconds=perf_counter()-start,
                layout_counts=counts,output=str(output),media_verification=verified,
                production_execution_authorized=False,visual_quality_verified=False)
