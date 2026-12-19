"""Local/private FastAPI workbench for the verified geometric reframing backend."""
import asyncio
import base64
from contextlib import asynccontextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic
import json
import os
import secrets
import shutil
import subprocess
import logging
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .backend.integrated_pipeline import run_pipeline
from .backend.tracking_cache import get_cache,validate_cache,video_description,save_new
from .backend.review_selection import scene_summary,review_plan,validate_review_plan
from .backend.rendering import render_movie
from .backend.media import sha256, inspect_video
from .backend.formats import DEFAULT_OUTPUT_SIZE, PRESETS, MIN_SIDE, MAX_SIDE, MAX_PIXELS as MAX_OUTPUT_PIXELS

from .backend.local_guard import UploadGateMiddleware, security_headers
from .backend.cache_retention import prune_tracking_cache
from .backend.semantic_selection import TARGETS, CLIP_TARGETS, needs_clip
from .backend.instruction_parser import (parse_instruction, review_submission, MAX_INSTRUCTION_LENGTH, VERSION)

ROOT=Path(__file__).resolve().parent
MODEL=Path(os.environ.get("REFRAMING_MODEL_PATH",str(ROOT.parent/"yolo11n.pt"))).resolve()
CLIP_MODEL=Path(os.environ["REFRAMING_CLIP_PATH"]).resolve() if os.environ.get("REFRAMING_CLIP_PATH") else None
SAM_MODEL=Path(os.environ["REFRAMING_SAM_PATH"]).resolve() if os.environ.get("REFRAMING_SAM_PATH") else None
MAX_BYTES=80*1024*1024
MAX_DURATION=60.0
MAX_FRAMES=1800
MAX_PIXELS=4_000_000
TTL=60*60
MAX_JOBS=5
LOCK=Lock()
PREVIEW_LOCK=Lock()
JOBS={}
BUSY=False
WORK=TemporaryDirectory(prefix="reframe-web-")
BASE=Path(WORK.name)
SHARED_TRACK_CACHE=BASE/"tracking_reuse"
REUSE_TRACKS=os.environ.get("REFRAMING_REUSE_TRACKS")=="1"
log=logging.getLogger("reframe")
@asynccontextmanager
async def lifespan(_app):
    async def sweeper():
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(cleanup)
    task=asyncio.create_task(sweeper())
    try:yield
    finally:
        task.cancel()
        try:await task
        except asyncio.CancelledError:pass

app=FastAPI(title="Reframe Studio",docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")

def assert_ok(condition,message):
    if not condition: raise ValueError(message)

def command(args,timeout=90):
    p=subprocess.run([str(x) for x in args],capture_output=True,text=True,timeout=timeout)
    if p.returncode: raise ValueError(p.stderr[-1000:].strip() or "Media command failed")
    return p.stdout

def quick_probe(source):
    d=json.loads(command(["ffprobe","-v","error","-show_streams","-show_format","-of","json",source],30))
    vs=[x for x in d["streams"] if x["codec_type"]=="video"]
    assert_ok(len(vs)==1,"Upload a video containing exactly one video stream.")
    v=vs[0];w,h=int(v["width"]),int(v["height"])
    assert_ok(w>0 and h>0 and w*h<=MAX_PIXELS,"Source resolution exceeds the 4 megapixel CPU limit.")
    dur=float(d["format"]["duration"])
    assert_ok(0<dur<=MAX_DURATION,"Video must be at most 60 seconds long.")
    rate=Fraction(v.get("avg_frame_rate","0/1"))
    assert_ok(0<rate<=60,"Source average FPS exceeds CPU limit.")
    if v.get("nb_frames") not in (None,"N/A"):
        assert_ok(int(v["nb_frames"])<=MAX_FRAMES,"Source frame count exceeds CPU limit.")
    assert_ok(v.get("sample_aspect_ratio","1:1") in ("1:1","N/A"),"Non-square pixels are unsupported.")
    assert_ok(not any(float(x.get("rotation",0))!=0 for x in v.get("side_data_list",[]))
              and float(v.get("tags",{}).get("rotate",0))==0,"Rotated videos are unsupported.")
    return {"width":w,"height":h,"duration":dur}

def normalize(source,dest):
    command(["ffmpeg","-nostdin","-v","error","-xerror","-n","-i",source,"-map","0:v:0","-map","0:a?",
             "-vf","fps=30:start_time=0","-c:v","libx264","-preset","fast","-crf","18",
             "-pix_fmt","yuv420p","-threads","2","-c:a","copy","-movflags","+faststart",dest],180)
    return dest

def update(token,**fields):
    with LOCK:
        if token in JOBS:JOBS[token].update(fields,updated=monotonic())

def cleanup():
    """Completed jobs expire on subsequent API activity; process temp directory is removed on shutdown."""
    now=monotonic()
    with LOCK:
        expired=[k for k,j in JOBS.items() if j["state"] in ("completed","failed","review_ready") and now-j["updated"]>TTL]
        for k in expired:
            j=JOBS.pop(k)
            shutil.rmtree(j["directory"],ignore_errors=True)
        if REUSE_TRACKS and not BUSY:prune_tracking_cache(SHARED_TRACK_CACHE)

def review_failure(exc,directory):
    log.exception("Scene review job failed")
    error=str(exc) if isinstance(exc,ValueError) else "Processing failed. Check the local server log."
    for private in (directory,BASE,MODEL,CLIP_MODEL,SAM_MODEL):
        if private is not None:error=error.replace(str(private),"<local path>")
    return dict(state="failed",stage="Processing stopped",error=error[-500:] or type(exc).__name__)

def clean_review_files(directory):
    shutil.rmtree(directory/"cache",ignore_errors=True)
    for name in ("source.mp4","normalized.mp4"):
        try:(directory/name).unlink(missing_ok=True)
        except OSError:log.warning("Could not remove temporary review source.")

def process_review_analysis(token):
    """First stage: keep the private source only while the user reviews scenes."""
    global BUSY
    with LOCK:job=dict(JOBS[token])
    directory=job["directory"];original=directory/"source.mp4";working=original;cfg=job["config"]
    terminal=dict(state="failed",stage="Analysis interrupted",error="Analysis did not finish.")
    try:
        update(token,state="processing",stage="Checking video and discovering scenes")
        quick_probe(original);original_hash=sha256(original)
        if cfg["normalize"]:
            update(token,stage="Creating separate 30 FPS copy")
            working=normalize(original,directory/"normalized.mp4")
        info=inspect_video(working)
        assert_ok(info["frames"]<=MAX_FRAMES and float(info["fps"])<=60 and
                  float(info["duration"])<=MAX_DURATION+1/30,"Video exceeds CPU limits.")
        update(token,stage="Detecting and tracking people in every scene")
        cache,_,_=get_cache(working,directory/"cache",MODEL)
        validate_cache(cache,video_description(working))
        assert_ok(sha256(original)==original_hash,"Source changed during analysis.")
        terminal=dict(state="review_ready",stage="Choose the target in every scene",review_cache=cache,
                      working_file=working,original_hash=original_hash,error=None)
    except Exception as exc:
        terminal=review_failure(exc,directory)
    finally:
        if terminal["state"]!="review_ready":clean_review_files(directory)
        with LOCK:
            if token in JOBS:JOBS[token].update(terminal,updated=monotonic())
            BUSY=False

def process_review_render(token,plan):
    global BUSY
    with LOCK:job=dict(JOBS[token])
    start=monotonic();directory=job["directory"];cache=job["review_cache"];working=job["working_file"]
    terminal=dict(state="failed",stage="Rendering interrupted",error="Rendering did not finish.")
    try:
        update(token,state="processing",stage="Rendering confirmed subject crops")
        counts=validate_review_plan(cache,plan)
        assert_ok(sha256(directory/"source.mp4")==job["original_hash"],"Source changed before rendering.")
        out=directory/"result";out.mkdir(exist_ok=False)
        rendered=out/"reframed.mp4";save_new(out/"plan.json",plan)
        render=render_movie(working,cache,plan,rendered);verified=render["media_verification"]
        assert_ok(verified["output_video_verified"] and sha256(rendered)==verified["output_sha256"] and
                  sha256(directory/"source.mp4")==job["original_hash"],"Output/source verification failed.")
        result=dict(stage="diagnostic_completed",phase="130.2",source_sha256=job["original_hash"],
                    working_source_sha256=cache["source_sha256"],normalized_copy=job["config"]["normalize"],
                    config=job["config"],selection_method="user_confirmed_scene_references",anchors=plan["anchors"],
                    selected_tracks=plan["selected_tracks"],layout_counts=counts,
                    crop_tracking_summary=plan["crop_tracking_summary"],media_verification=verified,
                    processing_seconds=monotonic()-job["created"],render_seconds=monotonic()-start,
                    identity_verified=False,visual_quality_verified=False,production_execution_authorized=False)
        save_new(directory/"report.json",result)
        terminal=dict(state="completed",stage="Output verified and ready",result=result,error=None)
    except Exception as exc:
        terminal=review_failure(exc,directory)
    finally:
        clean_review_files(directory)
        with LOCK:
            if token in JOBS:
                JOBS[token].pop("review_cache",None);JOBS[token].pop("working_file",None)
                JOBS[token].update(terminal,updated=monotonic())
            BUSY=False

def process(token):
    global BUSY
    with LOCK: job=dict(JOBS[token])
    directory=job["directory"];original=directory/"source.mp4";cfg=job["config"]
    terminal=dict(state="failed",stage="Processing interrupted",error="Job did not finish.")
    try:
        update(token,state="processing",stage="Checking video format and limits")
        quick_probe(original);original_hash=sha256(original);working=original
        if cfg["normalize"]:
            update(token,stage="Creating a separate 30 FPS copy")
            working=normalize(original,directory/"normalized.mp4")
        # Validate the actual input passed into the backend, not just container metadata.
        info=inspect_video(working)
        assert_ok(info["frames"]<=MAX_FRAMES and float(info["fps"])<=60,"Frame count/FPS exceeds the CPU limit.")
        assert_ok(float(info["duration"])<=MAX_DURATION+1/30,"Video duration exceeds the CPU limit.")
        is_fit=cfg["composition"].startswith("fit_")
        update(token,stage="Rendering full-source fit (tracking skipped)" if is_fit else "Tracking people and rendering reframed video")
        outdir=directory/"result"
        cache_dir=SHARED_TRACK_CACHE/sha256(MODEL) if REUSE_TRACKS and not is_fit else directory/"cache"
        report=run_pipeline(working,cache_dir,MODEL,outdir,cfg["threshold"],cfg["alpha"],
                            cfg["min_run"],cfg["threshold"]<1,cfg["fallback"],cfg["layout"],output_size=cfg["output_size"],target=cfg["target"],clip_model=CLIP_MODEL,composition=cfg["composition"],effect=cfg["effect"],sam_model=SAM_MODEL)
        assert_ok(report["stage"]=="diagnostic_completed",report.get("error","Reframing blocked; inspect configuration."))
        assert_ok(sha256(original)==original_hash,"Uploaded source changed unexpectedly.")
        verified=report["render"]["media_verification"];rendered=outdir/"reframed.mp4"
        assert_ok(verified["output_video_verified"] and rendered.is_file()
                  and (verified["width"],verified["height"])==tuple(cfg["output_size"])
                  and sha256(rendered)==verified["output_sha256"],"Output verification failed.")
        # Report only safe fields; omit internal filesystem paths, model path or environment details.
        export={"stage":report["stage"],"source_sha256":original_hash,"working_source_sha256":report["source_sha256"],
                "normalized_copy":cfg["normalize"],"config":cfg,"instruction_review":job["instruction_review"],
                "layout_counts":report["layout_counts"],"selected_tracks":report["selected_tracks"],
                "processing_seconds":report["elapsed_seconds"],"stage_seconds":report["stage_seconds"],
                "tracking_skipped":report["tracking_skipped"],"tracking_cache_reused":report["tracking_cache_reused"],"media_verification":verified,
                "semantic_agent_executed":False,"semantic_selection":report["semantic_selection"],"visual_quality_verified":False,
                "production_execution_authorized":False}
        if "crop_tracking_summary" in report:export["crop_tracking_summary"]=report["crop_tracking_summary"]
        (directory/"report.json").write_text(json.dumps(export,indent=2,allow_nan=False),encoding="utf-8")
        terminal=dict(state="completed",stage="Output verified and ready",result=export)
    except Exception as exc:
        log.exception("Reframing job failed")
        error=str(exc) if isinstance(exc,ValueError) else "Processing failed. Check the local server log for diagnostics."
        for private in (directory,BASE,MODEL,CLIP_MODEL,SAM_MODEL):
            if private is not None:error=error.replace(str(private),"<local path>")
        terminal=dict(state="failed",stage="Processing stopped",error=error[-500:] or type(exc).__name__)
    finally:
        # Avoid keeping cached personal tracking records or source copies longer than necessary.
        shutil.rmtree(directory/"cache",ignore_errors=True)
        for name in ("source.mp4","normalized.mp4"):
            try:(directory/name).unlink(missing_ok=True)
            except OSError:log.warning("Could not remove temporary input; session cleanup will retry")
        with LOCK:
            if REUSE_TRACKS:
                try:prune_tracking_cache(SHARED_TRACK_CACHE)
                except OSError:log.warning("Tracking cache cleanup failed")
            if token in JOBS:JOBS[token].update(terminal,updated=monotonic())
            BUSY=False

@app.middleware("http")
async def upload_limit(request:Request,call_next):
    if request.method in ("POST","DELETE"):
        origin=request.headers.get("origin")
        if origin and origin.rstrip("/")!=str(request.base_url).rstrip("/"):
            return JSONResponse({"detail":"Cross-origin job requests are not permitted."},status_code=403)
    if request.url.path=="/api/jobs" and request.method=="POST":
        length=request.headers.get("content-length")
        if length:
            try:
                if int(length)>MAX_BYTES+1024*1024:return JSONResponse({"detail":"Upload exceeds the 80 MB limit."},status_code=413)
            except ValueError:return JSONResponse({"detail":"Invalid Content-Length"},status_code=400)
    resp=await call_next(request)
    return security_headers(resp)

@app.get("/")
def home():return FileResponse(ROOT/"static"/"index.html")

@app.get("/review")
def review_home():return FileResponse(ROOT/"static"/"review.html")

@app.get("/api/health")
def health():
    cleanup()
    model_ready=MODEL.is_file()
    ffmpeg_ready=bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    with LOCK:busy=BUSY
    return {"model_ready":model_ready,"ffmpeg_ready":ffmpeg_ready,"busy":busy,
            "max_upload_mb":80,"max_duration_seconds":60,"max_frames":MAX_FRAMES,"output_presets":PRESETS,
            "targets":TARGETS,"clip_ready":bool(CLIP_MODEL and CLIP_MODEL.is_dir()),"sam_ready":bool(SAM_MODEL and SAM_MODEL.is_file()),
            "tracking_reuse_enabled":REUSE_TRACKS,"instruction_parser_version":VERSION,"max_instruction_length":MAX_INSTRUCTION_LENGTH,
            "output_limits":{"min_side":MIN_SIDE,"max_side":MAX_SIDE,"max_pixels":MAX_OUTPUT_PIXELS}}

@app.post("/api/instructions/parse")
async def interpret_instruction(request:Request):
    # This endpoint is CPU-light and does not require weights or FFmpeg.
    # JSON is strictly bounded even without Content-Length.
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>8192:
            raise HTTPException(413,"Instruction request is too large.")
        raw.extend(chunk)
    try:
        data=json.loads(raw)
        if not isinstance(data,dict) or set(data)!={"instruction"}:
            raise ValueError("Send a JSON object containing only an instruction string.")
        return parse_instruction(data["instruction"])
    except (ValueError,UnicodeError,RecursionError) as exc:
        raise HTTPException(422,str(exc)) from exc

@app.post("/api/jobs",status_code=202)
async def create_job(video:UploadFile=File(...),threshold:float=Form(.65),alpha:float=Form(.1),
                     min_run:int=Form(15),fallback:bool=Form(False),layout:str=Form("mixed"),
                     normalize_input:bool=Form(False),output_width:int=Form(DEFAULT_OUTPUT_SIZE[0]),
                     output_height:int=Form(DEFAULT_OUTPUT_SIZE[1]),input_mode:str=Form("manual"),
                     instruction:str|None=Form(None),target:str=Form("main"),composition:str=Form("single"),effect:str=Form("none"),review_mode:bool=Form(False)):
    global BUSY
    cfg={"threshold":threshold,"alpha":alpha,"min_run":min_run,"fallback":fallback,
         "layout":layout,"normalize":normalize_input,"target":target,"composition":composition,"effect":effect,"output_size":[output_width,output_height]}
    try:instruction_review=review_submission(cfg,input_mode,instruction)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    if review_mode and not (input_mode=="manual" and target=="main" and composition=="single" and effect=="none"
                            and layout=="crop_first" and min_run==1 and not fallback):
        raise HTTPException(422,"Scene review requires manual single-subject crop-first mode without effects or fallback.")
    if effect=="sam_blur" and not (SAM_MODEL and SAM_MODEL.is_file()):
        raise HTTPException(503,"Set REFRAMING_SAM_PATH to local SAM weights.")
    if needs_clip(target) and not (CLIP_MODEL and CLIP_MODEL.is_dir()):
        raise HTTPException(503,"Set REFRAMING_CLIP_PATH to a local CLIP model directory.")
    if not composition.startswith("fit_") and not MODEL.is_file():raise HTTPException(503,"Set REFRAMING_MODEL_PATH to your local YOLO weights file.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):raise HTTPException(503,"FFmpeg and FFprobe must be installed.")
    if Path(video.filename or "").suffix.lower()!=".mp4":raise HTTPException(400,"Only MP4 uploads are supported.")
    cleanup()
    with LOCK:
        if BUSY:raise HTTPException(409,"Another video is being processed. Please wait.")
        if len(JOBS)>=MAX_JOBS:raise HTTPException(429,"Remove older results or wait for them to expire.")
        BUSY=True
    token=secrets.token_urlsafe(24);directory=BASE/token
    try:
        directory.mkdir()
        size=0
        with (directory/"source.mp4").open("xb") as f:
            while chunk:=await video.read(1024*1024):
                size+=len(chunk)
                if size>MAX_BYTES:raise HTTPException(413,"Upload exceeds the 80 MB limit.")
                f.write(chunk)
        if size==0:raise HTTPException(400,"Empty upload.")
        with LOCK:JOBS[token]={"directory":directory,"config":cfg,"instruction_review":instruction_review,"state":"queued","stage":"Video uploaded",
                               "created":monotonic(),"updated":monotonic(),"result":None,"review_mode":review_mode}
        Thread(target=process_review_analysis if review_mode else process,args=(token,),daemon=True).start()
        return {"job_id":token,"state":"queued"}
    except BaseException:
        with LOCK:
            BUSY=False
            JOBS.pop(token,None)
        shutil.rmtree(directory,ignore_errors=True)
        raise
    finally:await video.close()

def lookup(token):
    cleanup()
    with LOCK:
        if token not in JOBS:raise HTTPException(404,"Result expired or not found.")
        return dict(JOBS[token])

@app.get("/api/jobs/{token}")
def status(token:str):
    j=lookup(token)
    return {"state":j["state"],"stage":j["stage"],"elapsed_seconds":round(monotonic()-j["created"],1),
            "result":j.get("result"),"error":j.get("error"),"output_size":j["config"]["output_size"],"config":j["config"],"instruction_review":j["instruction_review"],"review_mode":j.get("review_mode",False)}

def ready_review(token):
    j=lookup(token)
    if not j.get("review_mode") or j["state"]!="review_ready":
        raise HTTPException(409,"Scene review is not available.")
    return j

@app.get("/api/jobs/{token}/review")
def review_metadata(token:str):
    j=ready_review(token);c=j["review_cache"]
    return {"source_sha256":c["source_sha256"],"width":c["width"],"height":c["height"],"fps":float(Fraction(c["fps"])),
            "total_frames":c["total_frames"],"scenes":scene_summary(c),
            "max_gap_frames":min(15,max(1,int(float(Fraction(c["fps"]))*0.5)))}

@app.get("/api/jobs/{token}/review/frame/{frame_id}")
def review_frame(token:str,frame_id:int):
    j=ready_review(token);c=j["review_cache"]
    if not 0<=frame_id<c["total_frames"]:raise HTTPException(422,"Frame outside source.")
    if not PREVIEW_LOCK.acquire(blocking=False):raise HTTPException(409,"Another frame preview is loading. Try again.")
    try:
        w,h=c["width"],c["height"];ratio=min(1,960/max(w,h))
        pw=max(2,round(w*ratio));ph=max(2,round(h*ratio))
        proc=subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","1","-noautorotate","-i",str(j["working_file"]),
                             "-map","0:v:0","-vf",f"select=eq(n\\,{frame_id}),scale={pw}:{ph}","-frames:v","1",
                             "-an","-c:v","mjpeg","-threads","1","-f","image2pipe","pipe:1"],
                             capture_output=True,timeout=45)
        if proc.returncode or not proc.stdout or len(proc.stdout)>2*1024*1024:
            raise HTTPException(422,"Unable to decode this source frame.")
        row=c["frames"][frame_id]
        return {"frame_id":frame_id,"scene_id":row["scene_id"],"width":w,"height":h,
                "jpeg":base64.b64encode(proc.stdout).decode("ascii"),"detections":row["detections"]}
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(408,"Frame preview timed out.") from exc
    finally:PREVIEW_LOCK.release()

@app.post("/api/jobs/{token}/review/render",status_code=202)
async def submit_review(token:str,request:Request):
    global BUSY
    j=ready_review(token);raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>512*1024:raise HTTPException(413,"Too many review anchors.")
        raw.extend(chunk)
    try:
        data=json.loads(raw);c=j["review_cache"];cfg=j["config"]
        assert_ok(isinstance(data,dict) and set(data)=={"source_sha256","anchors"} and
                  data["source_sha256"]==c["source_sha256"],"Review does not match this source.")
        plan=await asyncio.to_thread(review_plan,c,data["anchors"],cfg["threshold"],cfg["alpha"],cfg["output_size"])
    except (ValueError,UnicodeError,RecursionError,TypeError) as exc:raise HTTPException(422,str(exc)) from exc
    with LOCK:
        if token not in JOBS or JOBS[token]["state"]!="review_ready":raise HTTPException(409,"Review no longer available.")
        if BUSY:raise HTTPException(409,"Another video is processing. Wait before rendering.")
        BUSY=True;JOBS[token].update(state="queued",stage="Confirmed scene references",updated=monotonic())
    try:Thread(target=process_review_render,args=(token,plan),daemon=True).start()
    except BaseException:
        with LOCK:
            BUSY=False;JOBS[token].update(state="review_ready",stage="Choose the target in every scene",updated=monotonic())
        raise
    return {"job_id":token,"state":"queued"}

@app.get("/api/jobs/{token}/video")
def result_video(token:str,download:bool=False):
    j=lookup(token)
    if j["state"]!="completed":raise HTTPException(409,"Video is not ready.")
    return FileResponse(j["directory"]/"result"/"reframed.mp4",media_type="video/mp4",
                        filename=f"reframed_{j['config']['output_size'][0]}x{j['config']['output_size'][1]}.mp4" if download else None)

@app.get("/api/jobs/{token}/report")
def result_report(token:str):
    j=lookup(token)
    if j["state"]!="completed":raise HTTPException(409,"Report is not ready.")
    return FileResponse(j["directory"]/"report.json",media_type="application/json",filename="reframing_report.json")

@app.delete("/api/jobs/{token}")
def delete_job(token:str):
    with LOCK:
        j=JOBS.get(token)
        if not j:raise HTTPException(404,"Result expired or not found.")
        if j["state"] not in ("completed","failed","review_ready"):raise HTTPException(409,"Wait until processing ends.")
        JOBS.pop(token)
    shutil.rmtree(j["directory"],ignore_errors=True)
    return {"deleted":True}

# Local-only network policy. This is not public service authentication.
def worker_busy():
    with LOCK:return BUSY
app.add_middleware(UploadGateMiddleware,limit=lambda:MAX_BYTES+1024*1024,worker_busy=worker_busy)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost"],www_redirect=False)
