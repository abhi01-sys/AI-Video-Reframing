"""Generate an original synthetic video and replay both real crop planners.

No external footage or model weights are used. All tracks/references are known,
programmatically drawn geometry, not YOLO, CLIP or human identity inference.
Run from a project containing the Phase 130.2 reframing_web_app package.
"""
from __future__ import annotations
import argparse, json, math, os, struct, subprocess, sys, wave
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reframing_web_app.backend.tracking_cache import video_description,validate_cache
from reframing_web_app.backend.planning import baseline_plan
from reframing_web_app.backend.review_selection import review_plan
from reframing_web_app.backend.rendering import render_movie
from reframing_web_app.backend.policy_geometry_validator import visibility
from reframing_web_app.backend.media import run,inspect_video,sha256

W,H,FPS,N=1024,576,24,144
OUT=(360,640)
def font(size,bold=False):
    windows=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    opts=[windows/("arialbd.ttf" if bold else "arial.ttf"),
          Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")]
    for f in opts:
        if f.is_file():return ImageFont.truetype(str(f),size)
    return ImageFont.load_default(size=size)

def background(scene):
    im=Image.new("RGB",(W,H));d=ImageDraw.Draw(im)
    # Original minimal graphic scene, intentionally not photorealistic.
    if scene==1:
        for y in range(H):
            f=y/H;d.line((0,y,W,y),fill=(int(200-42*f),int(224-39*f),int(235-36*f)))
        d.ellipse((790,40,885,135),fill="#FFF1BD")
        for x,w,h in [(60,110,205),(185,130,150),(331,143,250),(490,95,175),(602,134,217),(751,100,160),(870,115,236)]:
            top=328-h
            d.rounded_rectangle((x,top,x+w,342),radius=6,fill="#819CB1")
            for y in range(top+18,310,38):
                for xx in range(x+13,x+w-12,28):d.rounded_rectangle((xx,y,xx+13,y+16),radius=2,fill="#BFD6DF")
        d.rectangle((0,335,W,H),fill="#C4B3A2")
        d.rectangle((0,364,W,376),fill="#738D88")
        d.line((0,497,W,497),fill="#DCD2C1",width=4)
        for x in range(-100,1300,225):d.line((x,576,x+65,375),fill="#B3A391",width=2)
        for x in (48,960):
            d.ellipse((x-42,278,x+42,355),fill="#659B84");d.rectangle((x-5,341,x+5,382),fill="#715A4A")
    else:
        d.rectangle((0,0,W,350),fill="#233A4B")
        for x in range(0,W,170):
            d.rectangle((x+12,20,x+155,335),fill="#314F61",outline="#587587",width=3)
            d.rectangle((x+25,33,x+142,244),fill="#3A6472")
        d.rectangle((0,350,W,H),fill="#A3A3A0")
        d.rectangle((0,345,W,359),fill="#58707C")
        for yy in (424,484,544):d.line((0,yy,W,yy),fill="#888C90",width=2)
        d.rounded_rectangle((30,35,308,76),radius=9,fill="#D8B56C")
        d.text((47,45),"STUDIO / SCENE 2",font=font(18,True),fill="#1E3444")
    return im

def actor(im,cx,base,scale,coat,accent,tag,t):
    """Draw a simple two-dimensional fictional character; return exact person-box proxy."""
    d=ImageDraw.Draw(im);s=scale
    x=lambda v:round(cx+v*s);y=lambda v:round(base+v*s)
    poly=lambda points,fill:d.polygon([(x(a),y(b)) for a,b in points],fill=fill)
    rect=lambda a,b,c,e,fill,r=0:d.rounded_rectangle((x(a),y(b),x(c),y(e)),radius=round(r*s),fill=fill)
    skin="#D8AB83" if tag=="A" else "#AF805E";hair="#233247"
    d.ellipse((x(-70),y(-9),x(70),y(10)),fill="#79868A")
    stride=math.sin(t*math.pi*2)*12
    # Head, neck, jacket, arms, shirt detail, trousers and shoes.
    rect(-18,-269,18,-234,skin,6)
    rect(-54,-241,54,-102,coat,14)
    poly([(-54,-225),(-79,-178),(-64,-118),(-39,-132),(-45,-218)],coat)
    poly([(54,-225),(79,-178),(64,-118),(39,-132),(45,-218)],coat)
    rect(-70,-137,-52,-108,skin,8);rect(52,-137,70,-108,skin,8)
    poly([(-21,-240),(0,-202),(21,-240),(12,-177),(-12,-177)],accent)
    rect(-41,-109,-5,-8,"#26394D",7);rect(5,-109,41,-8,"#26394D",7)
    rect(-46+stride,-17,-5+stride,0,"#15283B",6);rect(5-stride,-17,46-stride,0,"#15283B",6)
    d.ellipse((x(-33),y(-315),x(33),y(-245)),fill=skin)
    d.pieslice((x(-34),y(-322),x(34),y(-260)),180,360,fill=hair)
    rect(-29,-311,29,-296,hair,6)
    d.ellipse((x(-13),y(-279),x(-8),y(-274)),fill=hair)
    d.ellipse((x(8),y(-279),x(13),y(-274)),fill=hair)
    # Letter is a demonstration marker drawn on the garment, not a recognition claim.
    rect(-18,-178,18,-146,accent,8)
    d.text((cx,y(-162)),tag,font=font(max(12,round(19*s)),True),fill="#14293A",anchor="mm")
    return [max(0,x(-79)),max(0,y(-322)),min(W,x(79)+1),min(H,base+1)]

def source_frame(i):
    scene=1 if i<72 else 2;j=i%72;u=j/71
    eased=0.5-0.5*math.cos(math.pi*u)
    bg=background(scene)
    if scene==1:
        a=round(165+270*eased);b=round(840-90*eased);coat="#238D83";accent="#A9EACE"
    else:
        a=round(855-260*eased);b=round(190+90*eased);coat="#CC9D49";accent="#F8E5AF"
    boxb=actor(bg,b,518,1.26,"#8C5260","#F1CED2","B",j/12)
    boxa=actor(bg,a,510,1.00,coat,accent,"A",j/12)
    return bg,scene,boxa,boxb

def encode_frames(path,size,frames,audio=None,fps=FPS):
    args=["ffmpeg","-nostdin","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{size[0]}x{size[1]}","-r",str(fps),"-i","pipe:0"]
    if audio:args+=["-i",str(audio),"-map","0:v:0","-map","1:a:0"]
    args+=["-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-threads","2"]
    if audio:args+=["-c:a","aac","-b:a","96k"]
    args+=["-movflags","+faststart",str(path)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for im in frames:proc.stdin.write(im.convert("RGB").tobytes())
        proc.stdin.close();err=proc.stderr.read();rc=proc.wait()
        if rc:raise RuntimeError(err.decode(errors="replace"))
    except BaseException:
        if proc.poll() is None:proc.kill()
        proc.wait();raise

def make_audio(path):
    # Original sustained quiet tones, no samples or existing musical work.
    rate=48000;duration=N/FPS
    samples=bytearray()
    for i in range(round(rate*duration)):
        t=i/rate;env=min(1,t/.25,(duration-t)/.25)
        val=int(1400*max(0,env)*(math.sin(2*math.pi*220*t)+.35*math.sin(2*math.pi*330*t)))
        samples.extend(struct.pack("<h",val))
    with wave.open(str(path),"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes(samples)

def decode_pipe(path,size):
    return subprocess.Popen(["ffmpeg","-nostdin","-v","error","-threads","1","-i",str(path),"-vf",f"scale={size[0]}:{size[1]}",
                             "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-threads","1","pipe:1"],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
def read_frame(p,size):
    n=size[0]*size[1]*3;raw=bytearray()
    while len(raw)<n:
        b=p.stdout.read(n-len(raw))
        if not b:raise RuntimeError("Comparison video frame missing")
        raw.extend(b)
    return Image.frombytes("RGB",size,bytes(raw))

def comparison_frames(source,baseline,guided,bp,gp):
    source_size=(640,360);portrait=(216,384)
    ps=[decode_pipe(source,source_size),decode_pipe(baseline,portrait),decode_pipe(guided,portrait)]
    try:
        f_title=font(35,True);f_sub=font(18);f_label=font(21,True);f_small=font(15)
        for i in range(N):
            screen=Image.new("RGB",(1280,720),"#0D1825");d=ImageDraw.Draw(screen)
            d.text((35,26),"AI VIDEO REFRAMING",font=f_title,fill="#F4F7FC")
            d.text((36,75),"Original animated fixture  •  deterministic tracking evidence  •  no model inference",font=f_sub,fill="#9FB3C7")
            d.line((35,115,1245,115),fill="#33485A",width=2)
            d.text((36,128),"SOURCE • 16:9",font=f_label,fill="#E0E9F4")
            d.text((708,128),"BASELINE",font=f_label,fill="#F3BC73")
            d.text((973,128),"GUIDED CROP",font=f_label,fill="#86DEC1")
            src=read_frame(ps[0],source_size);bim=read_frame(ps[1],portrait);gim=read_frame(ps[2],portrait)
            screen.paste(src,(36,166));screen.paste(bim,(708,166));screen.paste(gim,(974,166))
            for vp,color in [(bp["frames"][i]["viewport"],"#F3BC73"),(gp["frames"][i]["viewport"],"#86DEC1")]:
                d.rectangle([36+round(vp[0]*640/W),166+round(vp[1]*360/H),36+round(vp[2]*640/W),166+round(vp[3]*360/H)],outline=color,width=4)
            d.rectangle((707,165,924,550),outline="#F3BC73",width=2);d.rectangle((973,165,1190,550),outline="#86DEC1",width=2)
            d.text((36,543),"SCENE "+str(gp["frames"][i]["scene_id"])+"  /  FRAME "+str(i+1)+" OF "+str(N),font=f_label,fill="#F4F7FC")
            d.text((36,578),"A = target  •  B = distractor  •  outlined windows show the actual crop",font=f_small,fill="#BFCDDA")
            evidence=gp["frames"][i]["reason"].replace("_"," ")
            d.text((708,572),"Persistent largest track",font=f_small,fill="#F3BC73")
            d.text((974,572),"Evidence: "+evidence,font=f_small,fill="#86DEC1")
            d.line((35,623,1245,623),fill="#33485A",width=2)
            d.text((36,640),"Same synthetic detections for both planners. Scene 2 uses programmatically placed manual references.",font=f_sub,fill="#E0E9F4")
            d.text((36,674),"Demonstrates geometry and rendering, not real-video tracking or identity accuracy.",font=f_small,fill="#9FB3C7")
            yield screen
    finally:
        for p in ps:
            p.stdout.close()
            if p.poll() is None:p.terminate()
            p.communicate()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--directory",type=Path,default=Path("output/portfolio_demo"));a=ap.parse_args()
    dest=a.directory.resolve();dest.mkdir(parents=True,exist_ok=False)
    source=dest/"source_animation.mp4";baseline=dest/"baseline_crop.mp4";guided=dest/"guided_crop.mp4";comparison=dest/"comparison.mp4"
    rows=[];truth=[]
    def frames():
        for i in range(N):
            im,s,bb,other=source_frame(i);truth.append(bb)
            ds=[dict(track_id=42,bbox=other,confidence=.95)]
            # Target A has eight missing observations in scene 1, and no tracked
            # observations in scene 2, despite remaining visibly present.
            if s==1 and not 36<=i<44:ds.append(dict(track_id=10,bbox=bb,confidence=.9))
            rows.append(dict(frame_id=i,scene_id=s,detections=sorted(ds,key=lambda d:d["track_id"])))
            yield im
    with TemporaryDirectory() as temp:
        sound=Path(temp)/"original.wav";make_audio(sound);encode_frames(source,(W,H),frames(),sound)
        info=video_description(source)
        cache=dict(schema="reframe-tracks-v1",**info,detector={"name":"synthetic_geometry_fixture","model_inference":False},frames=rows)
        validate_cache(cache,info)
        anchors=[dict(scene_id=1,frame_id=0,kind="track",track_id=10)]
        anchors.extend(dict(scene_id=2,frame_id=i,kind="manual",bbox=truth[i]) for i in (72,84,96,108,120,132,143))
        bp=baseline_plan(cache);bp["output_size"]=list(OUT)
        gp=review_plan(cache,anchors,.65,.35,OUT)
        br=render_movie(source,cache,bp,baseline);gr=render_movie(source,cache,gp,guided)
        encode_frames(comparison,(1280,720),comparison_frames(source,baseline,guided,bp,gp),sound)
    def coverage(plan):
        return 100*mean(float(visibility(truth[i],j["viewport"])) for i,j in enumerate(plan["frames"]))
    report=dict(phase="130.2",fixture="original 2D animation; simulated detection cache and programmatically supplied reference boxes",
        real_model_inference=False,identity_verified=False,frame_count=N,source_dimensions=[W,H],output_dimensions=list(OUT),fps=FPS,
        manual_anchor_count=len(anchors)-1,source_sha256=sha256(source),
        baseline=dict(known_target_bbox_coverage_pct=coverage(bp),layout_counts=br["layout_counts"],media_verification=br["media_verification"]),
        guided=dict(known_target_bbox_coverage_pct=coverage(gp),layout_counts=gr["layout_counts"],tracking_summary=gp["crop_tracking_summary"],media_verification=gr["media_verification"]),
        comparison_sha256=sha256(comparison),comparison_frames=inspect_video(comparison)["frames"])
    (dest/"demo_report.json").write_text(json.dumps(report,indent=2)+"\n")
    (dest/"synthetic_geometry.json").write_text(json.dumps({"tracking_cache":cache,"reference_boxes":truth,"anchors":anchors},indent=2)+"\n")
    # Small GitHub-friendly animated preview, plus an inspectable still.
    run(["ffmpeg","-nostdin","-v","error","-threads","1","-i",comparison,"-filter_complex_threads","1","-filter_complex",
         "[0:v]fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
         "-loop","0",dest/"comparison.gif"])
    run(["ffmpeg","-nostdin","-v","error","-i",comparison,"-vf","select=eq(n\\,88)","-frames:v","1","-threads","1",dest/"comparison_preview.png"])
    print(json.dumps({"baseline_coverage":report["baseline"]["known_target_bbox_coverage_pct"],"guided_coverage":report["guided"]["known_target_bbox_coverage_pct"],
                      "guided_tracking":gp["crop_tracking_summary"],"audio_preserved":gr["media_verification"]["audio_preserved"]},indent=2))

if __name__=="__main__":main()
