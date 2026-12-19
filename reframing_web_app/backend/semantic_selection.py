"""Phase 127: scene-bound visual evidence and conservative subject selection."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from math import isfinite
from PIL import Image
from .media import run,sha256
from .policy_geometry_validator import require,box

COLORS=("red","orange","yellow","green","blue","white","black")
CLIP_TARGETS={
    "holding_phone":("a person holding a mobile phone","a person not holding a mobile phone"),
    "sitting_bench":("a person sitting on a bench","a person standing or walking, not sitting on a bench"),
}
TARGETS={"main":"Automatic main person",**{c+"_shirt":c.title()+" shirt" for c in COLORS},
         "holding_phone":"Holding a mobile phone","sitting_bench":"Sitting on a bench"}
DESCRIPTION_PREFIX="description:"
def is_description(target):
    return isinstance(target,str) and target.startswith(DESCRIPTION_PREFIX)

def valid_target(target):
    if not isinstance(target,str):return False
    if target in TARGETS:return True
    if not is_description(target):return False
    description=target[len(DESCRIPTION_PREFIX):]
    return 10<=len(description)<=160 and description==description.strip() and description.isprintable() and '"' not in description

def needs_clip(target):
    return isinstance(target,str) and (target in CLIP_TARGETS or is_description(target))

def clip_labels(target):
    if is_description(target):
        require(valid_target(target),"Invalid appearance description")
        return ["a photo of "+target[len(DESCRIPTION_PREFIX):],
                "a photo of a person whose clothing and accessories do not match the description"]
    return list(CLIP_TARGETS[target])

MAX_SAMPLES=96
MAX_DISTINCT_FRAMES=48
SAMPLES_PER_TRACK=3
MIN_SAMPLES=2

def sample_requests(cache):
    """Uniformly sample each sufficiently observed track, independently per scene."""
    requests=defaultdict(list);scene_tracks={}
    for sid,rows in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        tracks=defaultdict(list)
        for row in rows:
            for d in row["detections"]:
                tracks[d["track_id"]].append((row["frame_id"],d["bbox"]))
        # A short-lived track cannot supply two samples; do not guess that a missing
        # semantic target is actually the largest person.
        eligible={tid:ds for tid,ds in tracks.items() if len(ds)>=MIN_SAMPLES}
        require(eligible,f"Scene {sid}: insufficient tracked people for semantic evidence.")
        scene_tracks[sid]=sorted(eligible)
        for tid,ds in sorted(eligible.items()):
            n=min(SAMPLES_PER_TRACK,len(ds))
            for j in range(n):
                f,b=ds[round(j*(len(ds)-1)/(n-1))]
                requests[f].append((sid,tid,b))
    require(sum(map(len,requests.values()))<=MAX_SAMPLES and len(requests)<=MAX_DISTINCT_FRAMES,
            "Semantic sample budget exceeded; use a shorter clip.")
    return requests,scene_tracks

def sampled_crops(source,cache,requests):
    """Decode one bounded FFmpeg frame batch; coordinate mapping is source-bound."""
    w,h=cache["width"],cache["height"]
    scale=min(1,640/max(w,h));dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    indices=sorted(requests)
    require(indices and len(indices)<=MAX_DISTINCT_FRAMES,"Invalid semantic sampling request")
    expression="+".join(f"eq(n\\,{i})" for i in indices)
    raw=run(["ffmpeg","-nostdin","-v","error","-xerror","-noautorotate","-i",source,
             "-map","0:v:0","-an","-sn","-dn","-vf",f"select={expression},scale={dw}:{dh}",
             "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","pipe:1"])
    nbytes=dw*dh*3
    require(len(raw)==nbytes*len(indices),"Semantic frame decode count mismatch")
    for k,i in enumerate(indices):
        im=Image.frombytes("RGB",(dw,dh),raw[k*nbytes:(k+1)*nbytes])
        for sid,tid,b in requests[i]:
            x,y,r,bot=box(b,(w,h),"semantic source box")
            left,top=int(x*dw/w),int(y*dh/h)
            right,bottom=max(left+1,round(r*dw/w)),max(top+1,round(bot*dh/h))
            crop=im.crop((left,top,min(dw,right),min(dh,bottom)))
            require(crop.width>=4 and crop.height>=4,"Semantic subject crop too small to score")
            yield sid,tid,i,crop

def shirt_score(image,color):
    """Torso-region HSV fraction; a clothing-colour heuristic, not segmentation."""
    w,h=image.size
    # central upper torso, exclude most head and legs
    x,y,r,b=int(w*.23),int(h*.23),max(int(w*.77),1),max(int(h*.58),1)
    torso=image.crop((x,y,max(x+1,r),max(y+1,b))).resize((48,48)).convert("HSV")
    def matches(h,s,v):
        if color=="white":return s<=55 and v>=185
        if color=="black":return v<=65
        if s<72 or v<65:return False
        if color=="red":return h<=8 or h>=244
        if color=="orange":return 8<h<=22
        if color=="yellow":return 22<h<=44
        if color=="green":return 44<h<=112
        if color=="blue":return 112<h<=190
        return False
    return sum(matches(*pixel) for pixel in torso.getdata())/(48*48)

class LocalCLIP:
    """Optional local-only CLIP pairwise scores, not calibrated confidence."""
    def __init__(self,model_dir,target):
        require(model_dir is not None and Path(model_dir).is_dir(),
                "This target requires local CLIP model files. Set REFRAMING_CLIP_PATH.")
        import torch
        from transformers import CLIPModel,CLIPProcessor
        self.torch=torch
        self.processor=CLIPProcessor.from_pretrained(str(model_dir),local_files_only=True)
        self.model=CLIPModel.from_pretrained(str(model_dir),local_files_only=True).to("cpu").eval()
        self.labels=clip_labels(target)
    def __call__(self,image):
        inputs=self.processor(text=self.labels,images=image,return_tensors="pt",padding=True,truncation=True)
        with self.torch.inference_mode():
            logits=self.model(**inputs).logits_per_image
            return float(logits.softmax(dim=-1)[0,0].item())

def choose_from_scores(scene_tracks,scores,minimum,margin):
    overrides={};evidence=[]
    for sid,tids in scene_tracks.items():
        candidates=[]
        for tid in tids:
            ds=scores.get((sid,tid),[])
            require(len(ds)>=MIN_SAMPLES and len({f for f,_ in ds})==len(ds),
                    f"Scene {sid}: incomplete semantic evidence.")
            values=[v for _,v in ds]
            require(all(isfinite(v) and 0<=v<=1 for v in values),"Invalid semantic score")
            candidates.append({"track_id":tid,"sample_frames":[f for f,_ in ds],
                               "score":sum(values)/len(values),"sample_scores":values})
        candidates.sort(key=lambda r:(-r["score"],r["track_id"]))
        best=candidates[0];runner=candidates[1]["score"] if len(candidates)>1 else None
        require(best["score"]>=minimum and sum(v>=minimum for v in best["sample_scores"])>=MIN_SAMPLES,
                f"Scene {sid}: requested subject was not confidently supported by samples.")
        require(runner is None or best["score"]-runner>=margin,
                f"Scene {sid}: ambiguous visual subject; no automatic substitution.")
        overrides[str(sid)]=best["track_id"]
        evidence.append({"scene_id":sid,"selected_track_id":best["track_id"],"candidates":candidates,
                         "minimum_score":minimum,"required_margin":margin,
                         "observed_margin":None if runner is None else best["score"]-runner})
    return overrides,evidence

def select_semantic_tracks(source,cache,target,clip_model=None):
    require(valid_target(target) and target!="main","Unsupported semantic target")
    require(sha256(source)==cache["source_sha256"],"Semantic evidence source mismatch")
    requests,scene_tracks=sample_requests(cache)
    if target in TARGETS and target.endswith("_shirt"):
        color=target.removesuffix("_shirt")
        scorer=lambda crop:shirt_score(crop,color)
        method="torso_hsv_heuristic";minimum=.35;margin=.15
    else:
        scorer=LocalCLIP(clip_model,target)
        method="local_clip_description" if is_description(target) else "local_clip_pairwise";minimum=.60;margin=.08
    scores=defaultdict(list)
    for sid,tid,f,crop in sampled_crops(source,cache,requests):
        scores[sid,tid].append((f,scorer(crop)))
    overrides,evidence=choose_from_scores(scene_tracks,scores,minimum,margin)
    require(sha256(source)==cache["source_sha256"],"Source changed during semantic sampling")
    return overrides,{"target":target,"method":method,"scenes":evidence,"sampled_frames":len(requests),
                      "scored_crops":sum(map(len,requests.values())),"identity_verified":False,
                      "scores_are_calibrated_probabilities":False}
