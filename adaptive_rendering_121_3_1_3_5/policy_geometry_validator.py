"""121.3.1.3.5.2: Strict, policy-aware validation for diagnostic rendering."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

OUTPUT_SIZE = (1080, 1920)
EPS = 1e-9

@dataclass(frozen=True)
class Policy:
    name: str
    threshold: float
    allow_partial: bool
    allow_fallback: bool
    min_run: int = 15

PRESETS = {
    "strict": Policy("strict", 1.0, False, False),
    "balanced": Policy("balanced", .85, True, False),
    "flexible": Policy("flexible", .65, True, True),
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def authorize(name="strict", *, allow_partial=False, allow_fallback=False):
    require(name in PRESETS, "Unknown visibility policy")
    p = PRESETS[name]
    require(type(allow_partial) is bool and type(allow_fallback) is bool,
            "Permissions must be explicit booleans")
    require(allow_partial == p.allow_partial and allow_fallback == p.allow_fallback,
            "Permissions must match selected policy (strict: none; balanced: partial; flexible: partial + fallback)")
    return p

def check_policy(policy):
    require(isinstance(policy, Policy) and PRESETS.get(policy.name) == policy,
            "Unsupported policy configuration")

def size_pair(value, label):
    require(isinstance(value, (list, tuple)) and len(value)==2 and
            all(type(x) is int and x > 0 for x in value), f"Invalid {label}")
    return tuple(value)

def box(value, source_size, label="box"):
    w,h = size_pair(source_size, "source size")
    require(isinstance(value, (list, tuple)) and len(value)==4 and
            all(type(x) is int for x in value), f"{label}: integer XYXY required")
    x,y,r,b = value
    require(0 <= x < r <= w and 0 <= y < b <= h, f"{label}: outside source bounds or empty")
    return x,y,r,b

def visibility(bbox, viewport):
    x,y,r,b=bbox; a,c,d,e=viewport
    overlap=max(0,min(r,d)-max(x,a))*max(0,min(b,e)-max(y,c))
    return Fraction(overlap,(r-x)*(b-y))

def validate_frame(job, source_size, policy, output_size=OUTPUT_SIZE):
    """Recompute retained bbox area; never trust a stored visibility score."""
    check_policy(policy)
    w,h=size_pair(source_size,"source size"); ow,oh=size_pair(output_size,"output size")
    require(isinstance(job,dict),"Frame job must be a dictionary")
    require(type(job.get("frame_id")) is int and job["frame_id"]>=0,"Invalid frame ID")
    require(type(job.get("scene_id")) is int and job["scene_id"]>=1,"Invalid scene ID")
    mode=job.get("layout"); decision=job.get("decision")
    bbox=job.get("bbox")
    subject=box(bbox,(w,h),"subject") if bbox is not None else None
    if decision=="abstain":
        require(mode=="abstain" and job.get("viewport") is None and subject is None,
                "Abstention must not carry render geometry")
        require(job.get("visibility") is None,"Abstention must not claim visibility")
        return None
    vp=box(job.get("viewport"),(w,h),"viewport")
    if decision=="crop_candidate":
        require(mode=="single_subject" and job.get("background_effect")=="none","Invalid crop layout/effect")
        require(subject is not None,"Crop has no subject geometry")
        x,y,r,b=vp
        require((r-x)*oh == (b-y)*ow,"Crop aspect ratio mismatch")
        fraction=visibility(subject,vp)
        require(fraction >= Fraction(str(policy.threshold)),"Crop visibility below policy threshold")
        require(policy.allow_partial or fraction==1,"Partial crop not permitted")
    elif decision=="fallback_candidate":
        require(policy.allow_fallback,"Fallback not permitted")
        require(mode=="fit_with_blur" and job.get("background_effect")=="blur","Invalid fallback layout/effect")
        require(vp==(0,0,w,h),"Fallback must retain the full source")
        fraction=visibility(subject,vp) if subject is not None else None
    else:
        raise ValueError("Unsupported frame decision")
    claimed=job.get("visibility")
    if fraction is None:
        require(claimed is None,"Unknown subject cannot claim visibility")
    else:
        require(type(claimed) in (int,float) and isfinite(claimed) and abs(float(fraction)-claimed)<=EPS,
                "Stored and recomputed visibility disagree")
    return None if fraction is None else float(fraction)
