"""Phase 126: fully consumed, deterministic English instruction grammar.

Only the Phase 125 geometric engine's real capabilities are expressible. No
external LLM, no semantic identity inference, no implicit blur or normalization.
"""
from hashlib import sha256
from math import isfinite
import re
from .formats import DEFAULT_OUTPUT_SIZE, PRESETS, validate_output_size

from .semantic_selection import TARGETS, COLORS, CLIP_TARGETS, valid_target

from .advanced_layouts import COMPOSITIONS,EFFECTS

VERSION = "130.1"
MAX_INSTRUCTION_LENGTH = 500

def default_config():
    return dict(output_size=list(DEFAULT_OUTPUT_SIZE), threshold=.65, alpha=.1,
                min_run=15, fallback=False, layout="mixed", normalize=False,target="main",composition="single",effect="none")

def validate_config(config):
    """One authority for both web form and parsed instructions."""
    keys=set(default_config())
    if set(config)!=keys:
        raise ValueError("Unknown or missing reframing settings.")
    result=dict(config)
    result["output_size"]=list(validate_output_size(config["output_size"]))
    if type(config["threshold"]) not in (int,float) or config["threshold"] not in (.65,.85,1.0):
        raise ValueError("Coverage must be 65%, 85%, or 100%.")
    if type(config["alpha"]) not in (int,float) or not isfinite(config["alpha"]) or not .05<=config["alpha"]<=1:
        raise ValueError("Camera responsiveness must be between 0.05 and 1.0.")
    if type(config["min_run"]) is not int or not 1<=config["min_run"]<=90:
        raise ValueError("Minimum crop interval must be an integer from 1 to 90 frames.")
    if type(config["fallback"]) is not bool or type(config["normalize"]) is not bool:
        raise ValueError("Fallback and normalization permissions must be explicit booleans.")
    if config["composition"] not in COMPOSITIONS or config["effect"] not in EFFECTS:
        raise ValueError("Unsupported composition or foreground effect.")
    if config["composition"]!="single" and config["target"]!="main":
        raise ValueError("A semantic target requires single-subject layout.")
    if config["effect"]!="none" and (config["composition"] not in ("single","group") or config["fallback"]):
        raise ValueError("Foreground blur requires a crop-only single/group layout; disable fallback.")
    if config["composition"].startswith("fit_") and (config["fallback"] or config["layout"]!="mixed"):
        raise ValueError("Full-source fit is an explicit layout, not a fallback or scene-hold.")
    if not valid_target(config["target"]):
        raise ValueError("Unsupported subject target.")
    if config["layout"] not in ("mixed","scene_hold","crop_first"):
        raise ValueError("Unsupported layout transition.")
    if config["layout"]=="scene_hold" and not config["fallback"]:
        raise ValueError("Scene-hold requires explicit permission: allow blurred fit fallback.")
    if config["layout"]=="crop_first" and (config["fallback"] or config["effect"]!="none" or config["composition"]!="single" or config["min_run"]!=1):
        raise ValueError("Crop-first requires single-subject crop, no blur or fallback and minimum crop interval 1 frame.")
    return result

# Each expression describes a complete supported clause. Longest matching clause
# wins; every other word must be an explicit separator or another clause.
RULES=[]
def rule(name,pattern,value):
    RULES.append((name,re.compile(pattern+r"(?=$|[ ,.;!?])"),value))

# Respect a format name paired with its ratio, rather than accidentally
# recognizing contradictory pairs such as "9:16 landscape".
RATIO_PREFIX=r"(?:(?:reframe|convert|crop|make) (?:the |this |my )?(?:video |clip |footage )?(?:into |to |as |in )?|(?:output |aspect ratio |format |resolution )+)?"
RATIO_SUFFIX=r"(?: (?:format|aspect ratio|video|output|resolution))?"
for label, dims in PRESETS.items():
    name={"9:16":"portrait|vertical","16:9":"landscape|horizontal","1:1":"square","4:5":"feed|portrait"}[label]
    rule("output_size",RATIO_PREFIX+re.escape(label)+r"(?: (?:%s))?"%name+RATIO_SUFFIX,list(dims))
    rule("output_size",RATIO_PREFIX+r"(?:%s) "%name+re.escape(label)+RATIO_SUFFIX,list(dims))
# Standalone names have fixed, documented defaults (portrait means 9:16).
for name,label in [(r"portrait|vertical","9:16"),(r"landscape|horizontal","16:9"),("square","1:1")]:
    rule("output_size",RATIO_PREFIX+r"(?:%s)"%name+RATIO_SUFFIX,list(PRESETS[label]))
rule("output_size",RATIO_PREFIX+r"(\d{1,5})\s*x\s*(\d{1,5})(?:\s*(?:px|pixels))?"+RATIO_SUFFIX,
     lambda m:[int(m.group(1)),int(m.group(2))])

rule("threshold",r"(?:flexible(?: subject)? (?:coverage|visibility)|(?:at least |minimum |retain |keep )?65\s*%(?: (?:subject )?(?:coverage|visibility))?)",.65)
rule("threshold",r"(?:balanced(?: subject)? (?:coverage|visibility)|(?:at least |minimum |retain |keep )?85\s*%(?: (?:subject )?(?:coverage|visibility))?)",.85)
rule("threshold",r"(?:strict(?: subject)? (?:coverage|visibility)|(?:at least |minimum |retain |keep )?100\s*%(?: (?:subject )?(?:coverage|visibility))?|keep the (?:entire|whole) subject(?: visible)?)",1.0)
rule("alpha",r"very smooth(?: camera(?: movement| motion)?)?",.05)
rule("alpha",r"(?:smooth(?: camera(?: movement| motion)?)?|smooth camera tracking)",.1)
rule("alpha",r"(?:responsive camera(?: movement| motion)?|more responsive camera(?: movement| motion)?)",.35)
rule("alpha",r"(?:alpha|camera responsiveness)\s*(?:=|of|:)?\s*(0?\.\d{1,2}|1(?:\.0{1,2})?)",lambda m: float(m.group(1)))
rule("min_run",r"(?:minimum crop interval|min(?:imum)?[- ]run)\s*(?:=|of|:)?\s*(\d{1,3})(?: frames?)?",lambda m:int(m.group(1)))

rule("fallback",r"(?:allow (?:blurred fit|fit with blur|blurred background) fallback|(?:use )?blur(?:red background)? (?:only )?(?:when|if) (?:the )?crop(?:ping)? (?:is infeasible|is impossible|fails)|blur background if needed)",True)
rule("fallback",r"(?:no background effect(?:s)?|no (?:background )?blur|without (?:background )?blur|(?:do not|don't|never) allow (?:blurred fit|fit with blur) fallback|no (?:blurred fit|blur) fallback|crop only)",False)
rule("layout",r"(?:crop[- ]first tracking|continuous crop tracking)","crop_first")
rule("layout",r"(?:mixed layout(?:s)?|allow mixed layout(?:s)?|mixed layout transitions)","mixed")
rule("layout",r"(?:scene[- ]hold(?: layout)?|hold one layout per scene|keep one layout per scene)","scene_hold")
rule("normalize",r"(?:normalize (?:the |this )?(?:video |input )?to 30 fps|create a 30 fps working copy|use a 30 fps working copy)",True)
rule("normalize",r"(?:keep (?:the )?(?:original|source) (?:fps|frame rate)|preserve (?:the )?(?:original|source) (?:fps|frame rate)|no (?:fps )?normalization|do not normalize(?: the video)?)",False)
rule("target",r"(?:track|follow|focus on|keep in view) (?:the )?(?:main|primary) (?:person|subject)","main")
rule("target",r"automatically select (?:the )?(?:main|primary) (?:subject|person)","main")
rule("composition",r"(?:a )?single[- ]subject (?:crop(?:ping)?|layout)","single")
rule("composition",r"(?:track (?:the )?two (?:people|persons)|group crop|multi[- ]subject crop|two[- ]person crop)","group")
rule("composition",r"(?:split[- ]screen(?: layout)?|two[- ]person split[- ]screen)","split")
rule("composition",r"(?:fit (?:the )?full source with blur|full[- ]source blurred fit|fit with blur)","fit_blur")
rule("composition",r"(?:fit (?:the )?full source with black bars|full[- ]source black fit|fit with black bars)","fit_black")
rule("effect",r"(?:blur background using (?:a )?(?:subject )?box mask|box[- ]mask background blur|bounding[- ]box background blur)","box_blur")
rule("effect",r"(?:blur background using sam|sam background blur|segmentation background blur)","sam_blur")
rule("effect",r"(?:no foreground blur|no subject mask effect)","none")
rule("target",r'(?:track|follow|focus on|keep in view) (?:the |a )?(?:person|man|subject) described as "([^"]{10,160})"',
     lambda m:"description:"+m.group(1).strip())
for color in COLORS:
    rule("target",rf"(?:track|follow|focus on|keep in view) (?:the |a )?person (?:wearing|in) (?:a )?{color} shirt",color+"_shirt")
rule("target",r"(?:track|follow|focus on|keep in view) (?:the |a )?person holding (?:a )?(?:mobile |cell )?phone","holding_phone")
rule("target",r"(?:track|follow|focus on|keep in view) (?:the |a )?person sitting on (?:a |the )?bench","sitting_bench")
rule("audio",r"(?:keep|preserve|retain) (?:the )?(?:original |source )?audio","preserve_if_present")

# Separators are not semantic commands. "or", "not", unrecognized adjectives,
# names, negation scopes and arbitrary filler are deliberately never ignored.
CONNECTOR=re.compile(r"(?:\s*[,;.]+\s*(?:(?:and|with|using|in|into|to|as)\s+)?|\s+(?:and|with|using|in|into|to|as)\s+|\s+)")
TRAILING=re.compile(r"[.!?\s]*$")

def parse_instruction(instruction):
    if not isinstance(instruction,str) or not instruction.strip():
        raise ValueError("Enter a reframing instruction.")
    if len(instruction)>MAX_INSTRUCTION_LENGTH:
        raise ValueError(f"Instruction is limited to {MAX_INSTRUCTION_LENGTH} characters.")
    text=re.sub(r"\s+"," ",instruction.strip().lower().replace("×","x").replace("’","'").replace("–","-"))
    if text.startswith("please "):text=text[7:]
    pos=0;found={}
    while pos<len(text):
        if TRAILING.fullmatch(text[pos:]):break
        matches=[]
        for key,pattern,value in RULES:
            m=pattern.match(text,pos)
            if m is not None:matches.append((m.end(),key,value,m))
        if not matches:
            raise ValueError("Unsupported or ambiguous phrase near: "+repr(text[pos:pos+90])+
                             ". Use a supported format, supported visual target, coverage, smoothing or explicit fallback.")
        end,key,val,m=max(matches,key=lambda x:x[0])
        value=val(m) if callable(val) else val
        # The web slider has 0.05 increments. Avoid UI rounding that changes a reviewed prompt.
        if key=="alpha" and abs(value*20-round(value*20))>1e-9:
            raise ValueError("Instruction alpha must use 0.05 increments (0.05 to 1.00).")
        if key in found and found[key]!=value:
            raise ValueError(f"Conflicting instructions for {key.replace('_',' ')}.")
        found[key]=value
        pos=end
        if TRAILING.fullmatch(text[pos:]):break
        join=CONNECTOR.match(text,pos)
        if not join or join.end()==len(text):
            raise ValueError("Incomplete or unsupported instruction after "+repr(text[max(0,end-30):end])+".")
        pos=join.end()
    if not found:raise ValueError("Enter at least one supported instruction.")
    config=default_config()
    for key in config:
        if key in found:config[key]=found[key]
    if config["layout"]=="crop_first" and "min_run" not in found:
        config["min_run"]=1
    if re.search(r"\b(?:no background effects?|no (?:background )?blur|without (?:background )?blur)\b",text):
        if config["effect"]!="none" or config["composition"]=="fit_blur":
            raise ValueError("No-background-blur instruction conflicts with requested blur.")
    if "crop only" in text and config["composition"].startswith("fit_"):
        raise ValueError("Crop-only instruction conflicts with full-source fit.")
    config=validate_config(config)
    return dict(parser_version=VERSION,config=config,
                explicit_fields=sorted(k for k in found if k in config),
                defaulted_fields=sorted(k for k in config if k not in found),
                subject_selection=config["target"],
                audio="preserve_if_present",
                explicit_intents=sorted(k for k in found if k not in config),
                instruction_sha256=sha256(instruction.encode("utf-8")).hexdigest(),
                semantic_agent_executed=False)

def review_submission(config, mode, instruction):
    """The server never accepts an instruction whose submitted settings disagree."""
    config=validate_config(config)
    if mode=="manual":
        if instruction is not None:
            raise ValueError("Manual mode cannot also contain a text instruction.")
        return {"input_mode":"manual"}
    if mode!="instruction":
        raise ValueError("Unsupported input mode.")
    parsed=parse_instruction(instruction)
    if parsed["config"]!=config:
        raise ValueError("Settings do not match the instruction. Interpret it again before generating.")
    return {"input_mode":"instruction",**{k:v for k,v in parsed.items() if k!="config"}}
