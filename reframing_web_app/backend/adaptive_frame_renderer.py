"""121.3.1.3.5.1: Independent RGB frame renderer using Pillow."""
from PIL import Image, ImageFilter
from .policy_geometry_validator import OUTPUT_SIZE, validate_frame, require, size_pair

def fit_with_blur(image, output_size=OUTPUT_SIZE):
    """Cover the canvas with blurred imagery; contain the entire source on top."""
    w,h=image.size; ow,oh=size_pair(output_size,"output size")
    if w*oh>=h*ow:
        bw=max(1,round(h*ow/oh)); x=(w-bw)//2
        bg=image.crop((x,0,x+bw,h))
    else:
        bh=max(1,round(w*oh/ow)); y=(h-bh)//2
        bg=image.crop((0,y,w,y+bh))
    bg=bg.resize((max(1,ow//8),max(1,oh//8)),Image.Resampling.BILINEAR)
    bg=bg.filter(ImageFilter.GaussianBlur(5)).resize((ow,oh),Image.Resampling.BILINEAR)
    scale=min(ow/w,oh/h)
    fw,fh=max(1,round(w*scale)),max(1,round(h*scale))
    fg=image.resize((fw,fh),Image.Resampling.LANCZOS if scale<1 else Image.Resampling.BILINEAR)
    bg.paste(fg,((ow-fw)//2,(oh-fh)//2))
    return bg

def render_frame(image, job, policy, source_size, output_size=OUTPUT_SIZE):
    require(isinstance(image,Image.Image) and image.mode=="RGB" and image.size==tuple(source_size),
            "Expected matching RGB source image")
    validate_frame(job,source_size,policy,output_size)
    if job["decision"]=="abstain":
        raise ValueError("Abstained frame cannot be rendered")
    if job["decision"]=="crop_candidate":
        result=image.crop(tuple(job["viewport"])).resize(tuple(output_size),Image.Resampling.BILINEAR)
    else:
        result=fit_with_blur(image,output_size)
    require(result.mode=="RGB" and result.size==tuple(output_size),"Invalid rendered frame")
    return result
