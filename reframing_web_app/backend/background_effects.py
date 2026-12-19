"""Box-mask and optional local SAM foreground blur, never a silent substitution."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageChops, ImageOps
from .policy_geometry_validator import require,box

MAX_SAM_FRAMES=90

def full_fit_black(image,size):
    fitted=ImageOps.contain(image,size,Image.Resampling.BILINEAR)
    canvas=Image.new("RGB",size,(0,0,0))
    canvas.paste(fitted,((size[0]-fitted.width)//2,(size[1]-fitted.height)//2))
    return canvas

def box_mask(image,boxes):
    mask=Image.new("L",image.size,0);draw=ImageDraw.Draw(mask)
    for b in boxes:
        x,y,r,bot=box(b,image.size,"foreground bbox")
        draw.rectangle((x,y,r-1,bot-1),fill=255)
    return mask

class LocalSAM:
    def __init__(self,weights):
        require(weights is not None and Path(weights).is_file(),"Set REFRAMING_SAM_PATH to local SAM weights.")
        from ultralytics import SAM
        self.model=SAM(str(weights))
    def __call__(self,image,boxes):
        import numpy as np
        # Ultralytics accepts an OpenCV-style BGR numpy image, and XYXY bounding boxes.
        rgb=np.asarray(image)
        results=self.model.predict(source=rgb[:,:,::-1].copy(),bboxes=boxes,device="cpu",verbose=False)
        require(len(results)==1 and results[0].masks is not None,"SAM returned no mask")
        masks=results[0].masks.data
        require(len(masks)==len(boxes),"SAM mask count differs from selected subjects")
        union=Image.new("L",image.size,0)
        for idx,b in enumerate(boxes):
            arr=(masks[idx].detach().cpu().numpy()>0.5).astype("uint8")*255
            mask=Image.fromarray(arr).resize(image.size,Image.Resampling.NEAREST)
            # Check that a real foreground region exists for each prompt.
            mask=ImageChops.multiply(mask,box_mask(image,[b]))
            require(mask.getbbox() is not None,"SAM returned empty foreground")
            union=ImageChops.lighter(union,mask)
        return union

def foreground_blur(image,boxes,effect,segmenter=None):
    require(boxes and all(b is not None for b in boxes),"Foreground effect requires subject geometry")
    if effect=="box_blur":mask=box_mask(image,boxes)
    elif effect=="sam_blur":
        require(segmenter is not None,"SAM model required")
        mask=segmenter(image,boxes)
        require(isinstance(mask,Image.Image) and mask.mode=="L" and mask.size==image.size and mask.getbbox(),
                "Invalid segmentation mask")
    else:raise ValueError("Unknown foreground effect")
    w,h=image.size
    blur=image.resize((max(1,w//8),max(1,h//8)),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(4)).resize(image.size,Image.Resampling.BILINEAR)
    return Image.composite(image,blur,mask.filter(ImageFilter.GaussianBlur(2)))
