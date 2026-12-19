"""Opt-in, process-temporary tracking cache retention for repeat local requests."""
from pathlib import Path
from time import time

CACHE_TTL_SECONDS=600
MAX_CACHE_FILES=3
MAX_CACHE_BYTES=64*1024*1024

def prune_tracking_cache(root,now=None):
    root=Path(root)
    if not root.is_dir():return
    now=time() if now is None else now
    entries=[]
    for f in root.rglob("*.json"):
        if not f.is_file() or f.is_symlink():continue
        st=f.stat()
        if now-st.st_mtime>CACHE_TTL_SECONDS or st.st_size>MAX_CACHE_BYTES:f.unlink(missing_ok=True)
        else:entries.append((st.st_mtime,st.st_size,f))
    kept=total=0
    for _,n,f in sorted(entries,key=lambda e:e[0],reverse=True):
        if kept>=MAX_CACHE_FILES or total+n>MAX_CACHE_BYTES:f.unlink(missing_ok=True)
        else:kept+=1;total+=n
    for d in sorted((d for d in root.rglob("*") if d.is_dir() and not d.is_symlink()),key=lambda p:len(p.parts),reverse=True):
        try:d.rmdir()
        except OSError:pass
