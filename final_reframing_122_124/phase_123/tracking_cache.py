"""Source-bound detector cache, one inference pass per clip, with an external-cache interface."""
import json
import math
import os
import queue
from tempfile import NamedTemporaryFile, gettempdir
from threading import Event, Thread
from pathlib import Path
from time import perf_counter, monotonic, sleep
from .media import sha256, inspect_video
from .policy_geometry_validator import require, box

SCHEMA="reframe-tracks-v1"

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def save_new(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f: json.dump(data,f,indent=2,allow_nan=False)

def video_description(source):
    before=sha256(source); info=inspect_video(source)
    require(sha256(source)==before,"Source changed during probe")
    return dict(source_sha256=before,width=info["width"],height=info["height"],
                fps=str(info["fps"]),total_frames=info["frames"])

def validate_cache(cache,source_info):
    require(cache.get("schema")==SCHEMA,"Unsupported tracking cache schema")
    require(all(cache.get(k)==v for k,v in source_info.items()),"Tracking cache does not match source identity or timeline")
    require(isinstance(cache.get("detector"),dict) and bool(cache["detector"].get("name")),
            "Missing detector provenance")
    frames=cache["frames"]; n=source_info["total_frames"]; size=(source_info["width"],source_info["height"])
    require([r["frame_id"] for r in frames]==list(range(n)),"Non-contiguous frame IDs")
    last=0
    for i,row in enumerate(frames):
        scene=row["scene_id"]
        require(type(scene) is int and (scene==last if i and scene==last else scene==last+1),"Invalid scene sequence")
        last=scene
        ids=set()
        for d in row["detections"]:
            tid=d["track_id"]; conf=d["confidence"]
            require(type(tid) is int and tid>=0 and tid not in ids,"Duplicate or invalid track IDs")
            ids.add(tid);box(d["bbox"],size,"detection bbox")
            require(type(conf) in (int,float) and math.isfinite(conf) and 0<=conf<=1,"Invalid confidence")
    return cache

def detect(source, source_info, model_path, cut_threshold=0.30, conf=0.25, imgsz=640):
    """Lazy import: synthetic/cache-based tests do not require YOLO or OpenCV."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(gettempdir()) / "ultralytics"))
    import cv2
    import ultralytics
    from ultralytics import YOLO

    require(0 < cut_threshold <= 1 and 0 < conf <= 1 and imgsz >= 32, "Invalid detector configuration")
    model_path = Path(model_path)
    require(model_path.is_file(), "Local YOLO weights required; model is not downloaded automatically")
    model_digest = sha256(model_path)
    start = perf_counter()
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(source))
    require(cap.isOpened(), "Video decode unavailable")
    w, h = source_info["width"], source_info["height"]
    total = source_info["total_frames"]
    frame_queue = queue.Queue(maxsize=4)
    stop_event = Event()
    sentinel = object()

    def _reader():
        last = None
        try:
            for idx in range(total):
                if stop_event.is_set():
                    return
                ok, im = cap.read()
                require(ok and im.shape == (h, w, 3), f"Source decode failed at frame {idx}")
                thumb = cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA)
                delta = float(cv2.absdiff(last, thumb).mean() / 255) if last is not None else None
                last = thumb
                while not stop_event.is_set():
                    try:
                        frame_queue.put((idx, im, delta), timeout=0.1)
                        break
                    except queue.Full:
                        continue
            if not stop_event.is_set():
                require(not cap.read()[0], "Extra decoded frames")
        except BaseException as exc:
            while not stop_event.is_set():
                try:
                    frame_queue.put(exc, timeout=0.1)
                    return
                except queue.Full:
                    continue
        finally:
            while not stop_event.is_set():
                try:
                    frame_queue.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    continue

    reader = Thread(target=_reader, daemon=True)
    reader.start()
    scene = 0
    rows = []
    try:
        while True:
            item = frame_queue.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            i, im, delta = item
            if delta is None or delta >= cut_threshold:
                scene += 1
            results = model.track(
                im,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                verbose=False,
                device="cpu",
                conf=conf,
                imgsz=imgsz,
            )
            candidates = {}
            for rr in results:
                boxes = rr.boxes
                if boxes is None or boxes.id is None:
                    continue
                xy = boxes.xyxy.cpu().tolist()
                ids = boxes.id.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                for coords, raw_tid, raw_score in zip(xy, ids, scores):
                    x, y, r, b = map(round, coords)
                    x = max(0, min(w, x))
                    r = max(0, min(w, r))
                    y = max(0, min(h, y))
                    b = max(0, min(h, b))
                    if x >= r or y >= b:
                        continue
                    tid = int(raw_tid)
                    score = float(raw_score)
                    prev = candidates.get(tid)
                    if prev is None or score > prev["confidence"]:
                        candidates[tid] = dict(track_id=tid, bbox=[x, y, r, b], confidence=score)
            rows.append(
                dict(
                    frame_id=i,
                    scene_id=scene,
                    detections=sorted(candidates.values(), key=lambda d: d["track_id"]),
                    scene_cut_score=delta,
                )
            )
            if (i + 1) % 60 == 0:
                print(f"Tracking {Path(source).name}: {i + 1}/{total}", flush=True)
    finally:
        stop_event.set()
        reader.join(timeout=2)
        cap.release()
    require(
        sha256(source) == source_info["source_sha256"] and sha256(model_path) == model_digest,
        "Source or model changed during tracking",
    )
    cache = dict(
        schema=SCHEMA,
        **source_info,
        detector=dict(
            name="YOLO + ByteTrack",
            weights_sha256=model_digest,
            ultralytics_version=ultralytics.__version__,
            opencv_version=cv2.__version__,
            tracker="bytetrack.yaml",
            device="cpu",
            conf=conf,
            imgsz=imgsz,
            scene_cut_threshold=cut_threshold,
            scene_detector="64x36 mean absolute BGR difference heuristic",
        ),
        tracking_seconds=perf_counter() - start,
        frames=rows,
    )
    return validate_cache(cache, source_info)

def load_published_cache(path, info, model_path, cut_threshold, wait_seconds=10):
    """Read a complete cache; bounded retry accommodates an older concurrent writer."""
    deadline=monotonic()+wait_seconds
    while True:
        try:
            raw=load(path)
            break
        except (json.JSONDecodeError, UnicodeDecodeError, PermissionError, FileNotFoundError) as exc:
            if monotonic()>=deadline:
                raise ValueError(f"Cache is incomplete or inaccessible: {path}. Wait for other runs to finish; "
                                 "if it remains invalid, preserve it and use a new cache directory.") from exc
            sleep(.25)
    cache=validate_cache(raw,info)
    # External caches remain explicitly identified, not mistaken for fresh YOLO runs.
    if cache["detector"]["name"]=="YOLO + ByteTrack":
        require(Path(model_path).is_file() and sha256(model_path)==cache["detector"]["weights_sha256"]
                and cache["detector"]["scene_cut_threshold"]==cut_threshold
                and cache["detector"]["conf"]==.25 and cache["detector"]["imgsz"]==640,
                "Cache detector configuration mismatch; choose a new cache directory")
    return cache

def publish_cache(path, cache):
    """Publish complete JSON atomically, without overwriting another process's result."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,prefix=".cache-",suffix=".tmp",
                                delete=False) as f:
            tmp=Path(f.name)
            json.dump(cache,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        try:
            if os.name=="nt":
                # Windows rename fails if the destination already exists.
                tmp.rename(path)
            else:
                # Hard-link publication is atomic and fails if another writer won.
                os.link(tmp,path)
            return True
        except FileExistsError:
            return False
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)

def get_cache(source,cache_dir,model_path,cut_threshold=.30):
    cache_dir=Path(cache_dir);info=video_description(source)
    path=cache_dir/f"{info['source_sha256']}.json"
    if path.exists():
        cache=load_published_cache(path,info,model_path,cut_threshold)
        print(f"Reusing validated tracking cache: {path.name}",flush=True)
        return cache,path,True
    cache=detect(source,info,model_path,cut_threshold)
    if publish_cache(path,cache):
        return cache,path,False
    # A concurrent benchmark/integration run published the same cache during inference.
    winner=load_published_cache(path,info,model_path,cut_threshold)
    require(winner["detector"]==cache["detector"],
            "Concurrent cache has different detector provenance; choose a new cache directory")
    print(f"Concurrent tracking cache already saved; reusing validated result: {path.name}",flush=True)
    return winner,path,True

def reference_boxes(cache,external=None):
    """Independent user annotations (if supplied) or a clearly labeled shared tracker proxy."""
    if external is not None:
        require(external.get("schema")=="reframe-reference-v1" and
                external.get("source_sha256")==cache["source_sha256"],"Reference hash mismatch")
        out={}
        for row in external["frames"]:
            i=row["frame_id"]
            require(type(i) is int and 0<=i<cache["total_frames"] and i not in out,"Invalid or duplicate reference frame")
            if row.get("bbox") is not None: out[i]=list(box(row["bbox"],(cache["width"],cache["height"]),"reference"))
        return out,"user_provided_reference_unreviewed"
    # Reference is picked from scene-level tracker evidence. It is NOT independent of adaptive selection.
    from .planning import scene_primary,selected_boxes
    refs=selected_boxes(cache,scene_primary(cache))
    return {i:b for i,b in refs.items() if b is not None},"shared_tracker_proxy"
