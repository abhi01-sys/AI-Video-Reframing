"""Bridge existing unified_scene_metadata.json into the source-bound tracking interface.

The original metadata has no embedded source hash; explicit association is required and recorded.
The metadata's primary objects are exported as optional scene overrides, not an inferred active speaker.
"""
import argparse
from pathlib import Path
from fractions import Fraction
from .tracking_cache import video_description,validate_cache,load,save_new,SCHEMA
from .media import sha256
from .policy_geometry_validator import require,box

def convert(metadata,source_info,metadata_hash):
    vi=metadata["video_info"];n=source_info["total_frames"];w,h=source_info["width"],source_info["height"]
    require((vi["width"],vi["height"],vi["total_frames"])==(w,h,n)
            and abs(float(vi["fps"])-float(Fraction(source_info["fps"])))<1e-4,
            "Legacy metadata dimensions/timeline mismatch")
    rows=[];selection={};track_map={};last=0
    for expected_sid,s in enumerate(metadata["scenes"],1):
        sid=s["scene_id"];a,b=s["start_frame"],s["end_frame"]
        require(sid==expected_sid and a==last and type(b) is int and a<b<=n,"Legacy scene boundary mismatch")
        last=b
        byframe={i:[] for i in range(a,b)}
        for obj in s["persistent_objects"]:
            if obj.get("label")!="person":continue
            oid=obj["object_id"]; key=(sid,oid)
            require(key not in track_map,"Duplicate legacy object")
            tid=len(track_map)+1;track_map[key]=tid
            require(isinstance(obj.get("trajectory"),list),"Missing legacy person trajectory")
            used=set()
            for obs in obj["trajectory"]:
                i=obs["frame_id"]
                require(type(i) is int and a<=i<b and i not in used,"Invalid legacy frame observation")
                used.add(i); bb=list(box(obs["bbox"],(w,h),"legacy bbox"))
                byframe[i].append(dict(track_id=tid,bbox=bb,confidence=obs["confidence"]))
        if (sid,s.get("primary_object")) in track_map: selection[str(sid)]=track_map[(sid,s["primary_object"])]
        for i in range(a,b):rows.append(dict(frame_id=i,scene_id=sid,detections=byframe[i]))
    require(last==n,"Legacy timeline not complete")
    cache=dict(schema=SCHEMA,**source_info,detector=dict(name="legacy_unified_metadata_adapter",
                metadata_sha256=metadata_hash,original_source_hash_embedded=False,
                source_association="explicit user-supplied source hash and matching timeline; not historical provenance verification",
                original_track_ids_scene_local=True),frames=rows,tracking_seconds=None)
    return validate_cache(cache,source_info),dict(schema="reframe-selection-v1",source_sha256=source_info["source_sha256"],
        scene_tracks=selection,source="legacy_metadata_primary_objects")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",required=True,type=Path)
    p.add_argument("--metadata",required=True,type=Path);p.add_argument("--expected-source-sha256",required=True)
    p.add_argument("--cache-dir",required=True,type=Path);p.add_argument("--selection-output",required=True,type=Path)
    a=p.parse_args()
    info=video_description(a.source);require(info["source_sha256"]==a.expected_source_sha256.lower(),"Expected source SHA256 mismatch")
    digest=sha256(a.metadata);cache,selection=convert(load(a.metadata),info,digest)
    require(sha256(a.metadata)==digest,"Metadata changed during conversion")
    path=a.cache_dir/f"{info['source_sha256']}.json"
    require(not path.exists() and not a.selection_output.exists(),"New output paths required")
    save_new(path,cache);save_new(a.selection_output,selection)
    print({"cache":str(path),"selection":str(a.selection_output),"frames":len(cache["frames"]),"original_source_identity_verified":False})
if __name__=="__main__": main()
