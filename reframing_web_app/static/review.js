"use strict";
const $=id=>document.getElementById(id);
const STORE="reframe_scene_review_v1";
let jobId=null,metadata=null,anchors=[],activeScene=null,current=null,image=null,loading=false,manual=false,drag=null;
let state="idle",pollTimer=null,requestVersion=0,submitting=false;
const canvas=$("frame-canvas"),ctx=canvas.getContext("2d");
function text(el,value){el.textContent=value;}
function error(message=""){$("review-error").hidden=!message;text($("review-error"),message);}
function status(message=""){$("review-status").hidden=!message;text($("review-status"),message);}
function persist(){try{if(jobId)sessionStorage.setItem(STORE,JSON.stringify({jobId,anchors}));else sessionStorage.removeItem(STORE);}catch{}}
async function api(path,options={}){
  const response=await fetch(path,options);
  let body;try{body=await response.json();}catch{throw new Error("Unexpected server response.");}
  if(!response.ok)throw new Error(typeof body.detail==="string"?body.detail:JSON.stringify(body.detail||body));
  return body;
}
function base(){return "/api/jobs/"+encodeURIComponent(jobId);}
function anchorAt(frame){return anchors.find(a=>a.frame_id===frame);}
function selectedScenes(){return new Set(anchors.map(a=>a.scene_id));}
function makeButton(label,handler,cls="ghost"){
  const b=document.createElement("button");b.type="button";b.className=cls;b.textContent=label;b.addEventListener("click",handler);return b;
}
function setControls(){
  const ready=state==="review_ready"&&!loading&&!submitting;
  $("analyze").disabled=state!=="idle"||submitting;
  $("upload-panel").hidden=state!=="idle";
  $("clear-review").hidden=!jobId;
  $("clear-review").disabled=["queued","processing"].includes(state)||submitting||loading;
  $("review-workspace").hidden=state!=="review_ready";
  $("render-review").disabled=!ready||!metadata||selectedScenes().size!==metadata.scenes.length;
  for(const id of ["previous-frame","next-frame","frame-range","load-frame","manual-box"])$(id).disabled=!ready||!current;
  if(current&&activeScene){
    $("previous-frame").disabled=!ready||current.frame_id<=activeScene.start;
    $("next-frame").disabled=!ready||current.frame_id>=activeScene.end;
  }
  $("remove-current").disabled=!ready||!current||!anchorAt(current.frame_id);
  $("manual-box").setAttribute("aria-pressed",String(manual));canvas.classList.toggle("drawing",manual);
  for(const b of $("scenes").querySelectorAll("button"))b.disabled=!ready;
  // Scene navigation remains usable if a preview fails.
  if(state==="review_ready"&&!loading&&!submitting)for(const b of $("scenes").querySelectorAll("button"))b.disabled=false;
  for(const b of $("references").querySelectorAll("button"))b.disabled=!ready;
  for(const b of $("candidate-buttons").querySelectorAll("button"))b.disabled=!ready||!current;
}
function renderLists(){
  const confirmed=selectedScenes();
  text($("scene-progress"),confirmed.size+"/"+metadata.scenes.length);
  text($("anchor-count"),anchors.length);
  $("scenes").replaceChildren();
  metadata.scenes.forEach(s=>{
    const b=makeButton("",()=>loadScene(s.scene_id),"scene-item");
    b.setAttribute("aria-current",String(activeScene?.scene_id===s.scene_id));
    const title=document.createElement("span");title.textContent="Scene "+s.scene_id;
    const check=document.createElement("span");check.className="check";check.textContent=confirmed.has(s.scene_id)?"Confirmed":"";
    const note=document.createElement("small");note.textContent="Frames "+s.start+"–"+s.end+" · "+s.tracked_frames+" tracked";
    b.append(title,check,note);$("scenes").append(b);
  });
  $("references").replaceChildren();
  if(!anchors.length){const p=document.createElement("small");p.textContent="No references yet."; $("references").append(p);}
  for(const a of [...anchors].sort((a,b)=>a.frame_id-b.frame_id)){
    const row=document.createElement("div");row.className="reference-row";
    const b=makeButton("Scene "+a.scene_id+" · "+(a.kind==="track"?"Track "+a.track_id:"Manual box"),()=>loadScene(a.scene_id,a.frame_id));
    const note=document.createElement("small");note.textContent="Frame "+a.frame_id;
    // Stack label and timestamp without any untrusted HTML.
    const wrap=document.createElement("div");wrap.append(b,note);
    const remove=makeButton("×",()=>removeAnchor(a.frame_id),"ghost remove");remove.setAttribute("aria-label","Remove reference at frame "+a.frame_id);
    row.append(wrap,remove);$("references").append(row);
  }
  text($("gap-hint"),"Short gaps of up to "+metadata.max_gap_frames+" frames are estimated within a scene. Longer gaps need another reference.");
  setControls();
}
function saveAnchor(a){
  anchors=anchors.filter(old=>old.frame_id!==a.frame_id);anchors.push(a);persist();
  manual=false;drag=null;renderLists();renderCandidates();paint();setControls();
}
function removeAnchor(fid){anchors=anchors.filter(a=>a.frame_id!==fid);persist();renderLists();renderCandidates();paint();}
function selectTrack(id){
  if(!current||loading||submitting||state!=="review_ready")return;
  if(!current.detections.some(d=>d.track_id===id))return;
  saveAnchor({scene_id:current.scene_id,frame_id:current.frame_id,kind:"track",track_id:id});
}
function renderCandidates(){
  $("candidate-buttons").replaceChildren();
  if(!current)return;
  const selected=anchorAt(current.frame_id);
  for(const d of current.detections){
    const b=makeButton("Track "+d.track_id+" · "+Math.round(d.confidence*100)+"%",()=>selectTrack(d.track_id));
    if(selected?.kind==="track"&&selected.track_id===d.track_id)b.classList.add("selected");
    $("candidate-buttons").append(b);
  }
  if(!current.detections.length){const p=document.createElement("small");p.textContent="No tracked boxes in this frame. Draw a manual box around the visible person."; $("candidate-buttons").append(p);}
  setControls();
}
function rect(b,color,label){
  const sx=canvas.width/current.width,sy=canvas.height/current.height;
  const x=b[0]*sx,y=b[1]*sy,w=(b[2]-b[0])*sx,h=(b[3]-b[1])*sy;
  ctx.strokeStyle=color;ctx.lineWidth=Math.max(2,canvas.width/400);ctx.strokeRect(x,y,w,h);
  if(label){
    ctx.font="bold "+Math.max(12,Math.round(canvas.width/65))+"px system-ui";
    const t=ctx.measureText(label).width;const top=Math.max(0,y-22);
    ctx.fillStyle=color;ctx.fillRect(x,top,t+10,22);ctx.fillStyle="#101820";ctx.fillText(label,x+5,top+16);
  }
}
function paint(){
  if(!current||!image)return;
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  const a=anchorAt(current.frame_id);
  for(const d of current.detections)rect(d.bbox,a?.kind==="track"&&a.track_id===d.track_id?"#83e2c0":"#74c8ff","Track "+d.track_id);
  if(a?.kind==="manual")rect(a.bbox,"#ffd180","Manual reference");
  if(drag)rect(sortedBox(drag.start,drag.end),"#ffd180","");
}
function sortedBox(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];}
function point(e){
  const r=canvas.getBoundingClientRect();
  return [Math.max(0,Math.min(current.width,Math.round((e.clientX-r.left)/r.width*current.width))),
          Math.max(0,Math.min(current.height,Math.round((e.clientY-r.top)/r.height*current.height)))];
}
canvas.addEventListener("pointerdown",e=>{
  if(!current||loading||submitting||state!=="review_ready")return;
  const p=point(e);
  if(manual){drag={start:p,end:p};canvas.setPointerCapture(e.pointerId);paint();return;}
  const hits=current.detections.filter(d=>d.bbox[0]<=p[0]&&p[0]<=d.bbox[2]&&d.bbox[1]<=p[1]&&p[1]<=d.bbox[3]);
  if(hits.length===1)selectTrack(hits[0].track_id);
  else if(hits.length>1)text($("frame-hint"),"Overlapping boxes: choose the desired Track button below.");
});
canvas.addEventListener("pointermove",e=>{if(drag){drag.end=point(e);paint();}});
canvas.addEventListener("pointerup",e=>{
  if(!drag||!current)return;
  const b=sortedBox(drag.start,point(e));drag=null;
  if(b[2]-b[0]<2||b[3]-b[1]<2){text($("frame-hint"),"Drag a larger rectangle around the subject.");paint();return;}
  saveAnchor({scene_id:current.scene_id,frame_id:current.frame_id,kind:"manual",bbox:b});
  text($("frame-hint"),"Manual reference saved. Add another frame if the track gap is long.");
});
canvas.addEventListener("pointercancel",()=>{drag=null;paint();});
async function loadScene(sid,frame){
  if(loading||!metadata||state!=="review_ready")return;
  const s=metadata.scenes.find(x=>x.scene_id===sid);if(!s)return;
  activeScene=s;$("frame-range").min=s.start;$("frame-range").max=s.end;
  text($("scene-heading"),"Scene "+sid);
  await loadFrame(frame??s.preview_frame);
}
async function loadFrame(fid){
  if(!activeScene||loading||state!=="review_ready")return;
  fid=Math.min(activeScene.end,Math.max(activeScene.start,Number(fid)));
  if(!Number.isInteger(fid))return;
  loading=true;current=null;image=null;manual=false;drag=null;const version=++requestVersion;
  canvas.hidden=true;$("frame-empty").hidden=false;text($("frame-empty"),"Loading frame…");
  text($("frame-label"),"Frame "+fid);text($("frame-evidence"),"");
  $("frame-range").value=fid;renderLists();renderCandidates();
  try{
    const data=await api(base()+"/review/frame/"+fid);
    const im=new Image();im.src="data:image/jpeg;base64,"+data.jpeg;await im.decode();
    if(version!==requestVersion)return;
    if(data.frame_id!==fid||data.scene_id!==activeScene.scene_id)throw new Error("Frame response mismatch.");
    current=data;image=im;canvas.width=im.naturalWidth;canvas.height=im.naturalHeight;
    canvas.hidden=false;$("frame-empty").hidden=true;
    text($("frame-label"),"Frame "+fid+" · "+(fid/metadata.fps).toFixed(2)+" s");
    text($("frame-evidence"),data.detections.length+" tracked box"+(data.detections.length===1?"":"es"));
    text($("frame-hint"),"Select the subject’s box or draw a manual reference. New track references switch at their selected frame.");
    paint();
  }catch(e){if(version===requestVersion){text($("frame-empty"),e.message+" Select the scene again to retry.");}}
  finally{if(version===requestVersion){loading=false;renderCandidates();setControls();}}
}
$("manual-box").addEventListener("click",()=>{
  if(!current||loading)return;manual=!manual;drag=null;
  text($("frame-hint"),manual?"Drag a rectangle covering the desired person on the video frame.":"Select a tracked candidate or draw a manual reference.");
  setControls();paint();
});
$("remove-current").addEventListener("click",()=>{if(current)removeAnchor(current.frame_id);});
$("previous-frame").addEventListener("click",()=>{if(current)loadFrame(current.frame_id-1);});
$("next-frame").addEventListener("click",()=>{if(current)loadFrame(current.frame_id+1);});
$("frame-range").addEventListener("input",()=>{if(current)text($("frame-label"),"Showing frame "+current.frame_id+" · load frame "+$("frame-range").value);});
$("frame-range").addEventListener("change",()=>loadFrame($("frame-range").value));
$("load-frame").addEventListener("click",()=>loadFrame($("frame-range").value));
async function showReview(){
  metadata=await api(base()+"/review");
  anchors=anchors.filter(a=>metadata.scenes.some(s=>s.scene_id===a.scene_id&&a.frame_id>=s.start&&a.frame_id<=s.end));
  renderLists();status("Review each scene and confirm the desired target. Sources expire after one hour of waiting.");
  if(!activeScene){
    const s=metadata.scenes.find(s=>!selectedScenes().has(s.scene_id))||metadata.scenes[0];await loadScene(s.scene_id);
  }
}
function showResult(r){
  $("result-panel").hidden=false;$("review-result").src=base()+"/video";
  $("review-download").href=base()+"/video?download=true";$("review-report").href=base()+"/report";
  const v=r.media_verification,s=r.crop_tracking_summary;
  text($("result-format"),v.width+" × "+v.height+" · "+v.frames_verified+" frames");
  $("review-metrics").replaceChildren();
  for(const [label,value] of [["Actual crop frames",r.layout_counts.single_subject],["Detected frames",s.detected_frames],["Manual references",s.manual_anchor_frames],["Estimated frames",s.interpolated_frames+s.edge_hold_frames],["Below requested coverage",s.detected_below_requested_coverage+s.reviewed_or_estimated_below_requested_coverage],["Audio",v.audio_present?(v.audio_preserved?"Preserved":"Not verified"):"No source audio"]]){
    const d=document.createElement("div"),l=document.createElement("small"),n=document.createElement("strong");
    l.textContent=label;n.textContent=value;d.append(l,n);$("review-metrics").append(d);
  }
}
async function poll(){
  if(!jobId)return;
  try{
    const j=await api(base());state=j.state;status(j.stage);setControls();
    if(state==="review_ready"){await showReview();return;}
    if(state==="completed"){showResult(j.result);return;}
    if(state==="failed"){error(j.error||"Processing failed.");return;}
    pollTimer=setTimeout(poll,1200);
  }catch(e){error(e.message);if(jobId&&["queued","processing"].includes(state))pollTimer=setTimeout(poll,2500);}
}
$("upload-form").addEventListener("submit",async e=>{
  e.preventDefault();if(submitting||state!=="idle")return;
  const file=$("review-video").files[0];if(!file)return;
  error();submitting=true;setControls();status("Uploading source video…");
  const [w,h]=$("review-format").value.split("x"),data=new FormData();
  data.append("video",file);data.append("review_mode","true");data.append("input_mode","manual");
  data.append("target","main");data.append("composition","single");data.append("effect","none");
  data.append("layout","crop_first");data.append("fallback","false");data.append("min_run","1");
  data.append("threshold",$("review-coverage").value);data.append("alpha",$("review-alpha").value);
  data.append("output_width",w);data.append("output_height",h);data.append("normalize_input",String($("review-normalize").checked));
  try{
    const j=await api("/api/jobs",{method:"POST",body:data});jobId=j.job_id;state=j.state;anchors=[];persist();
    submitting=false;setControls();await poll();
  }catch(e){error(e.message);status("");}
  finally{submitting=false;setControls();}
});
$("render-review").addEventListener("click",async()=>{
  if(!metadata||state!=="review_ready"||loading||submitting||selectedScenes().size!==metadata.scenes.length)return;
  error();submitting=true;setControls();status("Validating against source tracking…");
  try{
    const j=await api(base()+"/review/render",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({source_sha256:metadata.source_sha256,anchors})});
    state=j.state;submitting=false;setControls();await poll();
  }catch(e){
    error(e.message);status("Review your references and try again.");
    submitting=false;setControls();
    const match=e.message.match(/Scene (\d+).*near frame (\d+)/);
    if(match)await loadScene(Number(match[1]),Number(match[2]));
  }finally{submitting=false;setControls();}
});
$("clear-review").addEventListener("click",async()=>{
  if(!jobId||submitting||loading)return;
  error();
  try{await api(base(),{method:"DELETE"});}catch(e){if(!/expired|not found/i.test(e.message)){error(e.message);return;}}
  clearTimeout(pollTimer);jobId=null;metadata=null;anchors=[];activeScene=null;current=null;image=null;state="idle";persist();
  $("review-result").pause();$("review-result").removeAttribute("src");$("result-panel").hidden=true;
  $("review-video").value="";status("");setControls();
});
try{
  const stored=JSON.parse(sessionStorage.getItem(STORE)||"null");
  if(stored&&typeof stored.jobId==="string"&&Array.isArray(stored.anchors)){
    jobId=stored.jobId;anchors=stored.anchors;state="restoring";setControls();poll();
  }else setControls();
}catch{setControls();}
