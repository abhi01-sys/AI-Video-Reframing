"use strict";
const $=id=>document.getElementById(id);
let sourceFile=null,sourceUrl=null,jobId=null,jobState=null,pollTimer=null,backendReady=false,busy=false,modelReady=false,ffmpegReady=false,clipReady=false,samReady=false,healthKnown=false;
let reviewed=null,parsing=false,parseNonce=0,restoredJob=false;
const drop=$("dropzone"),file=$("file"),generate=$("generate");
drop.tabIndex=0;
drop.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();file.click();}});
function setError(message=""){ $("error").hidden=!message; $("error").textContent=message; }
async function api(url,options){
  const response=await fetch(url,options);
  let data=null;try{data=await response.json();}catch{}
  if(!response.ok){const err=new Error(data?.detail?(typeof data.detail==="string"?data.detail:JSON.stringify(data.detail)):`Request failed (${response.status})`);err.status=response.status;throw err;}
  return data;
}
const PRESETS=["1080x1920","1920x1080","1080x1080","1080x1350"];
function selectedSize(){
  if($("format").value!=="custom")return $("format").value.split("x").map(Number);
  return [Number($("output-width").value),Number($("output-height").value)];
}
function validSize([w,h]){
  return [w,h].every(n=>Number.isInteger(n)&&n>=64&&n<=1920&&n%2===0)&&w*h<=2073600;
}
function ratioLabel(w,h){
  let a=w,b=h;
  while(b){const r=a%b;a=b;b=r;}
  return (w/a)+":"+(h/a);
}
function drawFormat([w,h]){
  const r=ratioLabel(w,h);
  $("result-ratio").textContent=r;
  $("format-badge").textContent=r+" · "+w+" × "+h;
  $("output-frame").style.aspectRatio=w+" / "+h;
  $("output-frame").style.width="min(100%, "+Math.min(480,Math.round(448*w/h))+"px)";
  $("format-outline").style.width=Math.round(86*Math.min(1,w/h))+"px";
  $("format-outline").style.height=Math.round(86*Math.min(1,h/w))+"px";
}
function updateFormat(){
  const custom=$("format").value==="custom";
  $("custom-dimensions").hidden=!custom;
  const size=selectedSize(),valid=validSize(size);
  $("format-error").hidden=valid;
  $("format-error").textContent=valid?"":"Enter even dimensions within the stated limits.";
  if(valid)drawFormat(size);
  refreshControls();
}
function restoreFormat(size){
  if(!validSize(size))return;
  const key=size.join("x");
  $("format").value=PRESETS.includes(key)?key:"custom";
  if(!PRESETS.includes(key)){
    $("output-width").value=size[0];$("output-height").value=size[1];
  }
  updateFormat();
}
const FIELD_LABELS={composition:"composition",effect:"effect",target:"subject target",output_size:"format",threshold:"coverage",alpha:"camera responsiveness",min_run:"minimum crop interval",fallback:"blur permission",layout:"layout transitions",normalize:"source FPS"};
function promptMode(){return $("mode").value==="instruction";}
function reviewReady(){return reviewed!==null&&reviewed.text===$("instruction").value;}
function selectedTarget(){
  return $("target").value==="description"?"description:"+$("description").value.trim().toLowerCase():$("target").value;
}
function applyConfig(c){
  // Match the existing option values by number (.65 versus 0.65).
  for(const opt of $("threshold").options)if(Number(opt.value)===c.threshold)$("threshold").value=opt.value;
  $("composition").value=c.composition||"single";$("effect").value=c.effect||"none";
  const t=c.target||"main";
  $("target").value=t.startsWith("description:")?"description":t;
  $("description").value=t.startsWith("description:")?t.slice(12):"";
  $("alpha").value=String(c.alpha);$("alpha-value").textContent=Number(c.alpha).toFixed(2);
  $("min-run").value=c.min_run;
  $("fallback").checked=c.fallback;$("layout").value=c.layout;$("normalize").checked=c.normalize;
  restoreFormat(c.output_size);
}
function interpretationError(message=""){
  $("instruction-error").hidden=!message;$("instruction-error").textContent=message;
}
function invalidateReview(){
  parseNonce++;parsing=false;reviewed=null;
  $("review").hidden=true;interpretationError();refreshControls();
}
function modeChanged(){
  invalidateReview();
  $("instruction-panel").hidden=!promptMode();
  $("settings-label").textContent=promptMode()?"Interpreted settings":"Manual settings";
  $("settings-hint").textContent=promptMode()?"Interpret a prompt to set these values.":"Adjust the values below.";
  refreshControls();
}
function displayReview(c,result,restored=false){
  $("review").hidden=false;
  $("review-heading").textContent=restored?"Previous job settings":"Review before generating";
  $("review-summary").textContent=
    ratioLabel(...c.output_size)+" · "+c.output_size.join(" × ")+"\n"+
    Math.round(c.threshold*100)+"% coverage · camera "+Number(c.alpha).toFixed(2)+"\n"+
    (c.fallback?"Blurred fit permitted":"No background fallback")+" · "+(c.layout==="crop_first"?"Crop-first tracking":c.layout==="mixed"?"Mixed layout":"Scene hold")+"\n"+
    (c.normalize?"30 FPS working copy":"Original source FPS")+" · preserve source audio if present";
  $("review-summary").textContent+="\n"+(c.composition||"single").replace("_"," ")+" · effect: "+(c.effect||"none").replace("_"," ");
  if(c.layout==="crop_first")$("review-summary").textContent+="\nShort gaps estimated; longer gaps block. Flexible/balanced coverage is best-effort.";
  $("review-defaults").textContent=(result.defaulted_fields?.length?"Defaults used: "+result.defaulted_fields.map(x=>FIELD_LABELS[x]||x).join(", ")+". ":"")+
    "Target: "+(c.target?.startsWith("description:")?c.target.slice(12):($("target").selectedOptions?.[0]?.textContent||c.target||"main"))+". Scene-local evidence; not identity recognition.";
  $("settings-hint").textContent=restored?"Settings used by the previous job.":"Confirm the settings below, then generate. Change the prompt or switch to manual mode to edit.";
}
async function interpret(){
  if($("interpret").disabled)return;
  const text=$("instruction").value,nonce=++parseNonce;
  reviewed=null;parsing=true;$("review").hidden=true;interpretationError();refreshControls();
  try{
    const result=await api("/api/instructions/parse",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({instruction:text})});
    if(nonce!==parseNonce||!promptMode()||text!==$("instruction").value)return;
    applyConfig(result.config);
    reviewed={text,result};
    displayReview(result.config,result);
  }catch(e){if(nonce===parseNonce)interpretationError(e.message);}
  finally{if(nonce===parseNonce){parsing=false;refreshControls();}}
}
function combinationError(){
  const c=$("composition").value||"single", e=$("effect").value||"none";
  if(c!=="single"&&$("target").value!=="main"&&$("target").value!=="")return "Semantic target selection requires single-subject crop.";
  if(e!=="none"&&(!["single","group"].includes(c)||$("fallback").checked))return "Foreground blur requires single/group crop without fallback.";
  if(c.startsWith("fit_")&&($("fallback").checked||$("layout").value!=="mixed"))return "Full-source fit uses mixed layout without fallback.";
  if($("target").value==="description"&&($("description").value.trim().length<10||$("description").value.trim().length>160||$("description").value.includes('"')))return "Enter an appearance description (10–160 characters, no quotation marks).";
  if($("layout").value==="scene_hold"&&!$("fallback").checked)return "Scene-hold requires explicit blurred-fit permission.";
  if($("layout").value==="crop_first"&&(c!=="single"||e!=="none"||$("fallback").checked||Number($("min-run").value)!==1))return "Crop-first requires single crop, no effects or fallback and a 1-frame minimum.";
  return "";
}
function refreshControls(){
  const running=jobState==="queued"||jobState==="processing";
  const complete=jobState==="completed";
  const locked=running||complete, isPrompt=promptMode();
  const needsTrack=!( $("composition").value||"single").startsWith("fit_");
  const needsClip=["holding_phone","sitting_bench","description"].includes($("target").value), needsSam=$("effect").value==="sam_blur";
  backendReady=healthKnown&&ffmpegReady&&(!needsTrack||modelReady)&&(!needsClip||clipReady)&&(!needsSam||samReady);
  const health=$("health");
  health.textContent=!healthKnown?"Checking backend…":!ffmpegReady?"FFmpeg / FFprobe required":needsTrack&&!modelReady?"Local YOLO weights required":needsClip&&!clipReady?"Local CLIP model required":needsSam&&!samReady?"Local SAM weights required":busy?"Processing":"Backend ready";
  health.classList.toggle("ready",backendReady&&!busy);
  const combo=combinationError();$("composition-error").hidden=!combo;$("composition-error").textContent=combo;
  generate.disabled=!!combo||!sourceFile||!backendReady||busy||locked||!validSize(selectedSize())||(isPrompt&&(!reviewReady()||parsing));
  $("mode").disabled=locked;
  $("instruction").disabled=locked;
  $("sample").disabled=locked;
  $("interpret").disabled=locked||parsing||!$("instruction").value.trim();
  $("interpret").textContent=parsing?"Interpreting…":"Interpret";
  file.disabled=running||complete;
  $("replace").disabled=running||complete;
  drop.tabIndex=file.disabled?-1:0;
  for(const id of ["composition","effect","target","threshold","alpha","min-run","fallback","normalize","format"])$(id).disabled=locked||isPrompt;
  $("layout").disabled=locked||isPrompt;
  $("description-field").hidden=$("target").value!=="description";
  $("description").disabled=locked||isPrompt;
  if($("layout").value==="crop_first")$("min-run").disabled=true;
  for(const id of ["output-width","output-height"])$(id).disabled=locked||isPrompt||$("format").value!=="custom";
}
async function refreshHealth(){
  try{
    const h=await api("/api/health");
    modelReady=h.model_ready;ffmpegReady=h.ffmpeg_ready;clipReady=h.clip_ready;samReady=h.sam_ready;healthKnown=true;busy=h.busy;
  }catch{healthKnown=false;backendReady=false;}
  refreshControls();
}
function choose(f){
  if(file.disabled)return;
  setError();
  if(!f)return;
  if(!f.name.toLowerCase().endsWith(".mp4")){setError("Choose an MP4 video.");return;}
  if(f.size>80*1024*1024){setError("This file exceeds the 80 MB limit.");return;}
  if(!f.size){setError("This file is empty.");return;}
  if(sourceUrl)URL.revokeObjectURL(sourceUrl);
  sourceFile=f;sourceUrl=URL.createObjectURL(f);
  $("source-video").src=sourceUrl;
  $("source-video").onloadedmetadata=()=>{
    const v=$("source-video");
    $("source-meta").textContent=`${v.videoWidth} × ${v.videoHeight} · ${v.duration.toFixed(1)} s`;
    if(v.duration>60){setError("This video exceeds the 60-second CPU limit.");sourceFile=null;refreshControls();}
  };
  $("source-video").onerror=()=>{$("source-meta").textContent="Browser preview unavailable";};
  $("source-preview").hidden=false;drop.hidden=true;
  $("file-info").hidden=false;$("filename").textContent=f.name;
  refreshControls();
}
file.addEventListener("change",()=>choose(file.files[0]));
$("replace").addEventListener("click",()=>{file.value="";file.click();});
for(const name of ["dragover","dragleave","drop"]){
  drop.addEventListener(name,e=>{e.preventDefault();drop.classList.toggle("dragging",name==="dragover");if(name==="drop")choose(e.dataTransfer.files[0]);});
}
$("mode").addEventListener("change",modeChanged);
$("instruction").addEventListener("input",()=>{invalidateReview();$("settings-hint").textContent="Interpret the new prompt to review its settings.";});
$("sample").addEventListener("click",()=>{$("instruction").value="Track the main person in 9:16 with crop-first tracking and responsive camera movement and crop only.";invalidateReview();$("settings-hint").textContent="Interpret the example to review its settings.";});
$("interpret").addEventListener("click",interpret);
for(const id of ["composition","effect","target","threshold"])$(id).addEventListener("change",refreshControls);
$("description").addEventListener("input",refreshControls);
$("min-run").addEventListener("input",refreshControls);
$("layout").addEventListener("change",()=>{
  if($("layout").value==="crop_first"){$("fallback").checked=false;$("min-run").value="1";}
  refreshControls();
});
$("format").addEventListener("change",updateFormat);
for(const id of ["output-width","output-height"])$(id).addEventListener("input",updateFormat);
$("alpha").addEventListener("input",()=>{$("alpha-value").textContent=Number($("alpha").value).toFixed(2);});
$("fallback").addEventListener("change",()=>{if(!$("fallback").checked&&$("layout").value==="scene_hold")$("layout").value="mixed";refreshControls();});
function displayStatus(stage,elapsed,state){
  $("status").hidden=false;$("stage").textContent=stage;
  $("elapsed").textContent=Number.isFinite(elapsed)?`${Math.floor(elapsed/60)}m ${Math.floor(elapsed%60)}s`:"";
  $("status").classList.toggle("done",state==="completed");
  $("spinner").hidden=state==="failed";
}
function clearPreview(){
  $("output-video").pause();$("output-video").removeAttribute("src");$("output-video").load();
  $("output-video").hidden=true;$("output-empty").hidden=false;$("output-actions").hidden=true;$("metrics").hidden=true;
  $("status").hidden=true;
}
function showResult(result){
  const base="/api/jobs/"+encodeURIComponent(jobId);
  $("output-video").src=base+"/video";$("output-video").hidden=false;$("output-empty").hidden=true;
  $("output-actions").hidden=false;$("download-video").href=base+"/video?download=true";$("download-report").href=base+"/report";
  const v=result.media_verification;const counts=result.layout_counts;
  restoreFormat([v.width,v.height]);
  $("frames").textContent=v.frames_verified;
  $("crop").textContent=(counts.single_subject||0)+(counts.group_crop||0)+(counts.split_screen||0);
  $("fit").textContent=(counts.fit_with_blur||0)+(counts.fit_with_black||0);
  $("audio").textContent=v.audio_present?(v.audio_preserved?"Preserved":"Not verified"):"No source audio";
  $("verified").textContent=v.output_video_verified?"Media checks passed":"Verification incomplete";
  $("metric-note").textContent=`${v.width} × ${v.height} · ${v.fps} FPS · ${v.duration_seconds.toFixed(2)} s. ${result.normalized_copy?"Processed a separate normalized source. ":""}Visual quality still requires review.`;
  if(result.crop_tracking_summary){
    const s=result.crop_tracking_summary;
    $("metric-note").textContent+=" Crop-first: "+s.detected_frames+" detected, "+(s.interpolated_frames+s.edge_hold_frames)+" estimated; "+s.detected_below_requested_coverage+" detected frames below requested coverage. Identity not verified.";
  }
  $("metrics").hidden=false;
}
async function poll(){
  if(!jobId)return;
  try{
    const j=await api("/api/jobs/"+encodeURIComponent(jobId));
    jobState=j.state;
    if(j.config)applyConfig(j.config);else if(j.output_size)restoreFormat(j.output_size);
    if(restoredJob&&j.instruction_review){
      restoredJob=false;
      $("mode").value=j.instruction_review.input_mode==="instruction"?"instruction":"manual";
      modeChanged();
      if(promptMode()&&j.config)displayReview(j.config,j.instruction_review,true);
    }
    displayStatus(j.stage,j.elapsed_seconds,j.state);
    if(j.state==="completed"){showResult(j.result);busy=false;refreshControls();refreshHealth();return;}
    if(j.state==="failed"){$("clear-failed").hidden=false;setError(j.error||"Processing failed.");busy=false;refreshControls();refreshHealth();return;}
    refreshControls();pollTimer=setTimeout(poll,1200);
  }catch(e){if(e.status===404){jobId=null;jobState=null;restoredJob=false;sessionStorage.removeItem("reframe_job");$("status").hidden=true;setError("The previous job expired. Choose a video to start again.");refreshHealth();return;}setError(e.message+" — reconnecting to job.");pollTimer=setTimeout(poll,4000);}
}
$("settings").addEventListener("submit",async e=>{
  e.preventDefault();if(generate.disabled)return;
  setError();
  const previousState=jobState;jobState="queued";refreshControls();
  try{
    if(jobId&&previousState==="failed"){await api("/api/jobs/"+encodeURIComponent(jobId),{method:"DELETE"});jobId=null;sessionStorage.removeItem("reframe_job");$("clear-failed").hidden=true;}
    clearPreview();jobState="queued";refreshControls();displayStatus("Uploading video",null,"queued");
    const body=new FormData();
    body.append("video",sourceFile);
    body.append("input_mode",$("mode").value);
    if(promptMode())body.append("instruction",reviewed.text);
    const [width,height]=selectedSize();body.append("output_width",width);body.append("output_height",height);
    body.append("composition",$("composition").value);body.append("effect",$("effect").value);body.append("target",selectedTarget());body.append("threshold",$("threshold").value);body.append("alpha",$("alpha").value);
    body.append("min_run",$("min-run").value);body.append("fallback",$("fallback").checked);
    body.append("layout",$("layout").value);body.append("normalize_input",$("normalize").checked);
    const job=await api("/api/jobs",{method:"POST",body});
    jobId=job.job_id;jobState=job.state;sessionStorage.setItem("reframe_job",jobId);await poll();
  }catch(e){jobState=jobId&&previousState==="failed"?"failed":null;setError(e.message);$("status").hidden=true;await refreshHealth();}
});
async function removeResult(){
  if(!jobId)return;
  try{await api("/api/jobs/"+encodeURIComponent(jobId),{method:"DELETE"});}
  catch(e){setError(e.message);return;}
  clearTimeout(pollTimer);jobId=null;jobState=null;sessionStorage.removeItem("reframe_job");$("clear-failed").hidden=true;clearPreview();setError();await refreshHealth();
}
$("clear").addEventListener("click",removeResult);
$("clear-failed").addEventListener("click",removeResult);
modeChanged();updateFormat();
jobId=sessionStorage.getItem("reframe_job");
if(jobId){restoredJob=true;jobState="processing";refreshControls();poll();}
refreshHealth();setInterval(refreshHealth,10000);
