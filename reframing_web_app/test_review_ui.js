/* Actual review.js state transitions using a mock DOM/canvas/fetch, not a browser visual test. */
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(path.join(__dirname,"static/review.html"),"utf8");
class Element{
 constructor(tag="div"){this.tag=tag;this.children=[];this.handlers={};this.attributes={};this.value="";this.hidden=false;this.checked=false;this.disabled=false;this.textContent="";this.classList={toggle(){},add(){}};}
 addEventListener(t,f){this.handlers[t]=f;}
 click(){return this.handlers.click?.({preventDefault(){}});}
 append(...v){this.children.push(...v);}
 replaceChildren(...v){this.children=v;}
 setAttribute(k,v){this.attributes[k]=v;}
 removeAttribute(k){delete this.attributes[k];}
 querySelectorAll(tag){return this.children.flatMap(c=>[...(c.tag===tag?[c]:[]),...c.querySelectorAll(tag)]);}
 getContext(){return {drawImage(){},strokeRect(){},fillRect(){},fillText(){},measureText(t){return {width:t.length*7}}};}
 getBoundingClientRect(){return {left:0,top:0,width:160,height:96};}
 setPointerCapture(){}
 pause(){}
}
const els=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const el=id=>{assert(els.has(id),"Missing "+id);return els.get(id)};
el("review-video").files=[{name:"fixture.mp4"}];
el("review-format").value="1080x1920";el("review-coverage").value=".65";el("review-alpha").value=".35";
let jobState="review_ready",submitted=null,failFirst=true,storage=null;
const info={source_sha256:"abc",width:160,height:96,fps:30,total_frames:18,max_gap_frames:15,
scenes:[{scene_id:1,start:0,end:8,preview_frame:4,tracked_frames:9},{scene_id:2,start:9,end:17,preview_frame:13,tracked_frames:0}]};
const r={ok:true,json:async()=>({})};const response=(x,ok=true)=>({ok,json:async()=>x});
const ctx=vm.createContext({document:{getElementById:el,createElement:tag=>new Element(tag)},sessionStorage:{getItem:()=>storage,setItem:(k,v)=>storage=v,removeItem:()=>storage=null},
FormData:class{append(){}},Image:class{constructor(){this.naturalWidth=160;this.naturalHeight=96;}async decode(){}},
fetch:async(url,opts={})=>{
 if(url==="/api/jobs")return response({job_id:"fixture",state:"queued"});
 if(opts.method==="DELETE")return r;
 if(url.endsWith("/review/render")){
    submitted=JSON.parse(opts.body);
    if(failFirst){failFirst=false;return response({detail:"Scene 2: frames 9–17 have no target geometry. Add a target box near frame 11, then try again."},false);}
    jobState="completed";return response({state:"queued"});
 }
 if(url.endsWith("/review"))return response(info);
 if(url.includes("/review/frame/")){
   const frame_id=Number(url.split("/").pop());
   return response({frame_id,scene_id:frame_id<9?1:2,width:160,height:96,jpeg:"test",detections:frame_id<9?[{track_id:1,bbox:[10,8,55,90],confidence:.95}]:[]});
 }
 const result={layout_counts:{single_subject:18},crop_tracking_summary:{detected_frames:9,manual_anchor_frames:2,interpolated_frames:3,edge_hold_frames:4,detected_below_requested_coverage:0,reviewed_or_estimated_below_requested_coverage:0},media_verification:{width:1080,height:1920,frames_verified:18,audio_present:true,audio_preserved:true}};
 return response({state:jobState,stage:"Fixture",result});
},setTimeout(){},clearTimeout(){},console});
vm.runInContext(fs.readFileSync(path.join(__dirname,"static/review.js"),"utf8"),ctx);
(async()=>{
 await el("upload-form").handlers.submit({preventDefault(){}});
 assert.equal(el("scene-progress").textContent,"0/2");
 assert.equal(el("candidate-buttons").children.length,1);
 el("candidate-buttons").children[0].click();assert.equal(el("scene-progress").textContent,"1/2");
 assert(el("render-review").disabled);
 await el("scenes").children[1].click();
 assert.equal(el("frame-evidence").textContent,"0 tracked boxes");
 el("manual-box").click();
 const canvas=el("frame-canvas");
 canvas.handlers.pointerdown({clientX:100,clientY:8,pointerId:1});
 canvas.handlers.pointermove({clientX:145,clientY:90});
 canvas.handlers.pointerup({clientX:145,clientY:90});
 assert.equal(el("scene-progress").textContent,"2/2");assert(!el("render-review").disabled);
 await el("render-review").click();
 assert.equal(submitted.anchors.length,2);
 assert.deepEqual(submitted.anchors[1].bbox,[100,8,145,90]);
 assert(!el("review-error").hidden);assert.equal(el("frame-label").textContent,"Frame 11 · 0.37 s");
 el("manual-box").click();
 canvas.handlers.pointerdown({clientX:100,clientY:8,pointerId:1});
 canvas.handlers.pointerup({clientX:145,clientY:90});
 await el("render-review").click();
 assert.equal(submitted.source_sha256,"abc");assert.equal(submitted.anchors.length,3);
 assert(!el("result-panel").hidden);
 assert.equal(el("review-download").href,"/api/jobs/fixture/video?download=true");
 assert.equal(el("review-metrics").children.at(-1).children[1].textContent,"Preserved");
 await el("clear-review").click();assert(!el("upload-panel").hidden);assert.equal(storage,null);
 console.log("Scene-review UI state test passed: selecting track and manual box, gating, gap retry, rendering and cleanup.");
})().catch(e=>{console.error(e);process.exitCode=1;});
