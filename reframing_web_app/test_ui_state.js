/* Dependency-free Node state test. A minimal DOM/fetch double exercises the
 * actual JS; it is not a real browser, screenshot or visual-layout test. */
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const elements=new Map();
const html=readFileSync(join(__dirname,"static/index.html"),"utf8");
for(const m of html.matchAll(/\bid="([^"]+)"/g))elements.set(m[1],{
  value:"",checked:false,disabled:false,hidden:false,style:{},handlers:{},options:[],
  classList:{toggle(){},remove(){}},addEventListener(type,fn){this.handlers[type]=fn;},
  pause(){},load(){},removeAttribute(){},click(){return this.handlers.click?.();}
});
const el=id=>{assert(elements.has(id),"Missing HTML element: "+id);return elements.get(id);};
for(const [id,value] of Object.entries({mode:"instruction",format:"1080x1920",threshold:".65",alpha:".1","min-run":"15",layout:"mixed","output-width":"1280","output-height":"720"}))el(id).value=value;
el("threshold").options=[{value:".65"},{value:".85"},{value:"1"}];
const cfg={output_size:[1080,1080],threshold:.85,alpha:.35,min_run:20,fallback:true,layout:"scene_hold",normalize:false};
let parseResponder=async()=>({ok:true,json:async()=>({config:cfg,defaulted_fields:["normalize"]})});
const ctx=vm.createContext({document:{getElementById:el},fetch:async(url,options)=>{
  if(url==="/api/health")return {ok:true,json:async()=>({model_ready:true,ffmpeg_ready:true,busy:false})};
  if(url==="/api/instructions/parse")return parseResponder(options);
  throw new Error("Unexpected request");
},URL:{createObjectURL:()=>"blob:fixture",revokeObjectURL(){}},sessionStorage:{getItem:()=>null,removeItem(){},setItem(){}},setInterval(){},setTimeout(){},clearTimeout(){},console});
vm.runInContext(readFileSync(join(__dirname,"static/app.js"),"utf8"),ctx);
const flush=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  await flush();
  vm.runInContext('choose({name:"fixture.mp4", size:1000})',ctx);
  assert(el("generate").disabled,"Unreviewed prompt must never generate");
  assert(el("format").disabled);
  el("sample").click();
  assert(!el("interpret").disabled);
  await el("interpret").click();
  assert(!el("generate").disabled);
  assert.equal(el("format").value,"1080x1080");
  assert.equal(el("threshold").value,".85");
  assert.equal(el("alpha").value,"0.35");
  assert(el("fallback").checked);
  assert(el("format").disabled);
  assert(!el("review").hidden);
  el("instruction").value="4:5";el("instruction").handlers.input();
  assert(el("generate").disabled);
  let resolveParse;
  parseResponder=()=>new Promise(resolve=>{resolveParse=resolve;});
  const pending=el("interpret").click();
  el("instruction").value="16:9";el("instruction").handlers.input();
  resolveParse({ok:true,json:async()=>({config:cfg,defaulted_fields:[]})});
  await pending;
  assert(el("generate").disabled,"Late response cannot approve a changed prompt");
  assert(el("review").hidden);
  parseResponder=async()=>({ok:false,status:422,json:async()=>({detail:"Unsupported phrase"})});
  await el("interpret").click();
  assert.equal(el("instruction-error").textContent,"Unsupported phrase");
  assert(el("generate").disabled);
  el("mode").value="manual";el("mode").handlers.change();
  assert(!el("generate").disabled);
  assert(!el("format").disabled);
  assert(el("instruction-panel").hidden);
  el("format").value="custom";el("format").handlers.change();
  el("output-width").value="1079";el("output-width").handlers.input();
  assert(el("generate").disabled);
  console.log("UI state test passed: review gating, applied values, stale rejection, parser error, manual mode, invalid size.");
})().catch(e=>{console.error(e);process.exitCode=1;});
