"use strict";
const $=id=>document.getElementById(id);
const text=(id,v)=>{$(id).textContent=v??"—";};
let run=null;
async function req(path,body){
  const r=await fetch(path,body===undefined?undefined:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await r.json();if(!r.ok)throw Error(data.error||"Request failed");return data;
}
function update(s){
  const busy=s.phase==="loading"||s.phase==="running";
  $("start").disabled=busy;$("stop").disabled=!busy;$("source").disabled=busy;
  $("speed").disabled=busy||!!$("source").value.match(/^(webcam|phone)/);
  $("url").disabled=busy;
  if(s.run_id&&s.run_id!==run&&s.frame){run=s.run_id;$("feed").src="/api/live/stream?run="+run;}
  text("conveyor",s.conveyor||"IDLE");$("conveyor").className=s.conveyor==="STOP"?"stop":s.conveyor==="RUNNING"?"pass":"muted";
  text("phase",s.phase==="loading"?"Loading models…":s.phase==="running"?(s.frame?"Inspecting":"Opening source…"):s.phase==="complete"?"Stream ended":"Ready");
  text("inspected",s.inspected||0);text("passed",s.passed||0);text("uncertain",s.uncertain||0);
  text("boxid",s.box_id?"Current box ID "+s.box_id:"No box in view");
  for(const k of ["camera_fps","track_fps","inference_fps","box_ms","capacitor_ms","processing_latency_ms","decision_latency_s","deadline_s"])text(k,s[k]);
  const body=$("decisions");body.replaceChildren();
  for(const r of s.records||[]){
    const tr=document.createElement("tr");
    for(const v of [r.box_id,r.status,r.count??"Unverified",r.decision_latency_s,r.reason]){const td=document.createElement("td");td.textContent=v;tr.append(td);}
    body.append(tr);
  }
  text("faults",(s.faults||[]).length?"Faults: "+s.faults.join("; "):"");
}
async function poll(){
  try{update(await req("/api/live/state"));}catch(e){text("notice","Dashboard connection lost.");}
  setTimeout(poll,400);
}
$("start").onclick=async()=>{
  $("start").disabled=true;text("notice","");$("feed").src="/preview.jpg";
  try{await req("/api/live/start",{source:$("source").value,speed:Number($("speed").value),url:$("url").value});}
  catch(e){text("notice",e.message);}
};
$("source").onchange=()=>{$("url").hidden=$("source").value!=="phone";};
$("stop").onclick=async()=>{try{await req("/api/live/stop",{});}catch(e){text("notice",e.message);}};
poll();
