"use strict";
const $=id=>document.getElementById(id);
let activeRun=null,lastImage=-1,uploading=false,starting=false,evidenceMode=false,lastState=null;
const text=(id,value)=>{$(id).textContent=value??"—"};
function status(id,value,cls){text(id,value);$(id).className=cls;}
async function req(path,options){const r=await fetch(path,options);const data=await r.json();if(!r.ok)throw Error(data.error||"Request failed");return data;}
function update(s){
  lastState=s;
  const busy=s.phase==="loading"||s.phase==="running";
  $("start").disabled=busy||uploading||starting;
  $("source").disabled=busy||uploading||starting;
  $("upload").disabled=busy||uploading||starting;
  text("start",busy?"Inspecting…":"Start inspection");
  if(s.run_id!==activeRun){activeRun=s.run_id;lastImage=-1;evidenceMode=false;$("frame").src="/preview.jpg";}
  const evidenceFrame=s.phase==="complete"&&s.stop_requested===false?s.clean_frame||s.evidence_frame:s.evidence_frame;
  $("evidenceToggle").disabled=!evidenceFrame;
  text("evidenceToggle",evidenceMode?"Processed view":"Count evidence");
  const version=evidenceMode?"e"+evidenceFrame:"v"+s.image_version;
  if(s.image_version>0&&version!==lastImage){
    $("frame").src=(evidenceMode?"/api/evidence-frame":"/api/frame")+"?v="+version+"&run="+encodeURIComponent(s.run_id);
    lastImage=version;
  }
  const records=s.records||[],last=records.at(-1),faults=s.faults||[];
  const completed=s.phase==="complete"||s.phase==="error";
  const stop=s.stop_requested===true;
  const verdict=stop?"UNCERTAIN":completed&&last?last.status:busy?"Inspecting":"Ready";
  status("verdict",verdict,verdict==="PASS"?"pass":verdict==="UNCERTAIN"?"warn":"muted");
  status("conveyor",stop?"STOP":completed&&s.stop_requested===false?"CONTINUE":busy?"Inspecting":"Standby",stop?"stop":completed&&s.stop_requested===false?"pass":"muted");
  const target=document.createElement("small");target.textContent=" / 50";
  $("count").replaceChildren(document.createTextNode(completed&&last?.status==="PASS"&&!stop?String(last.count):"—"),target);
  text("countnote",completed&&last?.status==="PASS"&&!stop?"Verified by multiple frames":stop?"Exact count not verified":busy?"Waiting for final decision":"Awaiting inspection");
  text("phase",s.phase==="loading"?"Loading models…":s.phase==="running"?(stop?"Stop latched; finishing replay":"Analyzing recorded frames"):s.phase==="complete"?"Replay complete":s.phase==="error"?"Inspection fault":"Select a video");
  text("boxid",s.box_id??last?.box_id??"—");
  text("inspected",records.length+" finalized "+(records.length===1?"box":"boxes"));
  text("geometry",s.phase==="idle"?"PREVIEW":stop?"STOP LATCHED":s.geometry.replaceAll("_"," "));
  text("viewnote",s.phase==="idle"?"Preview of confirmed sample":s.image_version===0?"Preparing video":(stop?"Last inspected frame · stop latched":completed?"Last processed frame":"Latest processed frame")+" · "+s.source);
  if(evidenceMode&&evidenceFrame)text("viewnote","Count evidence · frame "+evidenceFrame+" · "+s.source);
  let pct=s.total?Math.min(100,Math.round(s.frame/s.total*100)):0;
  $("progressbar").style.width=pct+"%";text("percent",pct+"%");
  text("framenum",s.frame?"Decoded frame "+s.frame+(s.total?" / "+s.total:""):"Frame —");
  const sample=evidenceMode&&s.phase==="complete"&&s.stop_requested===false&&s.clean_frame?{supported:50,raw:50,frame:s.clean_frame}:s.latest_sample;
  text("evidenceLabel",evidenceMode?"Displayed supported count":"Latest supported count");
  text("supported",sample?.supported??"—");text("raw",sample?.raw??"—");text("sampleframe",sample?.frame??"—");
  text("samples",s.capacitor_calls||0);
  text("boxms",s.box_ms==null?"—":s.box_ms.toFixed(1)+" ms");text("capms",s.capacitor_ms==null?"—":s.capacitor_ms.toFixed(1)+" ms");
  $("download").classList.toggle("disabled",!completed);$("download").setAttribute("aria-disabled",String(!completed));
  const body=$("decisions");body.replaceChildren();
  if(!records.length){const tr=document.createElement("tr"),td=document.createElement("td");td.colSpan=6;td.className="empty";td.textContent=busy?"Waiting for a verified box decision":"No completed inspection yet";tr.append(td);body.append(tr);}
  for(const r of records){
    const tr=document.createElement("tr");
    [r.box_id,r.count??"Unverified",r.status,r.agree,r.stop_requested?"Yes":"No",r.reason].forEach((v,i)=>{
      const td=document.createElement("td");td.textContent=v;
      if(i===2){const b=document.createElement("span");b.className="pill "+(v==="PASS"?"pass":"warn");b.textContent=v;td.replaceChildren(b);}
      tr.append(td);
    });body.append(tr);
  }
  text("faults",faults.length?"Faults: "+faults.join("; "):"");
}
async function poll(){
 try{update(await req("/api/state"));}catch(e){text("notice","Dashboard connection lost. Keep the Python terminal running.");}
 setTimeout(poll,350);
}
$("evidenceToggle").onclick=()=>{evidenceMode=!evidenceMode;lastImage=-1;if(lastState)update(lastState);};
$("start").onclick=async()=>{
 starting=true;$("start").disabled=true;text("notice","");
 try{await req("/api/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source:$("source").value})});}
 catch(e){text("notice",e.message);}
 finally{starting=false;}
};
$("upload").onclick=()=>$("file").click();
$("file").onchange=async()=>{
 const file=$("file").files[0];if(!file)return;
 uploading=true;text("notice","Uploading video to this computer…");
 try{
  const r=await req("/api/upload",{method:"POST",headers:{"Content-Type":"application/octet-stream","X-Video-Name":file.name.replace(/[^\x20-\x7E]/g,"_")},body:file});
  const opt=document.createElement("option");opt.value=r.source;opt.textContent=r.name;$("source").append(opt);$("source").value=r.source;
  text("notice","");
 }catch(e){text("notice",e.message);}
 finally{uploading=false;$("file").value="";}
};
poll();
