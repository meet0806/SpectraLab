const $=id=>document.getElementById(id);
let plan, current, mode="auto";
const fmt=n=>Number(n.toPrecision(4)).toString();
const cell=(label,value,sub)=>`<div class="cell"><span>${label}</span><b>${value}</b><small>${sub}</small></div>`;
async function api(path,body){
 const res=await fetch(path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
 if(!res.ok){
  const d=await res.json().catch(()=>({}));
  throw Error(typeof d.detail==="string"?d.detail:"Could not complete this request. Check the local server.");
 }
 return res.json();
}
function plot(r){
 const bars=["malignant","benign"].map(k=>r[k].hist.map(n=>100*n/r[k].n));
 const peak=Math.ceil(Math.max(...bars.flat())/4)*4;
 let svg=`<svg viewBox="0 0 680 224" role="img" aria-label="Histogram of mean ${r.feature}, normalized within each label" font-size="12" fill="#616a80">`;
 for(let i=0;i<=4;i++){
  const y=188-43*i;
  svg+=`<path d="M42 ${y}H652" stroke="#e6e8f1"/><text x="33" y="${y+4}" text-anchor="end">${i*peak/4}%</text>`;
 }
 for(let i=0;i<=24;i+=4)svg+=`<text x="${42+610*i/24}" y="210" text-anchor="middle">${fmt(r.edges[i])}</text>`;
 bars.forEach((values,j)=>values.forEach((v,i)=>{
  const h=v*172/peak;
  svg+=`<rect rx="2" x="${43+610*i/24+j*11}" y="${188-h}" width="10.5" height="${h}" fill="${j?'#008477':'#4e43cd'}"><title>${j?'Benign':'Malignant'} · ${fmt(r.edges[i])}–${fmt(r.edges[i+1])} · ${v.toFixed(1)}%</title></rect>`;
 }));
 $("chart").innerHTML=svg+"</svg>";
}
function display(doc){
 current=doc;
 const r=doc.result, m=doc.metrics;
 $("title").textContent="Mean "+r.feature;
 $("status").textContent=doc.id?"APPROVED RUN  /  "+doc.id.slice(0,8).toUpperCase():"SAMPLE RESULT  /  PRECOMPUTED";
 $("stats").innerHTML=cell("Malignant",fmt(r.malignant.mean),r.malignant.n+" records")+cell("Benign",fmt(r.benign.mean),r.benign.n+" records")+cell("Difference",fmt(r.difference),"95% CI "+r.ci.map(fmt).join(" to "));
 plot(r);
 $("finding").textContent=`The observed difference in mean ${r.feature} was ${fmt(r.difference)} (malignant minus benign). The 95% bootstrap interval was ${fmt(r.ci[0])} to ${fmt(r.ci[1])} across ${r.draws.toLocaleString()} resamples.`;
 $("method").textContent=`Resampled each group independently with replacement and calculated the 2.5th and 97.5th percentiles of the differences. Seed ${r.seed}. NumPy ${r.dataset.numpy}, scikit-learn ${r.dataset.sklearn}. Dataset SHA-256 ${r.dataset.sha256}.`;
 $("trace").innerHTML=m?cell("Planner","",m.plan_ms+" ms · "+doc.tokens+" output tokens")+cell("Review","Approved","Human checkpoint")+cell("MCP tool",m.tool_ms+" ms",r.workers+" CPU workers"):cell("Resamples",r.draws.toLocaleString(),"Seed "+r.seed)+cell("CPU workers",r.workers,"NumPy")+cell("Bootstrap",r.bootstrap_ms+" ms","Example run");
 if(m)$("trace").querySelector("b").textContent=doc.planner;
}
async function historyList(){
 const rows=await api("/api/history");
 $("history").innerHTML=rows.length?"":'<p class="note">Approved results appear here and stay on this computer.</p>';
 rows.forEach(r=>{
  const btn=document.createElement("button");
  btn.innerHTML=`Mean ${r.feature}<small>${new Date(r.created).toLocaleTimeString()} ↗</small>`;
  btn.onclick=()=>display(r);$("history").append(btn);
 });
 return rows;
}
function change(next){
 mode=next;
 const auto=mode==="auto";
 $("ai").classList.toggle("selected",auto);
 $("manual").classList.toggle("selected",!auto);
 $("ask").hidden=!auto;$("pick").hidden=auto;$("question").required=auto;
 $("hint").textContent=auto?"The local model selects a measurement. You approve the calculation.":"Choose a feature directly. No model call is required.";
}
function freeze(value){
 for(const el of document.querySelectorAll("#form input,#form select,#form textarea,.switch button,#plan"))el.disabled=value;
}
$("ai").onclick=()=>change("auto");$("manual").onclick=()=>change("manual");
$("form").onsubmit=async e=>{
 e.preventDefault();if(plan)return;
 freeze(true);$("error").textContent="";$("plan").textContent="Preparing plan…";
 try{
  plan=await api("/api/plan",{mode,question:mode==="auto"?$("question").value:$("feature").value,draws:+$("draws").value,seed:+$("seed").value});
  $("details").textContent=`Mean ${plan.feature} · malignant minus benign · ${plan.draws} resamples · seed ${plan.seed} · ${plan.planner}`;
  $("plan").hidden=$("hint").hidden=true;$("review").hidden=false;
 }catch(e){$("error").textContent=e.message;freeze(false)}
 finally{$("plan").textContent="Review plan →"}
};
async function decide(approve){
 $("approve").disabled=$("cancel").disabled=true;
 try{
  const doc=await api("/api/review/"+plan.id,{approve});
  if(approve){display(doc);await historyList();if(innerWidth<760)$("status").scrollIntoView()}
 }catch(e){$("error").textContent=e.message}
 finally{plan=null;freeze(false);$("review").hidden=true;$("approve").disabled=$("cancel").disabled=$("plan").hidden=$("hint").hidden=false}
}
$("approve").onclick=()=>decide(true);$("cancel").onclick=()=>decide(false);
$("save").onclick=()=>{
 const a=document.createElement("a");
 a.download="spectra-"+(current.id||"example")+".json";
 a.href=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:"application/json"}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
async function init(){
 const meta=await api("/api/catalog");
 meta.features.forEach(f=>$("feature").add(new Option(f,f)));
 const rows=await historyList();display(rows[0]||await api("/static/example.json"));change("auto");
}
init().catch(e=>$("error").textContent=e.message);
