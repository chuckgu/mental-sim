"use strict";
const commands = {
  reset:"초기화",drill:"절삭",fine:"저속 절삭",lower:"접근",lift:"회수",left:"왼쪽",right:"오른쪽",
  cranial:"머리 방향",caudal:"발 방향",hold:"대기",rinse:"세척",heat:"가열",slice:"절개",
  mount_probe:"열 탐침 장착", mount_drill:"드릴 장착",mount_blade:"절개 도구 장착"
};
const toolNames={drill:"드릴",probe:"열 탐침",blade:"절개 도구"};
const rejected={bone:"골 접촉으로 제한",park:"회수·정지 후 교체 가능",tool:"공구 불일치"};
const measures={
  cut:["골 제거량","mm³"], coverage:["목표 제거율","%"], force:["반력","N"], spill:["경계 초과","mm³"],
  nerve:["신경근 변위","mm"],leak:["색소 유출률","가상"],heat:["국소 최대 열","가상"],
  muscle:["근육 변위","mm"],sac:["경막낭 변위","mm"],ligament:["인대 변위","mm"],
  active:["색소 잔류량","가상"],protected_n:["보호 조직 접촉력","N"],z:["팁 높이","mm"]
};
const layerMeasures={ligament_load:["인대 접촉력","N"],soft_force:["조직 반력","N"]};
Object.assign(measures,layerMeasures);
const KEY=new URLSearchParams(location.search).get("lab")==="contact"?
  "drillbench.studio.contact.v1":"drillbench.studio.v1";
const seconds=t=>(t/10).toFixed(1);
const letter=i=>String.fromCharCode(65+i);
const fixedNum=(value,key)=>value.toFixed(["nerve","sac","ligament","muscle","protected_n","peak_nerve","peak_protected"].includes(key)?3:key==="coverage"?1:2);
function optionList(id,opts,val){
  $(id).replaceChildren(...opts.map(([key,label])=>new Option(label,key)));
  if(val!==undefined)$(id).value=val;
}
optionList("case",world.cases.map(c=>[c,c+(world.development.includes(c)?" · 개발":" · 평가")]));
optionList("policy",Object.entries(world.programs).filter(([k])=>k!=="recorded"&&!world.rigPrograms.includes(k)));
optionList("metric",Object.entries(measures).map(([key,[name]])=>[key,name]));
optionList("action",world.actions.map(a=>[a,commands[a]]),"lift");
$("timeline").max=world.steps;
let playing=false,busy=false;
function message(text){
  $("error").textContent=text;
  $("error").hidden=!text;
}
function saved(){
  const {project,index,compare,tick}=window.packet;
  return {project,index,compare,tick};
}
function settings(){
  return {case:$("case").value,policy:$("policy").value,lag:Number($("lag").value)};
}
function download(name,value){
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([typeof value==="string"?value:JSON.stringify(value,null,2)],{type:"application/json"}));
  link.download=name+".json";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),2500);
}
function lock(){
  const p=window.packet;
  const blocked=busy||!p||playing;
  for(const el of document.querySelectorAll("[data-lock]"))el.disabled=blocked;
  $("play").textContent=playing?"Ⅱ 정지":"▶ 재생";
  $("play").disabled=!playing && (busy||!p);
  for(const id of ["open","retry","create","case","policy","lag"])$(id).disabled=busy||playing;
  $("prev").disabled=$("home").disabled=blocked||p.tick===0;
  $("next").disabled=$("end").disabled=blocked||p.tick===world.steps;
  $("fork").disabled=blocked||p.tick===world.steps||p.project.paths.length>=world.maxPaths;
  $("path").disabled=$("compare").disabled=blocked||p.project.paths.length<2;
  if(p)$("control").disabled=blocked||p.project.paths.length>=world.maxPaths;
  if(busy)document.body.setAttribute("aria-busy","true");
  else document.body.removeAttribute("aria-busy");
}
function graph(){
  const p=window.packet;
  if(!p)return;
  const key=$("metric").value,unit=measures[key][1];
  const a=p.trace.map(r=>r[key]),b=p.other?.map(r=>r[key])||[];
  const high=Math.max(.001,...a,...b);
  const xx=i=>i*360/world.steps, yy=v=>123-v/high*112;
  const points=arr=>arr.map((v,i)=>xx(i)+","+yy(v)).join(" ");
  const line=(arr,stroke)=>'<polyline fill="none" stroke="'+stroke+'" stroke-width="2" stroke-linejoin="round" points="'+points(arr)+'"/>';
  const x=xx(p.tick);
  $("plot").setAttribute("preserveAspectRatio","none");
  $("plot").innerHTML='<defs><linearGradient id="sea" x2="0" y2="1"><stop stop-color="#68eacb" stop-opacity=".21"/><stop offset="1" stop-color="#68eacb" stop-opacity=".01"/></linearGradient></defs>'+
    [11,39,67,95,123].map(y=>'<path d="M0 '+y+'H360" stroke="#2c3e4c" stroke-dasharray="3 4"/>').join("")+
    '<polygon points="0,123 '+points(a)+' 360,123" fill="url(#sea)"/>'+
    (b.length?line(b,"#ffc18b"):"")+line(a,"#73e3cb")+
    '<path d="M'+x+' 2V129" stroke="#a8bac7" stroke-dasharray="3 3"/>'+
    '<circle cx="'+x+'" cy="'+yy(a[p.tick])+'" r="4.4" stroke="#091419" stroke-width="2" fill="#89ffe1"/>';
  $("reading").innerHTML=fixedNum(a[p.tick],key)+"<small>"+unit+"</small>";
  $("along").textContent=b.length?letter(p.compare)+"  "+fixedNum(b[p.tick],key)+" "+unit:"";
  const keys=p.focus!==null?["cut","force","ligament","nerve","sac","muscle"]:["coverage","spill","force","nerve","leak","heat"];
  $("measures").innerHTML=keys.map(k=>
    "<div><small>"+measures[k][0]+"</small><strong>"+fixedNum(p.stats[k],k)+"<i>"+measures[k][1]+"</i></strong></div>").join("");
}
function evaluation(){
  const p=window.packet;
  const ids=p.other?[p.index,p.compare]:[p.index];
  const rows=p.focus!==null?[
    ["탐침 · 인대 접촉","probe_contact"],["첫 접촉 (s)","first_touch"],
    ["탐침 최대 접촉력 (N)","peak_probe_load"],["드릴 최대 접촉력 (N)","peak_drill_load"],
    ["최대 인대 변위 (mm)","peak_ligament"],["최대 신경근 변위 (mm)","peak_nerve"],
    ["기존 경계 초과 (mm³)","spill"],["제한 명령 (회)","blocked"]
  ]:[["골 과제","complete"],["목표 제거율 (%)","coverage"],["경계 초과 (mm³)","spill"],
    ["최대 보호 접촉력 (N)","peak_protected"],["골 제거량 (mm³)","cut"],["최대 신경근 변위 (mm)","peak_nerve"],
    ["최종 색소 유출률","leak"],["최대 열","peak_heat"],["제한 명령 (회)","blocked"]];
  $("criterion").textContent=p.focus!==null?
    "인대 접촉과 기존 골 과제의 깊이 초과를 따로 표시합니다. 모든 힘은 모형 값입니다.":
    "10.5초에서 목표 제거율 95% 이상, 경계 초과와 보호 조직 접촉력이 모두 0일 때 골 과제를 충족합니다.";
  $("report").innerHTML="<table><tr><th>10.5초 종료</th>"+ids.map(i=>"<td>경로 "+letter(i)+"</td>").join("")+"</tr>"+
    rows.map(([label,key])=>"<tr><th>"+label+"</th>"+ids.map(i=>{
      const v=p.scores[i][key];
      return "<td>"+(key==="probe_contact"?(v?"접촉":"없음"):v===null?"—":key==="first_touch"?v.toFixed(3):key==="complete"?(v?"충족":"미충족"):key==="blocked"?v:fixedNum(v,key))+"</td>";
    }).join("")+"</tr>").join("")+"</table>";
}
function events(p){
  const runs=[];
  for(const item of p.trace.slice(1)){
    const last=runs.at(-1);
    if(last?.cmd===item.command)last.n++;
    else runs.push({cmd:item.command,n:1});
  }
  $("events").replaceChildren(...runs.map(({cmd,n})=>{
    const el=document.createElement("span");
    el.className=cmd;
    el.style.width=n*100/world.steps+"%";
    const text=commands[cmd];
    el.textContent=n*$("track").clientWidth/world.steps>text.length*12+7?text:"";
    return el;
  }));
}
new ResizeObserver(()=>{if(window.packet)events(packet)}).observe($("track"));
function describe(){
  if(!window.packet)return;
  const p=packet,left=world.steps-p.tick,n=Number($("count").value);
  $("forkTitle").textContent="경로 "+letter(p.index)+" · "+seconds(p.tick)+"초에서 분기";
  $("forkNote").textContent=left===0?"분기하려면 이전 시점으로 이동하세요.":p.project.paths.length>=world.maxPaths?
    "경로 12개를 모두 사용했습니다. 프로젝트를 저장하고 새 실험을 시작하세요.":
    seconds(p.tick+n)+"초까지 "+commands[$("action").value]+" 요청으로 바꿉니다."+(n<left?" 이후에는 기존 요청을 이어갑니다.":"");
}
function paint(p){
  const s=p.stats,proj=p.project;
  const coupled=p.focus!==null;
  document.body.classList.toggle("layered",coupled);
  $("contactbar").hidden=$("interface").hidden=!coupled;
  $("title").textContent=coupled?"L4 다층 조직 접촉":"L4 로봇 절삭";
  $("control").hidden=proj.policy!=="contact";
  if(coupled){
    $("probe").textContent=s.tool!=="probe"?"탐침 장착 전":s.ligament_load>1e-6?"탐침 · 인대 접촉 중":s.first_touch!==null?"탐침 접촉 종료":s.status==="bone"?"남은 뼈가 탐침을 막음":"탐침 · 접촉 전";
    $("burr").textContent="드릴 · 인대 최대 "+s.peak_drill_load.toFixed(2)+" N";
    $("depth").textContent="기존 경계 초과 "+s.spill.toFixed(2)+" mm³";
    $("burr").classList.toggle("warn",s.peak_drill_load>1e-6);
    $("depth").classList.toggle("warn",s.spill>0);
  }
  $("active").textContent="CT "+p.case+" · "+world.programs[proj.policy]+" · "+proj.lag*100+" ms";
  $("overlay").textContent="VerSe "+p.case+"   /   "+toolNames[s.tool]+"   /   "+seconds(p.tick)+" s";
  $("optics").textContent="투과율 "+s.transmission.toFixed(1)+"%";
  $("limit").textContent="주황 점선 · 평가 경계 "+p.limit.toFixed(1)+" mm";
  $("timeline").value=p.tick;
  $("clock").innerHTML=seconds(p.tick)+' <small>/ 10.5 s</small>';
  $("now").innerHTML="요청　"+commands[s.request||p.trace[p.tick].request]+"　→　적용　<strong>"+commands[s.command]+"</strong>"+
    (s.status==="ok"?"":'　<span class="warn">'+rejected[s.status]+'</span>');
  const labels=proj.paths.map((item,i)=>[i,letter(i)+" · "+(i?
    (proj.policy==="contact"&&item.action==="hold"&&item.parent===0&&item.start===0&&p.scores[i].cut===0?"무절삭":commands[item.action]+" "+seconds(item.start)+"s"):"기준")]);
  optionList("path",labels,p.index);
  optionList("compare",labels.map(([i,label])=>[i,i===p.index?"비교 안 함":label]),p.compare);
  const limit=world.steps-p.tick;
  const values=[...new Set([1,3,5,10,20,limit])].filter(n=>n>0&&n<=limit).sort((a,b)=>a-b);
  const current=Number($("count").value);
  optionList("count",values.map(n=>[n,seconds(n)+"초"]),values.includes(current)?current:Math.min(10,limit));
  describe();events(p);graph();evaluation();
}
async function picture(key,src){
  const im=new Image();
  im.src="data:image/jpeg;base64,"+src;
  await im.decode();
  return ()=>{$(key).src=im.src};
}
async function request(data){
  if(busy)return false;
  busy=true;lock();message("");
  $("status").textContent="계산 중";
  try{
    const res=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    if(!res.ok)throw Error(res.status===400?"프로젝트의 형식, 버전 또는 재현 결과가 일치하지 않습니다.":"상태를 계산할 수 없습니다. 서버를 확인하세요.");
    const p=await res.json();
    const images=await Promise.all([picture("scope",p.scope),picture("section",p.section)]);
    await displayScene(p);
    images.forEach(update=>update());
    const changed=!window.packet||(packet.focus===null)!==(p.focus===null);
    window.packet=p;
    if(changed){
      const coupled=p.focus!==null;
      optionList("metric",Object.entries(measures).filter(([k])=>coupled||!(k in layerMeasures)).map(([k,[name]])=>[k,name]),coupled?"ligament_load":"cut");
      changeView(coupled?"interface":"spine");
    }
    if(data.op==="open"||data.load){
      for(const k of ["case","policy","lag"])$(k).value=p.project[k];
    }
    paint(p);
    $("loading").hidden=true;
    $("recovery").hidden=true;
    try{
      localStorage.setItem(KEY,JSON.stringify(saved()));
      $("status").textContent="자동 저장됨";
    }catch{$("status").textContent="파일 저장 필요"}
    return true;
  }catch(err){
    message(err.message);
    $("status").textContent="확인 필요";
    if(window.packet)paint(packet);
    return false;
  }finally{busy=false;lock()}
}
const createProject=()=>request({op:"open",...settings(),tick:30,focus:true});
function seek(tick,changes={}){
  return request({op:"seek",...saved(),tick,...changes});
}
function pause(){playing=false;lock()}
async function play(){
  if(playing){pause();return}
  playing=true;lock();
  if(packet.tick===world.steps && !await seek(0))return pause();
  while(playing&&packet.tick<world.steps){
    const start=performance.now();
    if(!await seek(packet.tick+1))break;
    await new Promise(done=>setTimeout(done,Math.max(0,100-performance.now()+start)));
  }
  pause();
}
$("create").onclick=createProject;
$("jump").onclick=()=>{changeView("interface");seek(packet.focus)};
$("control").onclick=()=>request({op:"control",...saved()});
$("home").onclick=()=>seek(0);
$("prev").onclick=()=>seek(packet.tick-1);
$("next").onclick=()=>seek(packet.tick+1);
$("end").onclick=()=>seek(world.steps);
$("play").onclick=play;
$("timeline").oninput=()=>{$("clock").textContent=seconds($("timeline").value)+" s"};
$("timeline").onchange=()=>seek(Number($("timeline").value));
$("path").onchange=()=>{
  const index=Number($("path").value);
  seek(packet.tick,{index,compare:packet.index});
};
$("compare").onchange=()=>seek(packet.tick,{compare:Number($("compare").value)});
$("metric").onchange=graph;
$("plot").onclick=ev=>{
  if(!busy&&!playing&&window.packet){
    const r=$("plot").getBoundingClientRect();
    seek(Math.round(Math.max(0,Math.min(1,(ev.clientX-r.left)/r.width))*world.steps));
  }
};
$("action").onchange=$("count").onchange=describe;
$("fork").onclick=()=>request({op:"fork",...saved(),action:$("action").value,count:Number($("count").value)});
for(const key of ["monitor","evaluate"])$(key).onclick=()=>{
  $("monitor").classList.toggle("on",key==="monitor");
  $("evaluate").classList.toggle("on",key==="evaluate");
  $("curves").hidden=key!=="monitor";
  $("scores").hidden=key!=="evaluate";
};
$("save").onclick=()=>download("Studio-"+packet.case+"-"+letter(packet.index)+"-"+packet.tick,saved());
$("export").onclick=async()=>{
  const original=saved();
  busy=true;lock();
  try{
    const res=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...original,op:"report"})});
    if(!res.ok)throw Error();
    download("L4-results-"+packet.case,await res.json());
  }catch{message("결과를 내보내지 못했습니다.")}finally{busy=false;lock()}
};
$("open").onclick=()=>$("file").click();
async function restore(v){
  if(!v||!v.project)throw Error();
  const {project,tick,index,compare}=v;
  return request({op:"seek",load:true,project,tick,index,compare});
}
$("file").onchange=async ev=>{
  try{
    const file=ev.target.files[0];
    if(file.size>8e6)throw Error();
    await restore(JSON.parse(await file.text()));
  }catch{message("올바른 Studio 프로젝트 파일을 선택하세요.")}
  ev.target.value="";
};
$("help").onclick=()=>{pause();$("manual").showModal()};
for(const id of ["scope","section"])$(id+"Zoom").onclick=()=>{
  if(!window.packet)return;
  pause();
  $("large").src=$(id).src;
  $("magnified").textContent=$(id).alt+" · "+seconds(packet.tick)+" s";
  $("detailNote").textContent=id==="scope"?"물리 상태에서 렌더링한 합성 관측입니다.":"주황 점선은 평가 경계입니다. 색소 채널은 단면 밖에 있는 가지도 함께 투영합니다.";
  $("viewer").showModal();
};
document.addEventListener("keydown",ev=>{
  if(!window.packet||document.querySelector("dialog[open]")||ev.target.matches("input,select,button"))return;
  const button={Space:"play",ArrowLeft:"prev",ArrowRight:"next"}[ev.code];
  if(button){ev.preventDefault();$(button).click()}
});
async function start(){
  let raw=null;
  try{raw=localStorage.getItem(KEY)}catch{}
  if(raw!==null){
    try{if(await restore(JSON.parse(raw)))return}catch{}
  }else if(await createProject())return;
  // Never silently replace the only saved project when a restore fails.
  $("loading").textContent="실험을 불러오지 못했습니다.";
  $("status").textContent="복구 대기";
  $("recovery").hidden=false;
  $("recover").hidden=raw===null;
  $("recover").onclick=()=>download("Studio-recovery",raw);
  message(raw===null?"서버 연결을 확인하고 다시 불러오세요.":
    "자동 저장본을 복원하지 못했습니다. 원본은 보존했습니다. 새 실험을 시작하기 전에 원본을 내려받으세요.");
  lock();
}
$("retry").onclick=start;
start();
