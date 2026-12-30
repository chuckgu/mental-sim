"use strict";
// Adapted from the frozen Atlas viewer (web/v9/scene.js). Positions in fixture mm.
const $ = id=>document.getElementById(id);
const V = (x,y,z)=>new THREE.Vector3(x,y,z);
const unpack=(str,T)=>{
  const chars=atob(str), bytes=new Uint8Array(chars.length);
  for(let i=0;i<bytes.length;i++)bytes[i]=chars.charCodeAt(i);
  return new T(bytes.buffer);
};

const scene=new THREE.Scene();
let renderer;
try {
  renderer=new THREE.WebGLRenderer({canvas:$("gl"),antialias:true,alpha:true,preserveDrawingBuffer:true});
} catch(e) {
  $("error").textContent="WebGL을 사용할 수 없습니다. 브라우저의 그래픽 가속을 확인하세요.";
  throw e;
}
renderer.setPixelRatio(Math.min(devicePixelRatio,1.75));
renderer.localClippingEnabled=true;
renderer.setClearColor(0x101a28,0);
const material=(color,opts={})=>new THREE.MeshStandardMaterial({color,roughness:.68,metalness:.05,...opts});
function object(geo,mat,parent=scene) {
  const o=new THREE.Mesh(geo,mat);
  parent.add(o);
  return o;
}
function geometry(pos,idx){
  const g=new THREE.BufferGeometry();
  g.setAttribute("position",new THREE.Float32BufferAttribute(pos,3));
  g.setIndex(new THREE.BufferAttribute(idx,1));
  g.computeVertexNormals();
  return g;
}
function decode(m,unit=.01){
  const geo=geometry(Float32Array.from(unpack(m.v,Int16Array),x=>x*unit),unpack(m.f,Uint16Array));
  if(m.ao){
    const shade=unpack(m.ao,Uint8Array);
    geo.setAttribute("color",new THREE.Float32BufferAttribute(Float32Array.from({length:shade.length*3},(_,i)=>shade[Math.floor(i/3)]/255),3));
    geo.setAttribute("normal",new THREE.Float32BufferAttribute(Float32Array.from(unpack(m.normal,Int8Array),x=>x/127),3));
  }
  return geo;
}
function light(pos,power,color){
  const l=new THREE.DirectionalLight(color,power);
  l.position.set(...pos);
  scene.add(l);
}
scene.add(new THREE.HemisphereLight(0xefedff,0x8ba5c6,1.26));
light([-340,350,600],2.15,0xfff4e4);
light([490,-50,50],1.12,0xb9ddff);
light([0,-300,-80],.46,0xffe7d9);

const armLinks=Array.from({length:8},()=>{const g=new THREE.Group();scene.add(g);return g;});
const mats=[material(0x152331),material(0x465664),material(0xcdd9de,{metalness:.42,roughness:.32}),material(0x67b8df)];
world.arm.forEach(g=>object(decode(g,.02),mats[g.mat],armLinks[g.link]));
const tool=armLinks[7], steel=material(0xb6c8d5,{metalness:.48,roughness:.35});
function part(r1,r2,z1,z2,mat){
  const o=object(new THREE.CylinderGeometry(r2,r1,z2-z1,40),mat,tool);
  o.rotation.x=Math.PI/2;
  o.position.z=(z1+z2)*.5;
  return o;
}
part(32,32,0,12,mats[0]); part(31,18,12,32,steel);
part(18,18,32,120,mats[1]); part(18,12,120,141,steel);
part(12,8,141,152,mats[0]); part(8,4,152,164,steel);
for(let z of [36,108,142])part(z===142?12:18.4,z===142?12:18.4,z,z+5,mats[3]);
part(3.9,2.3,164,178,steel);
const shaft=part(1,1,178,world.tcp,steel);
const ball=object(new THREE.SphereGeometry(1,40,30),steel,tool);
const blade=object(new THREE.BoxGeometry(.42,1.7,1.6),steel,tool);
blade.position.z=ball.position.z=world.tcp;
const stand=new THREE.Group();scene.add(stand);
function block(x,y,z,w,h,d,color){
  object(new THREE.BoxGeometry(w,h,d),material(color),stand).position.set(x,y,z);
}
block(55,-197,-79,474,886,42,0x224559);
block(55,-197,-104,461,870,8,0x152837);
block(134,-492,-56.5,170,170,3,0x839daa);
block(0,38,-52,160,236,12,0x398592);
for(let y of [-32,1,34,68,100])block(0,y,-37,29,12,18,0x556e7a);

const pigments={22:0xc5c5bd,23:0xf0d8b7,24:0xc5c5bd,25:0xbf754f,50:0x599dc6,53:0xffc94c,63:0xab9243,71:0xb75445};
let fixed=[],moving=[],loaded=null;
const plane=new THREE.Plane(V(0,1,0),8);
function meshPiece(a){
  const pos=Float32Array.from(unpack(a.v,Int16Array),x=>x*.01);
  const g=geometry(pos,unpack(a.f,a.large?Uint32Array:Uint16Array));
  if(a.ao){
    const weights=unpack(a.ao,Uint8Array);
    g.setAttribute('color',new THREE.Float32BufferAttribute(Float32Array.from({length:pos.length},(_,i)=>weights[Math.floor(i/3)]/255),3));
    g.setAttribute('normal',new THREE.Float32BufferAttribute(Float32Array.from(unpack(a.normal,Int8Array),x=>x/127),3));
  }
  const mesh=object(g,material(pigments[a.tag],{side:THREE.DoubleSide,vertexColors:!!a.ao,metalness:0,roughness:.82}));
  mesh.userData.tag=a.tag;
  return mesh;
}
function removeParts(items){
  for(const item of items){
    scene.remove(item);item.geometry.dispose();item.material.dispose();
  }
}
const views={
  interface:[[-3.8,-8,19],[-.12,-1,.08],13],
  cut:[[-5,-8,27],[-.27,-1,.13],34],
  detail:[[-5,-8,29],[-.43,-.26,1],28],
  spine:[[0,0,13],[-.76,.19,1],146],
  arm:[[60,-197,195],[-1.6,-1,.91],913]
};
const cam=new THREE.OrthographicCamera(-1,1,1,-1,.05,4600), pan=V(0,0,0);
const box=$('box'), gl=$('gl');
let mode,yaw,pitch,zoom,drag=null,dirty=true,heightMM=1;

const hiddenLayers=new Set();
for (const btn of document.querySelectorAll("[data-layer]")) {
  const tag=Number(btn.dataset.layer);
  btn.style.setProperty("--color","#"+pigments[tag].toString(16));
  btn.setAttribute("aria-pressed","true");
  btn.onclick=()=>{
    if(hiddenLayers.has(tag))hiddenLayers.delete(tag);else hiddenLayers.add(tag);
    btn.classList.toggle("off",hiddenLayers.has(tag));
    btn.setAttribute("aria-pressed",!hiddenLayers.has(tag));
    configure();draw();
  };
}
function configure(){
  stand.visible=mode==='arm';
  armLinks.forEach((g,i)=>g.visible=mode==='arm'||i===7);
  for(const obj of fixed.concat(moving)){
    const tag=obj.userData.tag;
    obj.visible=!hiddenLayers.has(tag<50?23:tag);
    obj.material.clippingPlanes=mode==='cut'||mode==='interface'?[plane]:[];
  }
  dirty=true;
}
function changeView(name){
  mode=name;yaw=pitch=0;zoom=1;pan.set(0,0,0);
  document.querySelectorAll('[data-cam]').forEach(b=>b.classList.toggle('on',b.dataset.cam===mode));
  configure();draw();
}
async function displayScene(frame){
  if(loaded!==frame.case){
    const geo=await (await fetch(frame.case+'.json')).json();

    removeParts(fixed);
    fixed=geo.map(meshPiece);
    loaded=frame.case;
  }
  removeParts(moving);
  moving=frame.geo.map(meshPiece);
  frame.pose.forEach((v,i)=>{
    armLinks[i].position.fromArray(v);armLinks[i].quaternion.fromArray(v,3).normalize();
  });
  const toolName=frame.stats.tool,r={drill:1.65,probe:.73,blade:.45}[toolName];
  ball.scale.setScalar(r);
  blade.visible=toolName==='blade';ball.visible=!blade.visible;
  shaft.scale.x=shaft.scale.z=Math.min(r*.75,1.08);
  if(frame.focus!==null)views.interface[0]=[-3.8,-8,frame.layer_center-1.3];
  plane.constant=-frame.stats.y;
  tipPoint=V(frame.stats.x,frame.stats.y,frame.stats.z);
  configure();draw();
}
let tipPoint;
function draw(){
  if(!dirty||!box.clientWidth||!box.clientHeight)return;
  const w=box.clientWidth,h=box.clientHeight,aspect=w/h;
  if(gl.width!==Math.floor(w*renderer.getPixelRatio())||gl.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(w,h,false);
  const [aim,eye,height]=views[mode], center=V(...aim).add(pan);
  const alongZ=mode==='cut'||mode==='arm'||mode==='interface', up=alongZ?V(0,0,1):V(0,1,0);
  const v=V(...eye).normalize().applyAxisAngle(up,yaw);
  v.applyAxisAngle(v.clone().cross(up).normalize(),pitch);
  heightMM=height*zoom*Math.max(1,(mode==='arm'?1.2:.92)/aspect);
  cam.left=-heightMM*aspect/2;cam.right=-cam.left;cam.top=heightMM/2;cam.bottom=-cam.top;
  cam.up.copy(up);cam.position.copy(center).addScaledVector(v,1400);cam.lookAt(center);
  cam.updateProjectionMatrix();renderer.render(scene,cam);
  const mm=[.1,.2,.5,1,2,5,10,20,50,100,200,500,1000].find(x=>h*x/heightMM>=48)||1000;
  $('scale').style.width=h*mm/heightMM+'px';$('scale').textContent=mm+' mm';
  const projected=tipPoint?.clone().project(cam);
  $("tipOffscreen").hidden=mode!=="interface"||!projected||(Math.abs(projected.y)<=.95&&Math.abs(projected.x)<=.95);
  markWorld(w,h);
  dirty=false;
}
function markWorld(w,h){
  let out="";
  if(mode==="interface"){
    // Anchor leaders on currently visible vertices of the deformed mesh.
    const labels=[[63,"인대","#f9dc95",0.34],[53,"신경근","#ffd459",0.59],[50,"경막낭","#86d1fc",0.79]];
    if(tipPoint)labels.push([0,"공구 끝","#77edcf",0.24]);
    for(const [tag,label,color,ty] of labels){
      let point=tipPoint;
      if(tag){
        const m=moving.find(o=>o.userData.tag===tag);
        if(!m?.visible)continue;
        const pos=m.geometry.attributes.position;
        let distance=Infinity;
        for(let i=0;i<pos.count;i++){
          const y=pos.getY(i)+plane.constant;
          if(y<0)continue;
          const d=y*4+Math.abs(pos.getX(i)-(tag===63?-2.6:tag===53?-4:-1.3));
          if(d<distance){distance=d;point=V(pos.getX(i),pos.getY(i),pos.getZ(i))}
        }
        if(!isFinite(distance))continue;
      }
      const v=point.clone().project(cam);
      if(Math.abs(v.x)>.92||Math.abs(v.y)>.95)continue;
      const x=(v.x+1)*w/2,y=(1-v.y)*h/2;
      const end=tag===53||!tag?60:w-62,dir=end<x?-1:1;
      if(Math.abs(x-end)<30)continue;
      out+='<g stroke="'+color+'" fill="'+color+'"><path d="M'+x+' '+y+' L'+(end-18*dir)+' '+ty*h+' H'+end+'" fill="none" opacity=".86"/><circle cx="'+x+'" cy="'+y+'" r="2.8"/><text x="'+(end+dir*5)+'" y="'+(ty*h+4)+'" text-anchor="'+(dir<0?'end':'start')+'">'+label+'</text></g>';
    }
    $("marks").innerHTML=out;
    return;
  }
  if (tipPoint && mode!=="detail" && zoom>.46 && zoom<1.7) {
    const labels=mode==="spine" && !hiddenLayers.has(23) ? [
      ...fixed.map(m=>{
        const tag=m.userData.tag;
        if(!m.geometry.boundingBox)m.geometry.computeBoundingBox();
        const pt=m.geometry.boundingBox.getCenter(V(0,0,0));
        return [pt,"L"+(tag-19),-1,tag===23?"#ffdaaf":"#e0e6ed"];
      }),[tipPoint,"공구 끝",1,"#7ef5d8"]] :
      [[tipPoint,mode==="arm"?"L4 작업점":"공구 끝",1,"#7ef5d8"]];
    for(const [point,label,side,color] of labels){
      const ndc=point.clone().project(cam);
      const x=(ndc.x+1)*w/2,y=(1-ndc.y)*h/2;
      const tx=side<0 ? Math.max(26,x-w*.236): Math.min(w-55,x+w*.215);
      const ty=y+(side<0?4:-.105*h);
      if((tx-x)*side<28||ty<22||ty>h-34||y<0||y>h||x<0||x>w) continue;
      out+='<g stroke="'+color+'" fill="'+color+'"><path d="M'+x+' '+y+' L'+(x+side*20)+' '+ty+' H'+tx+'" fill="none" opacity=".74"/><circle cx="'+x+'" cy="'+y+'" r="3"/><text x="'+(tx+side*6)+'" y="'+(ty+4)+'" text-anchor="'+(side<0?'end':'start')+'">'+label+'</text></g>';
    }
  }
  $('marks').innerHTML=out;
}
document.querySelectorAll('[data-cam]').forEach(b=>b.onclick=()=>changeView(b.dataset.cam));
$("tipOffscreen").onclick=()=>changeView("cut");
$('reset').onclick=()=>changeView(mode);
gl.oncontextmenu=e=>e.preventDefault();
gl.onpointerdown=e=>{gl.setPointerCapture(e.pointerId);drag=e;};
gl.onlostpointercapture=()=>{drag=null;};
gl.onpointermove=e=>{
  if(!drag)return;
  const dx=e.clientX-drag.clientX,dy=e.clientY-drag.clientY;
  if(e.buttons===2||e.shiftKey){
    pan.addScaledVector(V(-dx,dy,0).applyQuaternion(cam.quaternion),heightMM/box.clientHeight);
  }else{
    yaw-=dx*.007;pitch=Math.max(-1.25,Math.min(1.25,pitch+dy*.007));
  }
  drag=e;dirty=true;
};
gl.addEventListener('wheel',e=>{
  e.preventDefault();zoom=Math.min(3,Math.max(.23,zoom*Math.exp(e.deltaY*.0012)));dirty=true;
},{passive:false});

new ResizeObserver(()=>{dirty=true;draw()}).observe(box);
changeView('spine');
function refresh(){draw();requestAnimationFrame(refresh)}
refresh();
