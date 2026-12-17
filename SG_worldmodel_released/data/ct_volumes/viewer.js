import {compose, visibleLabel} from './fusion.js'
import * as T from './three.module.min.js'
import {OrbitControls} from './OrbitControls.js'

const $ = id => document.getElementById(id)
const names = '背景 脾脏 肾脏 胆囊 肝脏 胃 血管 胰腺 肺 气体 心肌 心脏 肠道 皮肤 骨骼 水'.split(' ')
const colors = '#aaa #d5abfc #fc967b #9ff77c #eba568 #71c7ff #ff687b #ffe76b #7cdad8 #b1c1fa #ec94d2 #fc8888 #90e2b1 #eed2c4 #f6f1db #71e9ff'.split(' ')
const W=522,H=393, panels=[...document.querySelectorAll('.slice')]
const layers=panels.map(canvas=>{
  canvas.width=W
  canvas.height=H
  const raw=document.createElement('canvas')
  raw.width=W
  raw.height=H
  return raw
})
const scene=new T.Scene(), camera=new T.PerspectiveCamera(36,1,1,4000)
const center=new T.Vector3(), models=new Map()
let renderer,controls,plane,route,texture
let anchors=new Map()
function render(){
  if(!renderer)return
  renderer.render(scene,camera)
  const svg=$('markers')
  svg.replaceChildren()
  if(!plane?.visible || !$('names').checked)return
  const w=svg.clientWidth,h=svg.clientHeight
  const list=[]
  for(const [id,s] of anchors){
    if(!models.get(id)?.visible)continue
    const a=35*Math.PI/180
    const x=(2*s.ax/W-1)*226*Math.sin(a)
    const z=46*Math.cos(a)+s.ay/H*(226-46*Math.cos(a))-46
    const v=new T.Vector3(x,0,z).applyMatrix4(plane.matrixWorld).project(camera)
    if(Math.max(Math.abs(v.x),Math.abs(v.y),Math.abs(v.z))<=1)
      list.push({id,x:(v.x+1)*w/2,y:(1-v.y)*h/2})
  }
  let markup=''
  for(const left of [true,false]){
    const side=list.filter(s=>(s.x<w/2)===left).sort((a,b)=>a.y-b.y)
    const gap=Math.min(20,(h-42)/Math.max(1,side.length))
    let top=14
    for(const [i,s] of side.entries()){
      const x=left?12:w-44,y=Math.max(top,Math.min(s.y,h-30-gap*(side.length-i-1)))
      top=y+gap
      markup+='<g fill="'+colors[s.id]+'"><line x1="'+s.x+'" y1="'+s.y+'" x2="'+(x+14)+'" y2="'+y+'" stroke="'+colors[s.id]+'" opacity=".65"/><circle cx="'+s.x+'" cy="'+s.y+'" r="2.5"/><text x="'+x+'" y="'+(y+5)+'" font-size="13" stroke="#0a111c" stroke-width="4" paint-order="stroke">'+names[s.id]+'</text></g>'
    }
  }
  svg.innerHTML=markup
}
function reset(){
  if(!renderer)return
  camera.position.copy(center).add(new T.Vector3(130,780,240))
  controls.target.copy(center)
  controls.update()
  render()
}
function setup(){
  const host=$('scene')
  renderer=new T.WebGLRenderer({antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(2,devicePixelRatio))
  host.prepend(renderer.domElement)
  camera.up.set(0,0,1)
  controls=new OrbitControls(camera,renderer.domElement)
  controls.addEventListener('change',render)
  scene.add(new T.HemisphereLight(0xffffff,0x8997af,1.8))
  const light=new T.DirectionalLight(0xffffff,2)
  light.position.set(1,2,3)
  scene.add(light)
  texture=new T.CanvasTexture(layers[2])
  texture.colorSpace=T.SRGBColorSpace
  const angle=35*Math.PI/180, half=226*Math.sin(angle), near=46*Math.cos(angle)
  const geometry=new T.PlaneGeometry(half*2,226-near)
  geometry.rotateX(-Math.PI/2)
  geometry.translate(0,0,(226+near)/2-46)
  plane=new T.Mesh(geometry,new T.MeshBasicMaterial({map:texture,side:T.DoubleSide,
    transparent:true,alphaTest:.1,depthTest:false,depthWrite:false}))
  plane.matrixAutoUpdate=false
  plane.renderOrder=10
  scene.add(plane)
  route=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x5fffd7,transparent:true,depthTest:false}))
  route.renderOrder=11
  scene.add(route)
  new ResizeObserver(()=>{
    if(!host.clientHeight)return
    renderer.setSize(host.clientWidth,host.clientHeight,false)
    renderer.domElement.style.width='100%'
    renderer.domElement.style.height='100%'
    camera.aspect=host.clientWidth/host.clientHeight
    camera.updateProjectionMatrix()
    render()
  }).observe(host)
  reset()
}
try{setup()}catch(error){$('tip').textContent='三维视图需要 WebGL，请启用浏览器硬件加速';console.error(error)}
function opacity(){
  for(const [id,m] of models)m.material.opacity=(1-$('alpha').value/100)*([9,13].includes(id)?.22:1)
  render()
}
function clearModels(){
  for(const mesh of models.values()){
    scene.remove(mesh)
    mesh.geometry.dispose()
    mesh.material.dispose()
  }
  models.clear()
  $('parts').replaceChildren()
}
function build(buffer){
  const box=new T.Box3()
  for(let offset=0;offset<buffer.byteLength;){
    const [id,n,k]=new Uint32Array(buffer,offset,3)
    offset+=12
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(new Float32Array(buffer,offset,n*3),3))
    offset+=12*n
    g.setIndex(new T.BufferAttribute(new Uint32Array(buffer,offset,k),1))
    offset+=4*k
    g.computeVertexNormals()
    const mesh=new T.Mesh(g,new T.MeshPhongMaterial({color:colors[id],transparent:true,
      depthWrite:false,side:T.DoubleSide,shininess:20}))
    models.set(id,mesh)
    scene.add(mesh)
    box.expandByObject(mesh)
    const row=document.createElement('label')
    row.innerHTML='<input type="checkbox" checked><i></i>'+names[id]+'<small></small>'
    row.querySelector('i').style.background=colors[id]
    row.querySelector('small').id='seen'+id
    row.firstChild.onchange=e=>{mesh.visible=e.target.checked;render()}
    $('parts').append(row)
  }
  box.getCenter(center)
  opacity()
  reset()
}
let pixels, poses, tracks, generation=0, request=0, playing=false, timer, pending
const fan=new Uint8Array(W*H)
for(let p=0;p<fan.length;p++){
  const a=35*Math.PI/180,x=(2*(p%W)/W-1)*226*Math.sin(a)
  const y=46*Math.cos(a)+Math.floor(p/W)/H*(226-46*Math.cos(a))
  fan[p]=Math.abs(Math.atan2(x,y))<=a && Math.hypot(x,y)>=46 && Math.hypot(x,y)<=226
}
function annotations(labels, raw){
  const stats=new Map(),edges=new Map()
  for(let p=0;p<W*H;p++){
    const id=labels[p]
    if(!id)continue
    if(!stats.has(id)){
      stats.set(id,{x:0,y:0,n:0,d:Infinity})
      edges.set(id,new Path2D())
    }
    const s=stats.get(id),x=p%W,y=Math.floor(p/W)
    s.x+=x;s.y+=y;s.n++
    if(raw[p-1]!==id||raw[p+1]!==id||raw[p-W]!==id||raw[p+W]!==id)
      edges.get(id).rect(x,y,1,1)
  }
  // Anchor the callout inside the label, even for disjoint structures.
  for(let p=0;p<W*H;p++){
    const s=stats.get(labels[p])
    if(!s)continue
    const x=p%W,y=Math.floor(p/W),d=(x-s.x/s.n)**2+(y-s.y/s.n)**2
    if(d<s.d){s.d=d;s.ax=x;s.ay=y}
  }
  for(const left of [true,false]){
    const list=[...stats.values()].filter(s=>(s.ax<W/2)===left).sort((a,b)=>a.ay-b.ay)
    let top=14
    list.forEach((s,i)=>{
      s.ty=Math.max(top,Math.min(s.ay,H-13-23*(list.length-1-i)))
      s.tx=left?8:W-52
      top=s.ty+23
    })
  }
  return {stats,edges}
}
function draw(){
  if(!pixels)return
  const mix=$('mix').value/100
  $('ratio').value=Math.round(mix*100)+'%'
  const images=layers.map(()=>new ImageData(W,H))
  const fused=compose(pixels,fan,mix,images)
  const raw=new Uint8Array(W*H)
  for(let p=0;p<raw.length;p++)raw[p]=pixels[p*4+2]
  const overlays=[null,annotations(raw,raw),annotations(fused,raw)]
  for(const id of models.keys()){
    $('seen'+id).textContent=overlays[2].stats.has(id)?'融合参考':overlays[1].stats.has(id)?'仅 CT':''
  }
  panels.forEach((canvas,i)=>{
    layers[i].getContext('2d').putImageData(images[i],0,0)
    const c=canvas.getContext('2d')
    c.clearRect(0,0,W,H)
    c.drawImage(layers[i],0,0)
    if(i===0 || !$('names').checked)return
    const {stats,edges}=overlays[i]
    c.font='bold 14px sans-serif'
    c.textBaseline='middle'
    for(const [id,s] of stats){
      c.strokeStyle=c.fillStyle=colors[id]
      c.globalAlpha=.72
      c.fill(edges.get(id))
      c.beginPath();c.moveTo(s.ax,s.ay);c.lineTo(s.tx+22,s.ty);c.stroke()
      c.globalAlpha=1
      c.fillRect(s.ax-2,s.ay-2,4,4)
      c.fillStyle='#06101ded';c.fillRect(s.tx,s.ty-10,44,20)
      c.fillStyle=colors[id];c.fillText(names[id],s.tx+6,s.ty)
    }
  })
  anchors=overlays[+$('plane').value]?.stats ?? new Map()
  if(texture){
    texture.image=layers[+$('plane').value]
    texture.needsUpdate=true
    render()
  }
}
function stop(){playing=false;clearTimeout(timer);$('play').textContent='播放'}
async function get(path,binary=false,signal){
  const response=await fetch(path,{signal})
  if(!response.ok)throw Error(path+' · '+response.status)
  return binary?response.arrayBuffer():response.json()
}
function fail(error){
  if(error.name==='AbortError')return
  stop();$('status').textContent='加载失败 '+error.message
  console.error(error)
}
async function show(i){
  if(!poses)return
  const token=++request
  pending?.abort()
  pending=new AbortController()
  $('cursor').textContent='移动鼠标查看切面'
  $('slider').value=i
  $('status').textContent='正在读取第 '+(i+1)+' 帧…'
  const buffer=await get('/frame/'+$('path').value+'/'+i,true,pending.signal)
  if(token!==request)return
  pixels=new Uint8Array(buffer)
  if(plane){
    plane.matrix.set(...poses.poses[i].flat())
    plane.matrixWorldNeedsUpdate=true
    plane.visible=true
  }
  draw()
  $('frame').value=(i+1)+' / '+poses.ids.length
  $('source').textContent='原始帧 '+poses.ids[i]
  $('status').textContent='模拟影像 · 仅供研究'
  if(playing){
    clearTimeout(timer)
    if(i===poses.ids.length-1)stop()
    else timer=setTimeout(()=>show(i+1).catch(fail),120)
  }
}
function options(id,items){
  $(id).replaceChildren(...items.map(([value,name])=>new Option(name,value)))
}
async function load(level){
  const token=++generation
  stop();request++;pending?.abort()
  poses=pixels=null
  $('frame').value='—';$('source').textContent=''
  $('slider').value=0
  $('status').textContent='加载体数据与轨迹…'
  if(plane){plane.visible=false;route.visible=false;render()}
  panels.forEach(c=>c.getContext('2d').clearRect(0,0,W,H))
  for(const id of models.keys())$('seen'+id).textContent=''
  if(level===0){
    clearModels()
    $('organ').disabled=$('path').disabled=true
    render()
    const id=$('patient').value
    const [catalog,buffer]=await Promise.all([get('/tracks/'+id),get('/model/'+id,true)])
    if(token!==generation)return
    tracks=catalog
    build(buffer)
    options('organ',Object.keys(tracks).map(k=>[k,k==='pancreas'?'胰腺':'胆囊']))
    $('organ').disabled=$('path').disabled=false
  }
  if(level<=1)options('path',tracks[$('organ').value])
  const result=await get('/poses/'+$('path').value)
  if(token!==generation)return
  poses=result
  $('slider').max=poses.ids.length-1
  if(route){
    route.geometry.dispose()
    route.geometry=new T.BufferGeometry().setFromPoints(poses.poses.map(t=>new T.Vector3(t[0][3],t[1][3],t[2][3])))
    route.visible=true
  }
  await show(0)
}
;['patient','organ','path'].forEach((id,i)=>$(id).onchange=()=>load(i).catch(fail))
function jump(i){stop();show(Math.max(0,Math.min(i,+$('slider').max))).catch(fail)}
$('slider').oninput=e=>jump(+e.target.value)
$('prev').onclick=()=>jump(+$('slider').value-1)
$('next').onclick=()=>jump(+$('slider').value+1)
$('play').onclick=()=>{
  if(playing)return stop()
  if(!poses)return
  playing=true;$('play').textContent='暂停'
  show((+$('slider').value+1)%poses.ids.length).catch(fail)
}
$('reset').onclick=reset
$('alpha').oninput=opacity
$('mix').oninput=$('plane').onchange=$('names').onchange=draw
document.onkeydown=e=>{
  if(['SELECT','INPUT','BUTTON'].includes(e.target.tagName))return
  if(e.key==='ArrowRight')$('next').click()
  if(e.key==='ArrowLeft')$('prev').click()
  if(e.code==='Space'){e.preventDefault();$('play').click()}
}
for(const section of document.querySelectorAll('section')){
  section.querySelector('.view').ondblclick=()=>document.fullscreenElement?document.exitFullscreen():section.requestFullscreen()
}
for(const panel of panels){
  panel.onmousemove=e=>{
    if(!pixels)return
    const r=panel.getBoundingClientRect(),scale=Math.min(r.width/W,r.height/H)
    const x=Math.floor((e.clientX-r.left-r.width/2)/scale+W/2)
    const y=Math.floor((e.clientY-r.top-r.height/2)/scale+H/2)
    const p=y*W+x
    const mode=panels.indexOf(panel)
    let text='图像外'
    if(x>=0&&x<W&&y>=0&&y<H){
      const label=pixels[4*p+2], t=pixels[4*p+3]
      const weight='模拟透射 '+Math.round(t/2.55)+'%'
      if(mode===1)text=$('names').checked?names[label]:'CT 切面'
      else if(!fan[p])text='扇区外'
      else if(mode===0)text=weight
      else {
        const id=visibleLabel(label,t,$('mix').value/100)
        text=id&&$('names').checked?names[id]+' · '+weight:weight
      }
    }
    $('cursor').textContent=text
  }
  panel.onmouseleave=()=>{$('cursor').textContent='移动鼠标查看切面'}
}
get('/cases').then(ids=>{options('patient',ids.map(id=>[id,id]));return load(0)}).catch(fail)
