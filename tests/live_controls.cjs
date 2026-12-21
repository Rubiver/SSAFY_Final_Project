const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const crypto=require('node:crypto').webcrypto;
let draws=0;
const context2d={drawImage(){draws++;},setTransform(){},strokeRect(){},fillRect(){},fillText(){},measureText(){return {width:10};}};
class Element {
  constructor(){this.value='';this.dataset={};this.events={};this.videoWidth=1920;this.videoHeight=1080;this.textContent='';}
  addEventListener(name,fn){this.events[name]=fn;}
  replaceChildren(...items){this.value=items[0]?.value||'';}
  getContext(){return context2d;}
  toDataURL(){return 'data:image/jpeg;base64,AA==';}
  async play(){}
}
const elements=new Map(),el=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
el('live-conf').value='.25';el('live-imgsz').value='640';
class Chart {constructor(_,config){this.data=config.data;}update(){}}
const model={id:'model',sha256:'abc',dataset:'PCB',label:'Model'};
let stopped=0,mediaResolve,frameResolve,frameRequests=0;
const track={stop(){stopped++;},addEventListener(){}};
const stream={getTracks:()=>[track],getVideoTracks:()=>[track]};
const media={getUserMedia:()=>new Promise(resolve=>mediaResolve=resolve),enumerateDevices:async()=>[]};
const window={addEventListener(){},dispatchEvent(){}};
const timers=new Map();let timer=0;
const ctx={document:{getElementById:el,createElement:()=>new Element()},window,navigator:{mediaDevices:media},Chart,AbortSignal,AbortController,crypto,performance,CustomEvent:class{},
  setInterval(){},setTimeout:fn=>{timers.set(++timer,fn);return timer;},clearTimeout:id=>timers.delete(id),
  fetch:async(route)=>{if(route==='/api/jobs')return {ok:true,json:async()=>({models:[model],job:null})};if(route==='/api/frame'){frameRequests++;return new Promise(resolve=>frameResolve=resolve);}throw Error(route);}};
const flush=()=>new Promise(setImmediate);
(async()=>{
  // Both files share one scope in the page.
  vm.runInNewContext(['live_filter.js','live.js'].map(f=>fs.readFileSync('pcb_dashboard/'+f,'utf8')).join('\n'),ctx);await flush();
  const starting=el('live-start').events.click();
  el('live-stop').events.click();mediaResolve(stream);await starting;
  assert.equal(stopped,1,'camera granted after stop must be immediately closed');
  assert.equal(frameRequests,0,'cancelled permission request must not start inference');
  media.getUserMedia=async()=>stream;
  await el('live-start').events.click();await flush();
  assert.equal(frameRequests,1,'one in-flight frame request');
  const result={boxes:[],detection_count:0,class_counts:{},device:'cpu',model};
  frameResolve({ok:true,json:async()=>result});await flush();
  assert.match(el('live-stats').textContent,/분석 프레임 1/);
  const next=[...timers.values()].at(-1);next();await flush();assert.equal(frameRequests,2);
  el('live-stop').events.click();const before=draws;
  frameResolve({ok:true,json:async()=>result});await flush();
  assert.equal(draws,before,'late inference result must not repaint after stop');
  assert.equal(stopped,2);
  assert.equal(el('live-video').srcObject,null);
  // Board zoom: full-resolution frames, the crop drawn from the server's matrix, evidence reset per board.
  el('live-zoom').checked=true;let sent=null,transforms=[];
  context2d.setTransform=(...m)=>transforms.push(m);
  ctx.fetch=async(route,options)=>{if(route==='/api/jobs')return {ok:true,json:async()=>({models:[model],job:null})};frameRequests++;sent=JSON.parse(options.body);return new Promise(resolve=>frameResolve=resolve);};
  await el('live-start').events.click();await flush();
  assert.equal(sent.zoom,true,'zoom is requested');
  const zoom={matrix:[[1,0,-100],[0,1,-50]],size:[500,400],corners_px:[[100,50],[600,50],[600,450],[100,450]],board:{center:[350,250],angle:0,size:[500,400]},held:false};
  const defect={confidence:.9,class_name:'short',xyxy:[10,10,30,30]};
  for(let i=0;i<3;i++){frameResolve({ok:true,json:async()=>({...result,boxes:[defect],zoom})});await flush();[...timers.values()].at(-1)();await flush();}
  assert.deepEqual([el('live-canvas').width,el('live-canvas').height],[500,400],'canvas shows the board crop');
  assert.deepEqual(sent.zoom,zoom.board,'the next frame asks to keep the last cut');
  assert.deepEqual(transforms.find(m=>m[4]!==0),[1,0,0,1,-100,-50],'crop drawn with the server matrix');
  assert.match(el('live-verdict').textContent,/불량/,'a steady defect on one board is confirmed');
  frameResolve({ok:true,json:async()=>({...result,boxes:[defect],zoom:{...zoom,corners_px:zoom.corners_px.map(([x,y])=>[x+900,y])}})});await flush();
  assert.doesNotMatch(el('live-verdict').textContent,/불량/,'a new board does not inherit the evidence of the last one');
  [...timers.values()].at(-1)();await flush();
  frameResolve({ok:true,json:async()=>({...result,boxes:[defect],zoom:null})});await flush();
  assert.match(el('live-verdict').textContent,/보드를 찾지 못했습니다/,'a frame without a board says so');
  [...timers.values()].at(-1)();await flush();
  assert.equal(sent.zoom,true,'after losing the board the cut is not held');
  el('live-stop').events.click();
  const {createLiveFilter}=require('../pcb_dashboard/live_filter.js');
  const box=(confidence,x=100,class_name='short')=>({confidence,class_name,xyxy:[x,100,x+20,120]});
  const run=frames=>{const filter=createLiveFilter({threshold:.25,frames:8});return frames.map(f=>filter.update(f));};
  assert.ok(run([[box(.9)],[],[],[],[],[],[],[]]).every(r=>!r.confirmed.length),'a single strong flash is ignored');
  assert.ok(run(Array.from({length:8},(_,i)=>[box(.9,100+i*200)])).every(r=>!r.confirmed.length),'flashes at different places do not add up');
  assert.ok(run([[box(.9),box(.9,102),box(.9,98)]]).every(r=>!r.confirmed.length),'overlapping boxes in one frame count once');
  const steady=run(Array.from({length:8},(_,i)=>[box(.3,100+i%3)])).at(-1);
  assert.equal(steady.confirmed.length,1,'steady weak evidence is confirmed despite small shifts');
  assert.equal(steady.ready,true);
  assert.equal(run([[box(.9)],[box(.9)],[box(.9)]]).at(-1).confirmed[0].class_name,'short','a clear defect is confirmed in three frames');
  assert.equal(run([...Array(8).fill([box(.9)]),...Array(6).fill([])]).at(-1).confirmed.length,0,'a removed board is forgotten');
  console.log('Live controls: 22 assertions passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
