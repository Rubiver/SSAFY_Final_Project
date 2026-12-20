const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element {
  constructor(id=''){this.id=id;this.value='';this.checked=false;this.children=[];this.events={};this.classList={add(){},remove(){}};}
  replaceChildren(...children){this.children=children;}
  append(...children){this.children.push(...children);}
  addEventListener(name,fn){this.events[name]=fn;}
  setAttribute(){}
}
const elements=new Map(),listeners={},charts=new Map();
const el=id=>{if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);};
el('follow').checked=true;el('class-metric').value='recall';
class Chart{static defaults={font:{}};constructor(element,options){this.data=options.data;charts.set(element.id,this);}update(){}}
let response,interval;
const ctx={Chart,document:{getElementById:el,createElement:()=>new Element()},
  window:{Chart,matchMedia:()=>({matches:false}),addEventListener:(key,fn)=>listeners[key]=fn},
  AbortSignal,Date,console,setInterval:fn=>interval=fn,
  fetch:async()=>({ok:true,json:async()=>response})};
const record=(dataset,sha,group,split='test',value=.8)=>({dataset,group_id:group,split,model:{path:'runs/pcb/'+dataset+'/train/weights/best.pt',sha256:sha},evaluation:{imgsz:640,conf:.001},overall:{precision:value,recall:value,map50:value,map50_95:value},classes:[{id:0,name:'spur',precision:value,recall:value,map50:value,map50_95:value}],recorded_at:'2026-09-18',source:'ultralytics',id:group+split});
(async()=>{
  response={records:[record('HRIPCB','old','old'),record('PCB_COMBINED_70','new','new')],revision:'1',warnings:[]};
  vm.runInNewContext(fs.readFileSync('pcb_dashboard/app.js','utf8'),ctx);
  await new Promise(setImmediate);
  assert.equal(el('dataset').value,'PCB_COMBINED_70','follow must cross dataset boundaries');
  listeners['pcb:model-selected']({detail:{dataset:'PCB_QUALITY',sha256:'newweight'}});
  assert.equal(el('content').hidden,true,'never show old scores for unevaluated weights');
  response={records:[...response.records,record('PCB_QUALITY','newweight','quality','val',.9)],revision:'2',warnings:[]};
  await interval();
  assert.equal(el('content').hidden,false);
  assert.match(el('metric-title').textContent,/Val/);
  assert.equal(el('metrics').children[0].children[1].textContent,'90.00');
  response={records:[...response.records,record('PCB_QUALITY','newweight','quality960','test',.85)],revision:'3',warnings:[]};
  await interval();
  assert.equal(el('group').value,'quality960','new evaluation configuration must become visible');
  assert.match(el('metric-title').textContent,/Test/);
  assert.equal(charts.get('quality-chart').data.datasets[0].data[0].x,85);
  console.log('Dashboard selection: 8 assertions passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
