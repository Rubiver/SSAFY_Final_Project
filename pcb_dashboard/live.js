"use strict";
(() => {
  const $ = id => document.getElementById(id);
  let models = [], active = false, generation = 0, stream = null, controller = null, timer;
  let frames = 0, positives = 0, counts = {}, samples = [], timestamps = [], began = 0;
  let filter = null, lastBoard = null, hold = null;
  let jobRunning = false, automatic = true, previousModel = null, polling = false;
  const controls = ["live-model", "live-camera", "live-imgsz", "live-conf", "live-zoom", "camera-refresh"];
  const trend = new Chart($("live-trend"), {type:"line",data:{labels:[],datasets:[{label:"프레임별 탐지 박스",data:[],borderColor:"#16a398",backgroundColor:"#16a39822",fill:true,pointRadius:0,tension:.2}]},options:{responsive:true,maintainAspectRatio:false,animation:false,scales:{y:{beginAtZero:true,ticks:{precision:0}}}}});
  const distribution = new Chart($("live-classes"), {type:"doughnut",data:{labels:[],datasets:[{data:[],backgroundColor:["#16a398","#4278db","#edb341","#f28267","#9069c0","#79bbc1","#bd6997","#77983e","#8b908f","#ae724b","#486479"]}]},options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{title:{display:true,text:"클래스별 박스 누적 · 반복 포함"},legend:{position:"right",labels:{boxWidth:8,font:{size:10}}}}}});
  function notifyModel(model) {if(model) window.dispatchEvent(new CustomEvent("pcb:model-selected", {detail:model}));}
  function fill(id, entries, value) {
    const select=$(id), signature=JSON.stringify(entries);
    if(select.dataset.signature !== signature) {
      select.replaceChildren(...entries.map(([id,text])=>{const o=document.createElement("option");o.value=id;o.textContent=text;return o;}));
      select.dataset.signature=signature;
    }
    if(entries.some(e=>e[0]===value)) select.value=value;
  }
  async function poll() {
    if(polling)return; polling=true;
    try {
      const response=await fetch("/api/jobs",{cache:"no-store",signal:AbortSignal.timeout(4500)});
      if(!response.ok)throw new Error("서버를 재시작하세요 (API v4 필요).");
      const data=await response.json(); models=data.models;
      const entries=models.map(m=>[m.id,m.label]);
      const desired=automatic ? models[0]?.id : $("eval-model").value;
      fill("eval-model",entries,desired);
      if(!active)fill("live-model",entries,$("live-model").value);
      if(previousModel!==$("eval-model").value) {previousModel=$("eval-model").value;notifyModel(models.find(m=>m.id===previousModel));}
      jobRunning=data.job?.state==="running";
      $("eval-start").disabled=jobRunning||active||!models.length;
      $("live-start").disabled=active||jobRunning||!models.length;
      const j=data.job;
      $("eval-status").textContent=j ? `${j.model.label} · ${j.split.toUpperCase()} ${j.imgsz}px · ${j.state==="running"?"평가 중 (카메라/이미지 추론은 완료 후 가능)":j.state==="completed"?"완료 · 차트 반영됨":j.error}` : models.length ? "Val로 설정을 결정한 뒤 Test는 최종 확인에 사용하세요." : "학습 모델이 없습니다. 학습 완료 후 다시 확인합니다.";
    } catch(error){$("eval-status").textContent=error.message;}
    finally{polling=false;}
  }
  $("eval-model").addEventListener("change",()=>{automatic=false;previousModel=$("eval-model").value;notifyModel(models.find(m=>m.id===previousModel));});
  $("eval-start").addEventListener("click",async()=>{
    $("eval-start").disabled=true;
    try {
      const model=models.find(m=>m.id===$("eval-model").value);notifyModel(model);
      const response=await fetch("/api/evaluate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:model.id,split:$("eval-split").value,imgsz:Number($("eval-imgsz").value)})});
      const data=await response.json();if(!response.ok)throw new Error(data.error);
      jobRunning=true;await poll();
    }catch(error){$("eval-status").textContent=error.message;$("eval-start").disabled=false;}
  });
  async function cameras(requestPermission=false) {
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("카메라는 localhost 또는 HTTPS에서 지원됩니다. http://localhost:8765 로 접속하세요.");
    let permissionStream;
    try {
      if(requestPermission)permissionStream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
      fill("live-camera",[["","기본 카메라"],...devices.map((d,i)=>[d.deviceId,d.label||`카메라 ${i+1}`])],$("live-camera").value);
    } finally {permissionStream?.getTracks().forEach(t=>t.stop());}
  }
  $("camera-refresh").addEventListener("click",()=>cameras(true).catch(e=>$("live-status").textContent=e.message));
  function stop(message="정지됨 · 마지막 분석 결과를 유지합니다.") {
    active=false; generation++; clearTimeout(timer); controller?.abort(); controller=null;
    stream?.getTracks().forEach(t=>t.stop());stream=null;$("live-video").srcObject=null;
    controls.forEach(id=>$(id).disabled=false);$("live-stop").disabled=true;
    $("live-start").disabled=jobRunning;$("eval-start").disabled=jobRunning;
    $("live-badge").textContent="정지";$("live-status").textContent=message;
    if($("live-verdict").textContent==="확인 중…")verdict("판정 대기");
  }
  $("live-stop").addEventListener("click",()=>stop());
  window.addEventListener("pagehide",()=>stop());
  function verdict(text,kind="") {$("live-verdict").textContent=text;$("live-verdict").className=`live-verdict ${kind}`;}
  function paint(snapshot,boxes,zoom=null) {
    const canvas=$("live-canvas");[canvas.width,canvas.height]=zoom?zoom.size:[snapshot.width,snapshot.height];
    const ctx=canvas.getContext("2d");
    if(zoom){const [[a,c,e],[b,d,f]]=zoom.matrix;ctx.setTransform(a,b,c,d,e,f);}
    ctx.drawImage(snapshot,0,0);ctx.setTransform(1,0,0,1,0,0);ctx.lineWidth=Math.max(2,canvas.width/500);ctx.font=`${Math.max(13,canvas.width/70)}px sans-serif`;
    for(const box of boxes){const [x1,y1,x2,y2]=box.xyxy;ctx.strokeStyle="#4bffb8";ctx.strokeRect(x1,y1,x2-x1,y2-y1);const label=`${box.class_name} ${(box.confidence*100).toFixed(0)}%`;const y=Math.max(20,y1);ctx.fillStyle="#063f34";ctx.fillRect(x1,y-20,ctx.measureText(label).width+8,23);ctx.fillStyle="#fff";ctx.fillText(label,x1+4,y-3);}
  }
  async function frame(token,settings) {
    if(!active||generation!==token)return;
    const started=performance.now();
    const video=$("live-video"), snapshot=document.createElement("canvas");
    // Board zoom needs every camera pixel: the board is cut out on the server, never enlarged.
    const scale=settings.zoom?1:Math.min(1,1600/video.videoWidth);snapshot.width=Math.round(video.videoWidth*scale);snapshot.height=Math.round(video.videoHeight*scale);
    snapshot.getContext("2d").drawImage(video,0,0,snapshot.width,snapshot.height);
    controller=new AbortController();const currentController=controller;const timeout=setTimeout(()=>currentController.abort(),60000);
    try {
      const response=await fetch("/api/frame",{method:"POST",headers:{"Content-Type":"application/json"},signal:currentController.signal,body:JSON.stringify({...settings,zoom:settings.zoom&&(hold||true),conf:Math.min(settings.conf,LIVE_RAW_CONF),request_id:crypto.randomUUID().replaceAll("-",""),filename:"camera-frame.jpg",image_base64:snapshot.toDataURL("image/jpeg",settings.zoom?.92:.85).split(",")[1]})});
      const result=await response.json();if(!response.ok)throw new Error(result.error||`HTTP ${response.status}`);
      if(!active||generation!==token)return;
      if(settings.zoom){
        // Boxes are in board pixels, so a new board at the same spot must not inherit old evidence.
        const board=result.zoom&&{center:[0,1].map(i=>result.zoom.corners_px.reduce((s,p)=>s+p[i],0)/4),size:Math.max(...result.zoom.size)};
        if(!board||!lastBoard||Math.hypot(board.center[0]-lastBoard.center[0],board.center[1]-lastBoard.center[1])>board.size/2)filter=createLiveFilter({threshold:settings.conf});
        lastBoard=board;hold=result.zoom?.board||null;
        if(!board){
          paint(snapshot,[]);verdict("보드를 찾지 못했습니다 · 벨트 위 보드와 조명을 확인하세요");
          $("live-status").textContent=`보드 확대 · 보드 없음 · ${result.device}`;
          timer=setTimeout(()=>frame(token,settings),Math.max(0,200-(performance.now()-started)));return;
        }
      }
      const {confirmed,ready}=filter.update(result.boxes);
      paint(snapshot,confirmed,settings.zoom?result.zoom:null);frames++;if(confirmed.length)positives++;
      for(const box of confirmed)counts[box.class_name]=(counts[box.class_name]||0)+1;
      if(confirmed.length)verdict(`불량 · 결함 ${confirmed.length}곳 (${[...new Set(confirmed.map(b=>b.class_name))].join(", ")})`,"defect");
      else if(ready)verdict("확정된 결함 없음","clear");
      else verdict("확인 중…");
      samples.push(confirmed.length);timestamps.push(((performance.now()-began)/1000).toFixed(1)+"s");if(samples.length>60){samples.shift();timestamps.shift();}
      trend.data.labels=[...timestamps];trend.data.datasets[0].data=[...samples];trend.update("none");
      distribution.data.labels=Object.keys(counts);distribution.data.datasets[0].data=Object.values(counts);distribution.update("none");
      const latency=performance.now()-started;
      $("live-stats").textContent=`분석 프레임 ${frames} · 탐지 있는 프레임 ${positives} · 확정 박스 ${confirmed.length} · 처리 ${(frames*1000/(performance.now()-began)).toFixed(1)} FPS · 지연 ${latency.toFixed(0)}ms`;
      $("live-status").textContent=`실시간 분석 중 · ${result.device} · 가중치 ${result.model.sha256.slice(0,8)}${settings.zoom?` · 보드 ${result.zoom.size.join("×")}px 원본 해상도${result.zoom.held?" · 고정":""}`:""}`;
      timer=setTimeout(()=>frame(token,settings),Math.max(0,200-latency));
    }catch(error){if(active&&generation===token)stop(`추론 중지: ${error.message}`);}
    finally{clearTimeout(timeout);}
  }
  $("live-start").addEventListener("click",async()=>{
    if(active)return;
    const settings={model_id:$("live-model").value,conf:Number($("live-conf").value),imgsz:Number($("live-imgsz").value),zoom:$("live-zoom").checked===true};
    if(!settings.model_id||!Number.isFinite(settings.conf)||settings.conf<.01||settings.conf>.99){$("live-status").textContent="모델과 신뢰도 (0.01~0.99)를 확인하세요.";return;}
    active=true;const token=++generation;$("live-start").disabled=true;$("live-stop").disabled=false;$("eval-start").disabled=true;controls.forEach(id=>$(id).disabled=true);
    $("live-status").textContent="카메라 권한 요청 중…";
    try {
      if(!navigator.mediaDevices?.getUserMedia)throw new Error("http://localhost:8765 또는 HTTPS로 접속하세요.");
      const deviceId=$("live-camera").value;
      const acquired=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1920},height:{ideal:1080},...(deviceId?{deviceId:{exact:deviceId}}:{})},audio:false});
      if(!active||generation!==token){acquired.getTracks().forEach(t=>t.stop());return;}
      stream=acquired;stream.getVideoTracks()[0].addEventListener("ended",()=>stop("카메라 연결이 해제되었습니다."),{once:true});
      $("live-video").srcObject=stream;await $("live-video").play();await cameras();
      if(!active||generation!==token)return;
      filter=createLiveFilter({threshold:settings.conf});lastBoard=null;hold=null;verdict("확인 중…");
      frames=0;positives=0;counts={};samples=[];timestamps=[];began=performance.now();
      trend.data.labels=[];trend.data.datasets[0].data=[];trend.update("none");distribution.data.labels=[];distribution.data.datasets[0].data=[];distribution.update("none");
      $("live-stats").textContent="분석 프레임 0 · 현재 탐지 0";$("live-badge").textContent="● LIVE";
      frame(token,settings);
    }catch(error){if(generation===token)stop(`카메라 시작 실패: ${error.message}`);}
  });
  poll();setInterval(poll,2000);
})();
