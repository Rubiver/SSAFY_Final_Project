"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const state = {models: [], records: [], selected: null, busy: false, polling: false, chart: null, available: false, signature: ""};
  const controls = ["upload-model", "upload-conf", "upload-imgsz", "upload-files"];
  const settings = () => ({model_id: $("upload-model").value, conf: Number($("upload-conf").value), imgsz: Number($("upload-imgsz").value)});
  const pct = (v) => v == null ? "—" : `${(v * 100).toFixed(1)}%`;

  function status(text, error = false) {
    $("upload-status").textContent = text;
    $("upload-status").classList.toggle("upload-error", error);
  }
  function scoped() {
    const s = settings();
    // The line judges with its own confirmed settings, so its photos always show for their model.
    return state.records.filter((r) => r.model.id === s.model_id &&
      (r.source === "line" || r.settings.conf === s.conf && r.settings.imgsz === s.imgsz));
  }
  function showResult(record) {
    $("upload-result").hidden = !record;
    if (!record) return;
    state.selected = record.id;
    $("upload-result-title").textContent = record.filename;
    $("upload-result-info").textContent = `${record.detection_count}개 탐지 · 평균 신뢰도 ${pct(record.mean_confidence)} · ${record.width}×${record.height} · ${record.device} · 추론 ${record.speed_ms.inference?.toFixed(1) ?? "—"}ms`;
    $("original-image").src = record.original_url;
    $("annotated-image").src = record.annotated_url;
    $("download-result").href = record.annotated_url;
    $("upload-zero").hidden = record.detection_count !== 0;
    $("upload-boxes").replaceChildren(...record.boxes.map((box) => {
      const row = document.createElement("tr");
      [box.class_name, pct(box.confidence), box.xyxy.map((v) => v.toFixed(1)).join(", ")].forEach((text) => {
        const td = document.createElement("td"); td.textContent = text; row.append(td);
      });
      return row;
    }));
  }
  function render() {
    const records = scoped();
    const counts = new Map();
    let total = 0, confidenceSum = 0, positive = 0;
    records.forEach((record) => {
      record.names.forEach((name) => {if (!counts.has(name)) counts.set(name, 0);});
      Object.entries(record.class_counts).forEach(([name, n]) => counts.set(name, (counts.get(name) || 0) + n));
      total += record.detection_count;
      positive += Number(record.detection_count > 0);
      record.boxes.forEach((box) => confidenceSum += box.confidence);
    });
    const cards = [["검사 이미지", `${records.length}장`], ["결함 탐지 이미지", `${positive}장`], ["탐지 박스", `${total}개`], ["평균 신뢰도", pct(total ? confidenceSum / total : null)]];
    $("upload-stats").replaceChildren(...cards.map(([name, value]) => {
      const card = document.createElement("div"); card.className = "metric";
      const label = document.createElement("div"); label.className = "metric-name"; label.textContent = name;
      const number = document.createElement("div"); number.className = "metric-value"; number.textContent = value;
      card.append(label, number); return card;
    }));
    $("upload-history-count").textContent = `${records.length}회 검사 · 최근 20개 표시`;
    $("upload-history").replaceChildren(...records.slice(-20).reverse().map((record) => {
      const button = document.createElement("button"); button.type = "button"; button.className = "history-item";
      button.setAttribute("aria-pressed", String(record.id === state.selected));
      const name = document.createElement("span"); name.textContent = record.filename;
      const info = document.createElement("small"); info.textContent = `${record.detection_count}개 · ${new Date(record.created_at).toLocaleString("ko-KR", {hour12:false})}`;
      button.append(name, info);
      button.addEventListener("click", () => {state.selected = record.id; render();});
      return button;
    }));
    if (!records.length) $("upload-history").textContent = "이미지를 검사하면 이곳에 이력이 쌓입니다.";
    const selected = records.find((r) => r.id === state.selected) || records.at(-1);
    showResult(selected);
    if (window.Chart) {
      const data = {labels: [...counts.keys()], datasets: [{label: "탐지 박스", data: [...counts.values()], backgroundColor: "#178a79", borderRadius: 3, maxBarThickness: 28}]};
      if (state.chart) {state.chart.data = data; state.chart.update("none");}
      else state.chart = new Chart($("upload-count-chart"), {type: "bar", data, options: {
        indexAxis: "y", responsive: true, maintainAspectRatio: false,
        plugins: {legend: {display: false}, tooltip: {callbacks: {label: (ctx) => `${ctx.raw}개`}}},
        scales: {x: {beginAtZero: true, ticks: {precision: 0}, grid: {color: "#edf1f5"}}, y: {grid: {display:false}}},
      }});
    }
  }

  async function refresh() {
    if (state.polling) return;
    state.polling = true;
    try {
      const response = await fetch("/api/uploads", {cache:"no-store", signal:AbortSignal.timeout(5000)});
      if (!response.ok) throw new Error(response.status === 404 ? "서버를 새 버전으로 재시작하세요." : `연결 오류 ${response.status}`);
      const body = await response.json();
      state.available = body.inference_available;
      const signature = JSON.stringify(body.models) + body.revision;
      if (signature !== state.signature) {
        const previous = $("upload-model").value;
        state.models = body.models;
        $("upload-model").replaceChildren(...body.models.map((m) => {const o = document.createElement("option"); o.value=m.id; o.textContent=m.label; return o;}));
        if (body.models.some((m) => m.id === previous)) $("upload-model").value = previous;
        state.records = body.records;
        state.signature = signature;
        render();
      }
      $("upload-submit").disabled = state.busy || !state.available || !body.models.length;
      if (!state.busy && !state.available) status(body.message, true);
      else if (!state.busy && !body.models.length) status("먼저 04 노트북에서 PCB 모델 학습을 완료하세요.", true);
      else if (!state.busy && $("upload-status").textContent === "모델 확인 중…") status("이미지를 선택하고 검사를 시작하세요.");
    } catch (error) {
      if (!state.busy) status(error.message + " 학습용 Python으로 서버를 실행하세요.", true);
      $("upload-submit").disabled = true;
    } finally {state.polling=false;}
  }
  function readBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(",")[1]);
      reader.onerror = () => reject(new Error("파일을 읽지 못했습니다."));
      reader.readAsDataURL(file);
    });
  }
  $("upload-files").addEventListener("change", () => {
    const files = [...$("upload-files").files];
    $("upload-selection").textContent = files.length ? `${files.length}장 선택 · ${files.map((f) => f.name).join(", ")}` : "아직 선택한 이미지가 없습니다.";
  });
  controls.slice(0,3).forEach((id) => $(id).addEventListener("change", () => {state.selected=null; render();}));
  $("upload-model").addEventListener("change", () => {
    const model=state.models.find(m=>m.id===$("upload-model").value);
    if(model)window.dispatchEvent(new CustomEvent("pcb:model-selected",{detail:model}));
  });
  $("upload-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy) return;
    const files = [...$("upload-files").files];
    if (!files.length || files.length > 20) return status("이미지를 1~20장 선택하세요.", true);
    if (files.some((f) => f.size > 12*1024*1024)) return status("이미지는 파일당 12MB 이하여야 합니다.", true);
    const config = settings();
    if (!config.model_id) return status("학습된 모델을 선택하세요.", true);
    state.busy = true;
    controls.forEach((id) => $(id).disabled = true);
    $("upload-submit").disabled = true;
    const failures = []; let completed = 0;
    try {
      for (let index=0; index<files.length; index++) {
        const file = files[index];
        status(`${index+1}/${files.length} 검사 중 · ${file.name} (첫 실행은 모델 로딩이 필요합니다)`);
        try {
          const payload = {...config, request_id:crypto.randomUUID().replaceAll("-", ""), filename:file.name, image_base64:await readBase64(file)};
          const response = await fetch("/api/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
          const record = await response.json();
          if (!response.ok) throw new Error(record.error || "추론에 실패했습니다.");
          state.records = state.records.filter((r) => r.id !== record.id).concat(record);
          state.selected = record.id;
          completed++;
          render();
        } catch (error) {failures.push(`${file.name}: ${error.message}`);}
      }
    } finally {
      state.busy = false;
      controls.forEach((id) => $(id).disabled = false);
      await refresh();
      status(`${completed}/${files.length}장 검사 완료${failures.length ? " · " + failures.join(" / ") : " · 박스 이미지와 누적 통계에 반영했습니다."}`, Boolean(failures.length));
    }
  });
  render(); refresh(); setInterval(refresh, 2000);
})();
