"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const labels = {precision: "Precision", recall: "Recall", map50: "mAP50", map50_95: "mAP50–95"};
  const keys = Object.keys(labels);
  const colors = {val: "#497ed8", test: "#178a79"};
  const state = {records: [], revision: null, dataset: null, group: null, modelHash: null, detail: "test", charts: {}, busy: false};
  const percent = (value) => value == null ? null : value * 100;
  const formatted = (value) => value == null ? "—" : `${(value * 100).toFixed(2)}%`;
  const date = (value) => value ? new Date(value).toLocaleString("ko-KR", {hour12: false}) : "실행 시각 미기록";
  const modelName = (record) => record.model.path.replaceAll("\\", "/").split("/").slice(-3, -2)[0] || "model";
  const sourceName = (record) => record.source === "console_import" ? "기존 콘솔 로그 · 반올림된 값" : "평가 자동 수집";
  const latest = (records, split) => records.filter((r) => r.split === split).at(-1);

  function options(id, entries, selected) {
    const select = $(id);
    select.replaceChildren(...entries.map(([value, text]) => {
      const option = document.createElement("option");
      option.value = value; option.textContent = text; return option;
    }));
    select.value = selected;
  }

  function refreshSelection() {
    const datasets = [...new Set(state.records.map((r) => r.dataset))];
    if ($("follow").checked && state.records.length) {
      const newest = state.records.at(-1);
      state.dataset = newest.dataset; state.group = newest.group_id; state.modelHash = null;
    }
    if (!state.modelHash && !datasets.includes(state.dataset)) state.dataset = datasets.at(-1);
    if (state.modelHash && !datasets.includes(state.dataset)) datasets.push(state.dataset);
    options("dataset", datasets.map((name) => [name, name]), state.dataset);
    const byDataset = state.records.filter((r) => r.dataset === state.dataset && (!state.modelHash || r.model.sha256 === state.modelHash));
    const groups = new Map();
    byDataset.forEach((r) => { groups.delete(r.group_id); groups.set(r.group_id, r); });
    const groupList = [...groups.entries()].reverse();
    if ($("follow").checked || !groups.has(state.group)) state.group = groupList[0]?.[0];
    options("group", groupList.map(([id, r]) => [id,
      `${modelName(r)} · ${r.model.sha256.slice(0, 8)} · ${r.evaluation.imgsz}px · conf ${r.evaluation.conf}`]), state.group);
  }

  function draw(id, type, chartLabels, datasets, horizontal = false) {
    if (state.charts[id]) {
      state.charts[id].data.labels = chartLabels;
      state.charts[id].data.datasets = datasets;
      state.charts[id].update(window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "none" : undefined);
      return;
    }
    const valueAxis = {min: 0, max: 100, ticks: {callback: (v) => `${v}%`}, grid: {color: "#edf1f5"}};
    const categoryAxis = {grid: {display: false}, ticks: {autoSkip: false, maxRotation: 0}};
    state.charts[id] = new Chart($(id), {
      type,
      data: {labels: chartLabels, datasets},
      options: {
        responsive: true, maintainAspectRatio: false,
        indexAxis: horizontal ? "y" : "x",
        animation: {duration: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 300},
        interaction: {mode: "index", intersect: false},
        plugins: {
          legend: {position: "bottom", labels: {usePointStyle: true, padding: 20, boxWidth: 8, font: {size: 11}}},
          tooltip: {callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${ctx.raw == null ? "미평가" : Number(ctx.raw).toFixed(2) + "%"}`,
            afterTitle: (items) => {
              if (id !== "history-chart" || !items.length) return "";
              const record = state.history[items[0].dataIndex];
              return `${modelName(record)} · ${record.evaluation.imgsz}px\n${sourceName(record)}\n기록 ${date(record.recorded_at)}`;
            },
          }},
        },
        scales: {x: horizontal ? valueAxis : categoryAxis, y: horizontal ? categoryAxis : valueAxis},
      },
    });
  }

  function series(split, data) {
    return {label: split === "val" ? "Val" : "Test", data, backgroundColor: colors[split],
      borderColor: colors[split], borderRadius: 3, maxBarThickness: 32};
  }

  function cards(test, val) {
    $("metrics").replaceChildren(...keys.map((key) => {
      const card = document.createElement("div"); card.className = "metric";
      const name = document.createElement("div"); name.className = "metric-name"; name.textContent = labels[key];
      const value = document.createElement("div"); value.className = "metric-value";
      const displayed = test || val;
      value.textContent = displayed?.overall[key] == null ? "—" : (displayed.overall[key] * 100).toFixed(2);
      if (displayed?.overall[key] != null) { const unit = document.createElement("small"); unit.textContent = "%"; value.append(unit); }
      const delta = document.createElement("div"); delta.className = "metric-delta";
      if (test?.overall[key] != null && val?.overall[key] != null) {
        const difference = (test.overall[key] - val.overall[key]) * 100;
        delta.textContent = `Val 대비 ${difference >= 0 ? "+" : ""}${difference.toFixed(2)}%p`;
      } else delta.textContent = test ? "비교할 Val 결과 없음" : "Val 결과 표시 · Test 미평가";
      card.append(name, value, delta); return card;
    }));
  }

  function detail(record) {
    $("detail-val").setAttribute("aria-pressed", String(state.detail === "val"));
    $("detail-test").setAttribute("aria-pressed", String(state.detail === "test"));
    $("detail-note").textContent = record ? `${state.detail.toUpperCase()} · ${sourceName(record)}` : `${state.detail.toUpperCase()} 결과를 기다리고 있습니다.`;
    $("class-rows").replaceChildren(...(record?.classes || []).map((row) => {
      const tr = document.createElement("tr");
      [row.name, row.images ?? "—", row.instances ?? "—", ...keys.map((key) => formatted(row[key]))].forEach((value, index) => {
        const td = document.createElement("td"); td.textContent = value;
        if (index === 4 && row.recall != null && row.recall < 0.7) td.className = "low-recall";
        tr.append(td);
      });
      return tr;
    }));
  }

  function render() {
    refreshSelection();
    const selected = state.records.filter((r) => r.dataset === state.dataset && r.group_id === state.group && (!state.modelHash || r.model.sha256 === state.modelHash));
    $("content").hidden = selected.length === 0;
    $("empty").hidden = selected.length !== 0;
    if (!selected.length) {
      $("empty").textContent = "선택한 가중치의 평가 기록이 없습니다. 아래 평가 모델을 확인하고 라벨 평가 실행을 누르세요.";
      return;
    }
    const val = latest(selected, "val"), test = latest(selected, "test");
    $("metric-title").textContent = test ? "선택한 모델 · Test" : "선택한 모델 · Val (Test 미평가)";
    drawQuality(test || val);
    cards(test, val);
    $("test-meta").textContent = `${(test || val).image_count ?? "—"}장 · ${(test || val).instance_count}개 결함 · SHA ${(test || val).model.sha256.slice(0, 8)}`;
    draw("overall-chart", "bar", Object.values(labels), ["val", "test"].map((split) =>
      series(split, keys.map((key) => percent(({val, test})[split]?.overall[key])))));
    const rows = [...new Map([...(val?.classes || []), ...(test?.classes || [])].map((r) => [r.id, r])).values()].sort((a,b) => a.id - b.id);
    const metric = $("class-metric").value;
    draw("class-chart", "bar", rows.map((r) => r.name), ["val", "test"].map((split) => {
      const byId = new Map((({val, test})[split]?.classes || []).map((r) => [r.id, r]));
      return series(split, rows.map((row) => percent(byId.get(row.id)?.[metric])));
    }), true);
    state.history = state.records.filter((r) => r.dataset === state.dataset && r.split === "test");
    $("history-count").textContent = `${state.history.length}회 기록`;
    const lineColors = ["#497ed8", "#178a79", "#b7822d", "#8963b4"];
    draw("history-chart", "line", state.history.map((_, i) => `평가 ${i + 1}`), keys.map((key, index) => ({
      label: labels[key], data: state.history.map((r) => percent(r.overall[key])),
      borderColor: lineColors[index], backgroundColor: lineColors[index], borderWidth: 2,
      pointRadius: 4, pointHoverRadius: 6, tension: 0, spanGaps: false,
      borderDash: index % 2 ? [5, 3] : [],
    })));
    detail(({val, test})[state.detail]);
    $("provenance").replaceChildren(...[val, test].filter(Boolean).map((record) => {
      const p = document.createElement("p");
      p.textContent = `${record.split.toUpperCase()} · ${sourceName(record)} · 평가 ${date(record.measured_at)} · 기록 ${date(record.recorded_at)} · ${record.model.path} · 설정 ${JSON.stringify(record.evaluation)} · 결과 ${record.save_dir || "—"}`;
      return p;
    }));
  }

  async function poll() {
    if (state.busy) return;
    state.busy = true;
    try {
      if (!window.Chart) throw new Error("Chart.js 파일을 불러오지 못했습니다.");
      const response = await fetch("/api/evaluations", {cache: "no-store", signal: AbortSignal.timeout(4500)});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const body = await response.json();
      if (body.revision !== state.revision) {
        state.records = body.records;
        if (state.modelHash) state.group = null;
        render();
        state.revision = body.revision;
      }
      $("warning").hidden = !body.warnings.length;
      $("warning").textContent = body.warnings.length ? `일부 평가 기록을 읽지 못했습니다: ${body.warnings.join(" / ")}` : "";
      $("connection").textContent = "● 연결됨 · 2초 자동 갱신";
      $("connection").classList.remove("offline");
      $("updated").textContent = `마지막 확인 ${new Date().toLocaleTimeString("ko-KR", {hour12:false})} · Chart.js 4.5.1`;
    } catch (error) {
      $("connection").textContent = "연결 끊김 · 재시도 중";
      $("connection").classList.add("offline");
      $("warning").hidden = false;
      $("warning").textContent = `마지막으로 받은 결과를 유지합니다. 노트북의 대시보드 시작 셀 또는 python pcb_dashboard.py serve를 실행하세요. ${error.message}`;
    } finally { state.busy = false; }
  }
  function drawQuality(record) {
    const data = record.classes.filter(r => r.precision != null && r.recall != null).map(r => ({x:r.recall*100,y:r.precision*100,r:4+10*(r.map50 || 0),name:r.name}));
    if (state.charts.quality) {state.charts.quality.data.datasets[0].data=data; state.charts.quality.update(); return;}
    state.charts.quality = new Chart($("quality-chart"), {type:"bubble",data:{datasets:[{label:"클래스 · 원 크기 = AP50",data,backgroundColor:"#16a39899",borderColor:"#087f75"}]},options:{responsive:true,maintainAspectRatio:false,scales:{x:{min:0,max:100,title:{display:true,text:"Recall (%)"}},y:{min:0,max:100,title:{display:true,text:"Precision (%)"}}},plugins:{tooltip:{callbacks:{label:c=>`${c.raw.name}: R ${c.raw.x.toFixed(1)}% · P ${c.raw.y.toFixed(1)}%`}}}}});
  }
  window.addEventListener("pcb:model-selected", event => {
    const model = event.detail;
    state.dataset=model.dataset; state.modelHash=model.sha256; state.group=null;
    $("follow").checked=false; render();
  });
  $("dataset").addEventListener("change", () => {state.dataset = $("dataset").value; state.modelHash=null; state.group = null; $("follow").checked=false; render();});
  $("group").addEventListener("change", () => {state.group = $("group").value; $("follow").checked = false; render();});
  $("follow").addEventListener("change", render);
  $("class-metric").addEventListener("change", render);
  ["val", "test"].forEach((split) => $("detail-" + split).addEventListener("click", () => {state.detail = split; render();}));
  $("refresh").addEventListener("click", poll);
  if (window.Chart) {
    Chart.defaults.color = "#657787";
    Chart.defaults.font.family = '"Segoe UI", "Malgun Gothic", sans-serif';
  }
  poll();
  setInterval(poll, 2000);
})();
