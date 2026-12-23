"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const STATES = {IDLE:"대기", PREPARE:"준비 중", FEED:"투입", CAPTURE:"촬영", JUDGE:"판정", DOBOT:"불량 분류", PALLET:"불량품 반출 대기", RELEASE:"양품 배출", ARM:"양품 이송", LOAD:"적재 확인", ERROR:"정지 · 확인 필요", ESTOP:"비상정지"};
  const RESULT = {OK:"양품", NG:"불량"};
  const mode = () => document.querySelector("[name=mode]:checked").value;
  let selected = null, latest = null, sequence = 0;

  const el = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const pct = (v) => v == null ? "—" : `${(v * 100).toFixed(1)}%`;
  const num = (v, digits, unit) => v == null ? "—" : `${v.toFixed(digits)}${unit}`;

  const tally = (names) => {
    const counts = new Map();
    names.forEach((name) => counts.set(name, (counts.get(name) || 0) + 1));
    return [...counts].map(([name, n]) => n > 1 ? `${name} ×${n}` : name).join(", ");
  };

  function renderFrame(data) {
    const cycle = selected == null ? null : data.cycles.find((c) => c.number === selected && c.image_url);
    const live = data.current;
    const shown = cycle || live;
    $("follow").hidden = !cycle;
    $("frame").hidden = !shown;
    $("frame-empty").hidden = Boolean(shown);
    $("verdict").hidden = !shown;
    $("original").hidden = !shown?.original_url;
    if (shown?.original_url) $("original").href = shown.original_url;
    if (!shown) {$("frame-title").textContent = "검사 프레임"; $("facts").replaceChildren(); return;}
    if ($("frame").getAttribute("src") !== shown.image_url) $("frame").src = shown.image_url;
    $("frame").alt = `${shown.pcb_id} 판정 프레임: ${RESULT[shown.result] || "미판정"}`;
    $("frame-title").textContent = `${shown.pcb_id} · ${shown.source}`;
    // A board that could not be judged has no result and no inspection; it goes the defective way.
    $("verdict").textContent = RESULT[shown.result] || "미판정";
    $("verdict").dataset.result = shown.result || "NG";
    const inspection = !cycle || cycle.number === live?.number ? live?.inspection : null;
    const defects = inspection ? inspection.defects.map((d) => d.class_name) : shown.defects;
    const facts = shown.result ? [["검출 결함", tally(defects || []) || "없음"]] :
      [["판정", "판정하지 못해 불량 쪽으로 보냄"], ["이유", shown.reason || "자동 복구 기록 확인"]];
    if (inspection) facts.push(
      ["중심 (px)", inspection.center_px.map((v) => v.toFixed(0)).join(", ")],
      live.target ? ["흡착 좌표 (mm)", `${live.target.x_mm.toFixed(1)}, ${live.target.y_mm.toFixed(1)}`] :
        // A good board is not picked, and without a calibration it has no robot coordinates.
        ["Dobot 좌표 (mm)", inspection.robot ? `${inspection.robot.x_mm.toFixed(1)}, ${inspection.robot.y_mm.toFixed(1)}` : "없음 (캘리브레이션 없음)"],
      ["회전각", `${inspection.angle_deg.toFixed(1)}°`],
      ["판정 시간", `${inspection.timing_ms.total.toFixed(0)} ms`]);
    if (inspection?.settings?.calibration_mismatch) facts.push(["캘리브레이션", "카메라와 맞지 않아 검사에 쓰지 않음 · calibrate 다시 필요"]);
    $("facts").replaceChildren(...facts.map(([k, v]) => {const d = el("div"); d.append(el("dt", k), el("dd", v)); return d;}));
  }

  function renderMetrics(s) {
    const cards = [
      s.judge_accuracy == null && s.cycles ? ["판정", `${s.ng} / ${s.ok + s.ng}`, "불량 / 판정한 보드 · 정답이 없어 정확도는 계산 안 함"] :
      ["판정 정확도", pct(s.judge_accuracy), `불량 놓침 ${s.missed_defective} · 양품 오판 ${s.false_reject}`],
      ["처리 성공률", pct(s.handling_success), `재시도 없이 ${pct(s.first_try_success)}`],
      ["평균 사이클", num(s.cycle_s, 1, "초"), latest?.simulated === false ? "실제 시간" : "장비 시간은 가정값"],
      ["평균 판정 시간", num(s.inference_ms, 0, "ms"), "위치 검출 + YOLO 실측"],
      ["흡착 위치 오차", num(s.position_error_mm.mean, 2, "mm"), `최대 ${num(s.position_error_mm.max, 2, "mm")} · 목표 ±3mm`],
    ];
    $("metrics").replaceChildren(...cards.map(([name, value, note]) => {
      const card = el("div", null, "metric");
      card.append(el("div", name, "metric-name"), el("div", value, "metric-value"), el("div", note, "metric-delta"));
      return card;
    }));
  }

  function renderCycles(data) {
    const signature = `${data.run?.id}:${data.cycles.length}:${selected}`;
    if ($("cycles").dataset.signature === signature) return;
    $("cycles").dataset.signature = signature;
    $("no-cycles").hidden = data.cycles.length > 0;
    $("cycles").replaceChildren(...[...data.cycles].reverse().map((c) => {
      const row = el("tr");
      row.setAttribute("aria-selected", String(c.number === selected));
      const name = el("td");
      if (c.image_url) {
        name.append(el("button", c.pcb_id));
        row.addEventListener("click", () => {selected = c.number; render(latest);});
      } else name.textContent = c.pcb_id;
      const retries = Object.values(c.retries).reduce((a, b) => a + b, 0);
      row.append(name, el("td", c.truth ? `${RESULT[c.truth]} (${c.source})` : "—"),
        el("td", c.result ? RESULT[c.result] : (c.note || "미판정"), c.result && (!c.truth || c.result === c.truth) ? "" : "bad"),
        el("td", tally(c.defects) || "—"),
        el("td", c.route || `중단: ${c.error}`, c.route ? "" : "bad"),
        el("td", String(retries)), el("td", num(c.position_error_mm, 2, " mm")), el("td", num(c.cycle_s, 1, "초")));
      return row;
    }));
  }

  function render(data) {
    if (latest?.run?.id !== data.run?.id) selected = null;
    latest = data;
    $("status").dataset.state = data.state;
    $("state").textContent = STATES[data.state];
    $("message").textContent = data.message;
    $("progress").textContent = data.run ? `${data.cycles.length} / ${data.run.total}장 · 모델 ${data.run.model} · 판정 기준 ${data.run.shots}장 평균 ${data.run.conf}${data.run.conf_source ? " (직접 입력)" : ""}` : "";
    document.querySelectorAll(".step").forEach((n) => n.classList.toggle("active", n.dataset.step === data.state));
    const rejected = (c) => /불량|팔레트/.test(c.route || "");
    const pallet = data.pallet || {};
    $("ng-label").textContent = pallet.enabled ? "팔레트" : "불량함";
    $("count-ng").textContent = pallet.enabled ? `${pallet.count}/${pallet.capacity}` : data.cycles.filter(rejected).length;
    $("count-ng").classList.toggle("full", Boolean(pallet.full));
    $("empty-pallet").hidden = !pallet.enabled;
    $("empty-pallet").disabled = !pallet.count || data.state === "DOBOT";
    $("fill-pallet").hidden = !pallet.enabled;
    $("fill-pallet").disabled = Boolean(pallet.full) || data.state === "DOBOT";
    $("count-ok").textContent = data.cycles.filter((c) => c.route && !rejected(c)).length;
    const blocked = data.state === "ERROR" || data.state === "ESTOP";
    const real = mode() === "hardware";
    $("hardware-fields").hidden = !real;
    $("simulation-fields").hidden = real;
    $("faults").hidden = real;
    $("hardware-problem").textContent = data.hardware_problem || "";
    document.querySelectorAll("[name=mode]").forEach((n) => n.disabled = data.running);
    $("conf").disabled = data.running;
    $("conf").placeholder = `기본 ${data.saved_conf ?? 0.25}`;
    $("start").disabled = data.running || blocked || real && (Boolean(data.hardware_problem) || !$("area").checked);
    $("stop").disabled = !data.running;
    $("reset").disabled = !blocked;
    document.querySelectorAll("[data-fault]").forEach((b) => b.disabled = !data.running || data.state === "PREPARE");
    $("devices").replaceChildren(...(data.devices.length ? data.devices.map((d) => {
      const item = el("li");
      item.append(el("span", d.name), el("span", d.state, /실패|비상정지|전원|점검/.test(d.state) ? "fault" : ""));
      return item;
    }) : [el("li", "시작하면 장비 상태가 표시됩니다.")]));
    $("events").replaceChildren(...((data.events || []).length ? data.events.map((e) => {
      const item = el("li");
      item.title = e.message;
      item.append(el("span", `${e.time.slice(11)} ${e.pcb_id || ""} · ${e.kind}`), el("span", e.action, /미판정|지나감/.test(e.kind) ? "fault" : ""));
      return item;
    }) : [el("li", "자동 복구한 문제가 없습니다.")]));
    // One part failing to draw must not blank the others or look like a lost connection.
    const failed = [];
    for (const [name, part] of [["검사 프레임", () => renderFrame(data)], ["지표", () => renderMetrics(data.summary)],
                                ["사이클 기록", () => renderCycles(data)]]) {
      try {part();} catch (error) {console.error(error); failed.push(`${name}: ${error.message}`);}
    }
    $("render-error").textContent = failed.length ? `화면 표시 오류 (서버 로그가 아닌 브라우저 문제): ${failed.join(" · ")}` : "";
  }

  // Responses can arrive out of order; only the newest request may update the screen.
  async function call(path, payload) {
    const ticket = ++sequence;
    const response = await fetch(path, payload === undefined ? {cache:"no-store", signal:AbortSignal.timeout(5000)} :
      {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    if (ticket === sequence && "state" in body && "cycles" in body) render(body);   // /api/pallet/empty answers the pallet only
  }
  async function command(path, payload = {}) {
    $("error").textContent = "";
    try {await call(path, payload);} catch (error) {$("error").textContent = error.message;}
  }
  // A threshold typed here holds for the run it starts; the browser remembers the last one.
  $("conf").value = localStorage.getItem("line-conf") || "";
  const conf = () => {
    const raw = $("conf").value.trim();
    if (!raw) {localStorage.removeItem("line-conf"); return {};}
    const value = Number(raw);
    if (!(value >= 0.05 && value <= 0.95)) throw new Error("판정 기준 conf는 0.05~0.95 사이로 입력하세요.");
    localStorage.setItem("line-conf", raw);
    return {conf: value};
  };
  $("controls").addEventListener("submit", (event) => {
    event.preventDefault();
    let threshold;
    try {threshold = conf();} catch (error) {$("error").textContent = error.message; return;}
    if (mode() === "hardware") {
      const payload = {mode:"hardware", count:Number($("count").value), area_clear:$("area").checked, ...threshold};
      $("area").checked = false;      // ask again before every run
      command("/api/line/start", payload);
      return;
    }
    command("/api/line/start", {ok:Number($("ok").value), ng:Number($("ng").value), speed:Number($("speed").value), ...threshold});
  });
  $("estop").addEventListener("click", () => command("/api/line/estop"));
  $("stop").addEventListener("click", () => command("/api/line/stop"));
  $("reset").addEventListener("click", () => command("/api/line/reset"));
  $("empty-pallet").addEventListener("click", () => {
    if (confirm("팔레트의 불량 PCB를 모두 치웠나요? 적재 수를 0으로 되돌립니다.")) command("/api/pallet/empty", {}).then(() => call("/api/line").catch(() => {}));
  });
  $("fill-pallet").addEventListener("click", () => {
    if (confirm("시험용: 실제로 쌓지 않고 팔레트 적재 수를 최대로 만듭니다. 벨트가 보드를 기다리는 중이면 바로, 다른 동작 중이면 그 동작을 끝낸 뒤 반출 대기로 멈춥니다.")) command("/api/pallet/fill", {}).then(() => call("/api/line").catch(() => {}));
  });
  $("follow").addEventListener("click", () => {selected = null; render(latest);});
  [...document.querySelectorAll("[name=mode]"), $("area")].forEach((n) => n.addEventListener("change", () => latest && render(latest)));
  document.querySelectorAll("[data-fault]").forEach((b) => b.addEventListener("click", () => command("/api/line/fault", {kind:b.dataset.fault})));
  (async function poll() {
    try {await call("/api/line");} catch {
      $("state").textContent = "연결 끊김";
      $("message").textContent = "서버가 실행 중인지 확인하세요.";
    }
    setTimeout(poll, 400);
  })();
})();
