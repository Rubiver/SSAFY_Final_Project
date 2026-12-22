"use strict";
// Virtual cell: camera video, view from above and the Dobot from the side. Positions come from the
// server ten times a second while the line runs; the drawing glides between them.
(() => {
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  let layout = null, goal = null, shown = null, moving = [], videoBusy = false;

  const add = (parent, tag, attributes = {}, text) => {
    const node = document.createElementNS(NS, tag);
    set(node, attributes);
    if (text) node.textContent = text;
    parent.append(node);
    return node;
  };
  const set = (node, attributes) => Object.entries(attributes).forEach(([k, v]) => node.setAttribute(k, v));
  const points = (list) => list.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ");
  // Seen from above, with the Dobot at the top: robot Y runs to the right, robot X downwards.
  const above = ([x, y]) => [y, x];
  const side = ([x, y, z]) => [Math.hypot(x, y), -z];
  const top = {}, profile = {};

  function build() {
    const svg = $("cell-top"), [y0, y1] = layout.belt_y, bx = layout.belt_x;
    add(svg, "polygon", {points: points(layout.view.map(above)), class: "cell-view"});
    add(svg, "rect", {x: y0, y: bx - layout.rail_half, width: y1 - y0, height: 2 * layout.rail_half, class: "cell-rail"});
    add(svg, "rect", {x: y0, y: bx - layout.belt_half, width: y1 - y0, height: 2 * layout.belt_half, class: "cell-belt"});
    add(svg, "polygon", {points: points(layout.view.map(above)), class: "cell-view-edge"});
    add(svg, "line", {x1: layout.aim[1], x2: layout.aim[1], y1: bx - layout.belt_half, y2: bx + layout.belt_half, class: "cell-stop"});
    add(svg, "text", {x: y1 - 12, y: bx + 62, class: "cell-label light", "text-anchor": "end"}, "컨베이어 →");
    add(svg, "rect", {x: layout.bin[1] - 60, y: layout.bin[0] - 60, width: 120, height: 120, class: "cell-bin"});
    add(svg, "text", {x: layout.bin[1], y: layout.bin[0] - 68, class: "cell-label", "text-anchor": "middle"}, "불량함");
    const b = layout.base_half;
    add(svg, "rect", {x: -b, y: -b, width: 2 * b, height: 2 * b, class: "cell-base"});
    add(svg, "text", {x: 0, y: -b + 22, class: "cell-label", "text-anchor": "middle"}, "Dobot");
    const [cx, cy] = layout.camera;
    add(svg, "rect", {x: cy - 45, y: cx - 12, width: 90, height: 25, class: "cell-camera"});
    add(svg, "text", {x: cy, y: cx + 32, class: "cell-label", "text-anchor": "middle"}, "D435i");
    top.board = add(svg, "rect", {class: "cell-board"});
    top.target = add(svg, "path", {d: "M-14 0H14M0 -14V14", class: "cell-target"});
    top.arm = add(svg, "polyline", {class: "cell-arm"});
    top.tool = add(svg, "circle", {r: 10, class: "cell-tool"});

    const view = $("cell-side"), floor = -layout.belt_z;
    add(view, "line", {x1: -90, x2: 430, y1: floor, y2: floor, class: "cell-floor"});
    add(view, "text", {x: 424, y: floor + 44, class: "cell-label", "text-anchor": "end"}, "벨트·불량함 높이");
    add(view, "path", {d: `M${-b} 138V60L-40 0H40L${b} 60V138Z`, class: "cell-base"});
    profile.board = add(view, "rect", {height: 5, class: "cell-board"});
    profile.arm = add(view, "polyline", {class: "cell-arm"});
    profile.joints = [0, 1, 2].map(() => add(view, "circle", {r: 8, class: "cell-joint"}));
    profile.tool = add(view, "rect", {width: 22, height: 8, class: "cell-tool"});
    moving = [...Object.values(top), ...Object.values(profile)].flat();
    moving.forEach((n) => n.toggleAttribute("hidden", true));       // nothing to show before the first run
  }

  // Glide towards the newest position. Text and true/false values switch at once.
  const blend = (from, to, part) => {
    if (typeof to === "number" && typeof from === "number") return from + (to - from) * part;
    if (Array.isArray(to) && Array.isArray(from)) return to.map((v, i) => blend(from[i], v, part));
    if (to && from && typeof to === "object") return Object.fromEntries(Object.keys(to).map((k) => [k, blend(from[k], to[k], part)]));
    return to;
  };

  function draw() {
    requestAnimationFrame(draw);
    if (!goal) return;
    if (!shown) moving.forEach((n) => n.toggleAttribute("hidden", false));
    const fresh = shown?.board && goal.board && Math.abs(shown.board.y - goal.board.y) > 250;   // next board on the belt
    shown = blend(fresh ? {...shown, board: null} : shown, goal, 0.25);
    const {board, tool, arm, target} = shown, size = layout.board_mm;
    [top.board, profile.board].forEach((n) => n.toggleAttribute("hidden", !board));
    if (board) {
      const deep = size * Math.min(1, board.ratio), wide = size * Math.min(1, 1 / board.ratio);
      set(top.board, {x: -wide / 2, y: -deep / 2, width: wide, height: deep,
        transform: `translate(${board.y} ${board.x}) rotate(${board.deg})`});
      set(profile.board, {x: Math.hypot(board.x, board.y) - deep / 2, width: deep, y: -board.z});
    }
    top.target.toggleAttribute("hidden", !target);
    if (target) set(top.target, {transform: `translate(${target[1]} ${target[0]})`});
    set(top.arm, {points: points(arm.map(above))});
    set(top.tool, {cx: tool[1], cy: tool[0]});
    const bent = arm.map(side);
    set(profile.arm, {points: points(bent)});
    profile.joints.forEach((n, i) => set(n, {cx: bent[i][0], cy: bent[i][1]}));
    set(profile.tool, {x: bent[3][0] - 11, y: bent[3][1] - 8});
    [top.tool, profile.tool].forEach((n) => n.classList.toggle("on", shown.suction));
  }

  function video() {
    if (videoBusy || document.hidden) return;
    videoBusy = true;
    const next = new Image();
    next.onload = () => {$("live").src = next.src; $("live").hidden = false; $("live-empty").hidden = true; videoBusy = false;};
    next.onerror = () => {videoBusy = false;};
    next.src = `/line/live.jpg?t=${Date.now()}`;
  }

  async function poll() {
    let pause = 1000;                                // nothing moves while the line is stopped
    const simulated = document.querySelector("[name=mode]:checked").value === "simulation";
    // Real devices: the D435i picture the line itself received, without the drawings of the virtual cell.
    $("cell-title").textContent = simulated ? "가상 작업 셀" : "D435i 실시간 영상";
    $("cell-drawings").hidden = !simulated;
    if (!simulated) {
      $("cell-facts").textContent = "초록 선: 찾은 PCB · 파란 띠: 멈추는 범위(roi 가운데)";
      if (!document.hidden) video();
      setTimeout(poll, 400);
      return;
    }
    if (simulated && !document.hidden) {
      try {
        const response = await fetch("/api/line/scene", {cache: "no-store", signal: AbortSignal.timeout(3000)});
        const body = await response.json();
        if (!layout) {layout = body.layout; build();}
        goal = body.state;
        if (body.running) pause = 100;
        if (goal) {
          const {tool, target, suction, board} = goal;
          $("cell-facts").textContent = `흡착컵 X ${tool[0].toFixed(0)} · Y ${tool[1].toFixed(0)} · Z ${tool[2].toFixed(0)} mm` +
            (target ? ` → 목표 X ${target[0].toFixed(1)} · Y ${target[1].toFixed(1)} mm` : "") +
            (board?.held ? " · 보드 흡착 중" : suction ? " · 흡착 켜짐" : "");
          video();
        }
      } catch { /* line.js already shows a lost connection */ }
    }
    setTimeout(poll, pause);
  }
  poll(); draw();
})();
