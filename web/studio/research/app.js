import {
  L,
  lang,
  programs,
  actions,
  tools,
  metrics,
  tissues,
  research,
  reasons,
  split,
} from "./locales.js";
import {
  $,
  all,
  html,
  icon,
  btn,
  tool,
  options,
  fmt,
  time,
  letter,
  definition,
  local,
  modal,
  toast,
  warn,
  api,
  show,
  select,
  safe,
  bind,
  bindChoices,
  confirmChoice,
  file,
  Failure,
} from "./ui.js";
import { paintInspector, findings } from "./charts.js";
import { bindTheme } from "./appearance.js";

const nav = [
  ["sim", L("시뮬레이터", "Simulator")],
  ["setup", L("시험대 설정", "Rig design")],
  ["library", L("프로젝트", "Projects")],
  ["studies", L("벤치마크", "Benchmark")],
  ["board", L("리더보드", "Leaderboard")],
];
const shortNav = {
  sim: L("시뮬레이터", "Sim"),
  setup: L("시험대", "Rig"),
  library: L("프로젝트", "Projects"),
  studies: L("벤치마크", "Tests"),
  board: L("리더보드", "Ranks"),
};
const cameras = [
  ["spine", L("척추", "Spine")],
  ["arm", L("로봇", "Robot")],
  ["detail", L("작업 부위", "Site")],
  ["cut", L("절단면", "Section")],
  ["interface", L("조직 접촉", "Contact")],
  ["response", L("유량·열", "Flow")],
];
const tabs = [
  ["signals", L("측정값", "Signals")],
  ["events", L("이벤트", "Events")],
  ["joints", L("로봇", "Robot")],
  ["score", L("평가", "Results")],
];
const s = {
  packet: null,
  view: null,
  mode: "sim",
  panel: "signals",
  metric: "force",
  busy: false,
  playing: false,
  project: null,
  dirty: false,
  saved: true,
  changePage: null,
  config: null,
  storageKey: "research.draft.1",
};
function layout() {
  $("shell").innerHTML = `
 <header id="nav" class="row">
 <div class="brand row"><svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path d="M1 5h10.5a9.4 9.4 0 1 0 17 0H31v26H1Z"/><circle cx="20" cy="9" r="6"/></svg><span>DrillBench <em>Studio</em></span></div>
 <nav class="row" aria-label="${L("메인 메뉴", "Main menu")}">${nav.map(([key, t]) => `<button aria-label="${t}" data-page="${key}"><span>${t}</span><span class="shortNav">${shortNav[key]}</span></button>`).join("")}</nav>
 <div class="headerRight row">
 <button id="status" class="ghost small" title="${L("실행 환경과 데이터 출처", "Runtime and sources")}"><i class="dot"></i><span id="device">Local</span></button>
 <span class="rule"></span>
 ${tool("help", "circle-help", L("사용 안내", "User guide"), "ghost")}
 ${tool("theme", "moon", "", "ghost")}
 <button id="language" class="ghost small" aria-label="${L("Switch to English", "한국어로 변경")}">${icon("globe", 16)}${L("EN", "한국어")}</button>
 </div></header>
 <main id="sim">
 <div id="projectBar" class="row">
 <div class="nameGroup">
 <div class="row"><h1 id="title">DrillBench Studio</h1><span id="draft" class="quiet"></span></div>
 <div class="row subtitle" id="context"></div>
 </div>
 <div class="barActions row">
 ${tool("open", "folder-open", L("프로젝트 파일 열기", "Open project file"), "")}
 ${btn("save", "save", L("저장", "Save"))}
 ${btn("export", "download", L("내보내기", "Export"))}
 ${btn("new", "plus", L("새 실험", "New trial"), "primary")}
 </div></div>
 <div class="lab" id="lab">
 <section class="scene panel" id="scenePanel" aria-label="${L("3D 뷰어", "3D viewer")}">
  <div class="cameraBar row"><div class="row cameraButtons">${cameras.map(([k, label]) => `<button id="${k}" data-cam="${k}">${label}</button>`).join("")}</div>
   <div class="row cameraActions">${tool("reset", "rotate-ccw", L("시점 초기화", "Reset view"), "ghost")}${tool("full", "maximize", L("전체 화면", "Fullscreen"), "ghost")}</div>
  </div>
  <div id="box">
   <canvas id="gl" tabindex="0" aria-label="${L("3D 척추와 로봇. 방향키로 회전, Shift 키로 이동, 더하기·빼기로 확대·축소", "3D spine and robot. Arrow keys rotate, Shift pans, plus and minus zoom.")}"></canvas>
   <svg id="marks" aria-hidden="true"></svg>
   <div class="sceneCaption"><span class="mono" id="sceneName">L4</span><span id="sceneStatus"></span></div>
   <div id="viewTools">
    ${tool("zoomin", "zoom-in", L("확대", "Zoom in"), "ghost")}
    ${tool("zoomout", "zoom-out", L("축소", "Zoom out"), "ghost")}
    <span></span>
    ${tool("labels", "scan", L("해부 구조 이름", "Toggle labels"), "ghost on")}
    ${tool("overlayToggle", "route", L("이동 경로와 경계", "Trajectory and planes"), "ghost")}
   </div>
   <svg id="compass" viewBox="0 0 64 64" aria-hidden="true"></svg>
   <span id="scale"></span>
  <span id="goalKey" class="sceneKey" hidden></span>
  <div id="flowKey" class="sceneKey" hidden>
   <span>${L("합성 회로", "Model circuit")}<b id="flowRate"></b> a.u./s</span>
   <span class="flowLegend"><i></i>${L("열림", "Opened")} <b id="flowOpen"></b> <i></i>${L("차단 ≥80%", "Seal ≥80%")} <b id="flowSeal"></b></span>
   <span>${L("단면 열", "Heat")} 0<i class="heatScale"></i>2.4+ a.u.</span>
  </div>
   <button id="tipOffscreen" hidden>${L("공구 위치 보기", "Locate tool")} ${icon("arrow-up-right", 13)}</button>
   <div id="loading" class="row">${icon("loader-circle", 18)}<span id="loadingLabel">${L("CT와 시험대를 준비합니다", "Preparing CT and rig")}</span></div>
   <div id="lost" class="errorMsg" hidden>${L("3D 연결 복구 중", "Restoring 3D context")}</div>
  </div>
  <div class="row layers" aria-label="${L("조직 표시", "Visible layers")}">
   ${[23, 71, 63, 50, 53, 91].map((k) => `<button data-layer="${k}" title="${k === 91 ? L("공구", "Tool") : tissues[k]}"><i></i>${k === 91 ? L("공구", "Tool") : tissues[k]}</button>`).join("")}
  </div>
 </section>
 <div class="sensors" id="sensors">
 ${[
   ["scope", L("가상 내시경", "Endoscope")],
   ["section", L("CT 축상 단면", "Axial CT")],
 ]
   .map(
     ([k, title]) => `<button class="feed panel" id="${k}Zoom" aria-label="${title}">
   <span class="row feedHead"><strong>${title}</strong>${icon("expand", 14)}</span>
   <span class="image"><img id="${k}" alt="${title}"></span>
   <span class="feedNote" id="${k}Note"></span>
  </button>`,
   )
   .join("")}
 </div>
 <aside id="inspect" class="panel inspector">
 <div class="row" id="panelTabs">${tabs.map(([k, label]) => `<button data-panel="${k}">${label}</button>`).join("")}</div>
 <div class="panelScroll">
 <section id="signals">
 <div class="row chartHead">
  <select id="metric" aria-label="${L("그래프 지표", "Plot metric")}"></select>
  <strong id="reading"></strong>
 </div>
 <svg id="plot" viewBox="0 0 360 124" preserveAspectRatio="none" aria-label="${L("가상 시간별 측정값", "Signal over time")}" role="img"></svg>
 <div class="row chartAxis"><span>0.0 s</span><span id="along"></span><span>10.5 s</span>${btn("mechanics", "", "500 Hz", "ghost small")}</div>
 <div id="measures"></div>
 <div id="coverageLine" class="line row"><span>${L("골 과제 목표", "Coverage target")} 95%</span><span id="coveragePct"></span></div>
 <div class="progressBar"><span id="progress"></span><i></i></div>
 <div class="row toolReadout"><strong id="activeTool"></strong><span id="toolPosition"></span></div>
 </section>
 <section id="events" hidden>
  <p class="note">${L("이벤트를 선택하면 해당 시점의 관측과 자세를 표시합니다.", "Choose an event to inspect the synchronized frame.")}</p>
  <div id="eventList"></div>
 </section>
 <section id="joints" hidden><div id="jointReadings"></div></section>
 <section id="score" hidden><div id="reportTable"></div>${btn("printScore", "printer", L("보고서 인쇄 · PDF", "Print report / PDF"), "wide")}</section>
 </div>
 </aside>
 <aside class="panel editor" id="editor" hidden></aside>
 <div id="proof" class="panel" hidden></div>
 </div>
 <div class="strip row" id="strip">
 <div id="findings" class="row"></div><div class="row stripTools">
 ${btn("jump", "crosshair", L("관심 시점", "Focus"), "small ghost")}
 ${btn("intervene", "shield-check", L("후퇴 검산", "Retraction"), "small flat")}
 ${btn("control", "git-compare-arrows", L("무절삭 비교", "No-cut control"), "small tint")}
 </div></div>
 <section id="timelinePanel" class="panel">
 <div class="row player">
  <div class="row transport">
  ${tool("start", "skip-back", L("처음", "Start"), "ghost")}${tool("prev", "step-back", L("0.1초 전", "Previous step"), "ghost")}
  ${tool("play", "play", L("재생", "Play"), "primary")}
  ${tool("next", "step-forward", L("0.1초 후", "Next step"), "ghost")}${tool("end", "skip-forward", L("끝", "End"), "ghost")}
  <output id="clock"></output>
  <select id="speed" aria-label="${L("재생 속도", "Playback speed")}"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
  </div>
  <div id="command" class="row"></div>
  <div class="row pathControls">
    <label>${L("경로", "Path")}<select id="path"></select></label><label>${L("비교", "Compare")}<select id="compare"></select></label>
    ${btn("fork", "git-branch", L("경로 분기", "Branch"), "flat")}
  </div>
 </div>
 <div id="track">
  <div id="pins"></div><div id="phases"></div>
  <div id="needle"></div>
  <input type="range" id="timeline" min="0" max="105" step="1" value="0" aria-label="${L("시뮬레이션 시점", "Simulation time")}">
 </div>
 <div id="ruler">${Array.from({ length: 8 }, (_, i) => `<span>${fmt(i * 1.5, 1)}</span>`).join("")}</div>
 </section>
 </main>
 <main id="library" class="page" hidden></main>
 <main id="studies" class="page" hidden></main>
 <footer id="foot" class="row"><span>${research}</span><span id="build">Research Edition　·　${world.version}</span></footer>
 <section id="paper" hidden></section>`;
}
layout();
bindTheme();

const doc = () => {
  const { project, index, compare, tick } = s.packet;
  return { project, index, compare, tick };
};
const defaultTitle = (f) => "L4 " + programs[f.project.policy];
function scheduleSave() {
  if (!s.packet) return;
  const record = { document: doc(), project: s.project, dirty: s.dirty };
  s.saved = local.write(s.storageKey, JSON.stringify(record));
  updateTitle();
}
function updateTitle() {
  const f = s.packet;
  if (!f) return;
  $("title").textContent = s.project?.title || defaultTitle(f);
  const tag = s.project
    ? "v" + s.project.revision + (s.dirty ? " · " + L("변경됨", "Edited") : "")
    : s.saved
      ? L("자동 저장", "Autosaved")
      : L("저장 안 됨", "Unsaved");
  $("draft").textContent = tag;
  $("draft").classList.toggle("warn", !s.saved);
  $("context").innerHTML =
    `<strong>CT ${f.case}</strong> <i></i> UR5e <i></i> ${tools[f.stats.tool]} Ø${fmt((f.stats.tool_radius ?? { drill: 1.65, blade: 0.45, probe: 0.73 }[f.stats.tool]) * 2, 2)} mm<i></i> ${L("지연", "Lag")} ${f.project.lag * 100} ms${s.project ? "<i></i>" + programs[f.project.policy] : ""}`;
  document.title = $("title").textContent + " · DrillBench Studio";
}
function lock() {
  const f = s.packet,
    busy = s.busy || s.playing;
  document.body.setAttribute("aria-busy", String(s.busy));
  for (const id of [
    "open",
    "save",
    "export",
    "new",
    "start",
    "prev",
    "next",
    "end",
    "path",
    "compare",
    "control",
    "intervene",
    "jump",
    "fork",
    "timeline",
    "printScore",
    "scopeZoom",
    "sectionZoom",
  ]) {
    $(id).disabled = busy || !f;
  }
  $("open").disabled = busy;
  $("play").disabled = !s.playing && (s.busy || !f);
  $("play").innerHTML = icon(s.playing ? "pause" : "play");
  const label = s.playing ? L("일시정지", "Pause") : L("재생", "Play");
  $("play").title = label;
  $("play").setAttribute("aria-label", label);
  // The menu stays usable during playback. page() waits for the frame on its way.
  const wait = s.busy && !s.playing;
  all("[data-page]").forEach((b) => (b.disabled = wait || (b.dataset.page === "sim" && !s.packet)));
  if (!busy && f) {
    $("start").disabled = $("prev").disabled = f.tick === 0;
    $("next").disabled = $("end").disabled = f.tick === world.steps;
    $("fork").disabled = f.tick === world.steps || f.project.paths.length >= world.maxPaths;
    $("path").disabled = $("compare").disabled = f.project.paths.length < 2;
  }
}
function changeTab(tab) {
  s.panel = tab;
  if (s.packet) paintInspector(s.packet, tab, s.metric, false);
}
function readout(f, reset = false) {
  const r = f.stats;
  $("sceneName").textContent = "L3 – L5    /    CT " + f.case;
  $("sceneStatus").textContent = letter(f.index) + "  ·  " + time(f.tick);
  $("clock").innerHTML = fmt(f.tick / 10, 1) + " <span>/ 10.5 s</span>";
  $("timeline").value = f.tick;
  $("timeline").setAttribute("aria-valuetext", time(f.tick));
  $("needle").style.left = (f.tick / world.steps) * 100 + "%";
  $("scope").src = "data:image/jpeg;base64," + f.scope;
  $("section").src = "data:image/jpeg;base64," + f.section;
  $("scopeNote").innerHTML =
    `<span>${L("투과율", "Transmission")} ${fmt(r.transmission, 1)}%</span>${r.tip_px ? `<span>${r.tip_px} px</span>` : `<span class="warn">${L("팁 미검출", "Tip unseen")}</span>`}`;
  $("sectionNote").innerHTML =
    `<span>${L("깊이 경계", "Limit")} ${fmt(f.limit, 1)} mm</span><span>Y ${fmt(r.y, 1)}</span>`;
  $("command").innerHTML =
    `<span>${L("요청", "Request")}</span><b>${actions[f.trace[f.tick].request]}</b>${icon("arrow-right", 15)}<span>${L("적용", "Applied")}</span><b>${actions[r.command]}</b>`;
  if (reset) {
    const paths = f.project.paths.map((p, i) => [i, letter(i)]);
    $("path").innerHTML = options(paths, f.index);
    $("compare").innerHTML = options(
      paths.map(([k, v]) => [k, k === f.index ? L("없음", "Off") : v]),
      f.compare,
    );
    show("interface", f.focus !== null);
    show("jump", f.focus != null);
    const heat = f.project.policy === "rig_heat";
    const eligible = heat
      ? f.trace.some((r) => r.request === "heat") || f.other?.some((r) => r.request === "heat")
      : ["rig_access", "contact", "rig_partial"].includes(f.project.policy);
    show("control", !!eligible);
    show("intervene", !!f.project.rig);
    $("control").querySelector("span").textContent = heat
      ? L("비가열 비교", "No-heat control")
      : L("무절삭 비교", "No-cut control");
    if (typeof r[s.metric] !== "number") s.metric = "force";
  }
  paintInspector(f, s.panel, s.metric, reset);
  const items = [];
  const add = (t, label, cls) =>
    items.push(`<button class="${cls}" data-k="${t}">${html(label)}</button>`);
  if (r.status !== "ok") add(f.tick, reasons[r.status], "warn");
  else if (r.tool === "probe" && r.ligament_load > 1e-6)
    add(
      f.tick,
      L("탐침 · 인대 접촉", "Probe contact") + " " + fmt(r.ligament_load) + " N",
      "ok",
    );
  else if (r.tool === "drill" && r.ligament_load > 1e-6)
    add(
      f.tick,
      L("드릴 · 인대 접촉", "Burr contact") + " " + fmt(r.ligament_load) + " N",
      "risk",
    );
  else add(f.tick, tools[r.tool] + " · " + actions[r.command], "info");
  if (r.spill > 0)
    add(
      f.trace.find((a) => a.spill > 0).step,
      L("경계 초과 ", "Overrun ") + fmt(r.spill) + " mm³",
      "warn",
    );
  if (r.peak_drill_load > 1e-6)
    add(
      f.trace.find((a) => a.peak_drill_load > 1e-6).step,
      L("드릴 · 인대 최대 ", "Peak burr load ") + fmt(r.peak_drill_load) + " N",
      "risk",
    );
  else if (r.alarm != null)
    add(r.alarm, L("하중 경보 ", "Force alert ") + time(r.alarm), "warn");
  else if (r.clearance != null)
    add(f.tick, L("경계 여유 ", "Gap ") + fmt(r.clearance) + " mm", "");
  $("findings").innerHTML = items.join("");
  $("sim").dataset.tick = f.tick;
  $("sim").dataset.branch = letter(f.index);
  $("sim").dataset.policy = f.project.policy;
}
let spinner;
async function load(op, args, opts = {}) {
  if (s.busy) return false;
  s.busy = true;
  lock();
  clearTimeout(spinner);
  spinner = setTimeout(() => {
    $("loadingLabel").textContent = L("시뮬레이션 계산 중", "Computing simulation");
    show("loading", true);
  }, 280);
  show("problem", false);
  try {
    const f = await api(op, args);
    if (op === "frame")
      Object.assign(f, {
        project: s.packet.project,
        trace: s.packet.trace,
        other: s.packet.other,
        scores: s.packet.scores,
      });
    if (opts.view) s.view?.changeView(opts.view);
    if (f.focus === null && s.view?.viewName() === "interface") s.view.changeView("cut");
    await s.view?.displayScene(f);
    if ("project" in opts) {
      s.project = opts.project;
      s.dirty = !!opts.dirty;
    }
    if (op === "fork" || op === "control") {
      s.dirty = true;
      if (op === "control") {
        const heat = f.project.policy === "rig_heat";
        s.view?.changeView(heat ? "response" : "interface");
        s.panel = "signals";
        s.metric = heat ? "leak" : "ligament_load";
      }
    }
    if (op === "open" || op === "record") {
      s.panel = "signals";
      s.metric = f.project.policy === "rig_heat" ? "leak" : "force";
    }
    if (f.other && op !== "frame") s.view?.overlayOn(true);
    if (!f.other && op !== "frame") s.view?.overlayOn(false);
    s.packet = f;
    readout(f, op !== "frame");
    scheduleSave();
    return true;
  } catch (error) {
    stop();
    if (s.packet) readout(s.packet, true);
    warn(error, () => load(op, args, opts));
    return false;
  } finally {
    clearTimeout(spinner);
    show("loading", false);
    s.busy = false;
    lock();
  }
}
const seek = (tick) => {
  if (s.busy || !s.packet || s.mode !== "sim") return false;
  return load("frame", { ...doc(), tick: Math.max(0, Math.min(world.steps, Math.round(tick))) });
};
let animation = 0;
let arriving = null;
function stop() {
  s.playing = false;
  animation++;
  lock();
}
async function play() {
  if (s.playing) return stop();
  if (!s.packet || s.busy) return;
  const session = ++animation;
  s.playing = true;
  lock();
  if (s.packet.tick === world.steps) await (arriving = seek(0));
  while (s.playing && session === animation && s.packet.tick < world.steps) {
    const at = performance.now();
    arriving = seek(s.packet.tick + 1);
    if (!(await arriving)) break;
    const pause = 100 / Number($("speed").value) - (performance.now() - at);
    if (pause > 0) await new Promise((r) => setTimeout(r, pause));
  }
  if (session === animation) stop();
}

function fork() {
  const f = s.packet;
  if (!f || s.busy || f.tick >= world.steps) return;
  const d = modal(
    L("경로 분기", "Branch trajectory"),
    `
  <p>${letter(f.index)} · ${time(f.tick)} — ${L("선택한 구간의 명령을 바꾸고 끝까지 다시 계산합니다. 이후에는 기존 명령열이 이어집니다.", "Replace requests in this interval, then replay the remaining parent requests to the end.")}</p>
  <div class="fields two">
  <label>${L("대체 명령", "Command")}<select id="action">${options(
    world.actions.map((k) => [k, actions[k]]),
    "lift",
  )}</select></label>
  <label>${L("적용 시간", "Duration")}<select id="count">${options(
    Array.from({ length: world.steps - f.tick }, (_, i) => [i + 1, time(i + 1)]),
    Math.min(10, world.steps - f.tick),
  )}</select></label>
  </div><p id="forkNote" class="note"></p><div class="dialogFoot row">${btn("runFork", "git-branch", L("분기 실행", "Run branch"), "primary")}</div>`,
  );
  function describe() {
    $("forkNote").textContent =
      letter(f.project.paths.length) +
      " · " +
      time(f.tick) +
      " — " +
      time(f.tick + Number($("count").value)) +
      " · " +
      L("명령 지연 ", "Command lag ") +
      f.project.lag * 100 +
      " ms";
  }
  describe();
  $("count").onchange = describe;
  bind("runFork", async () => {
    const args = { ...doc(), count: Number($("count").value), action: $("action").value };
    d.close();
    if (await load("fork", args))
      toast(L("새 경로를 원본과 비교합니다.", "Comparing the new branch to its parent."));
  });
}
async function page(name) {
  if (s.playing) {
    stop();
    await arriving;
  }
  if (s.busy) return;
  stop();
  show("problem", false);
  if (s.mode === "setup") s.cancelInspect?.();
  if (s.mode !== name) s.leave?.();
  s.leave = null;
  const prev = s.mode;
  s.mode = name;
  select($("nav"), "data-page", name);
  const setup = name === "setup";
  const lab = setup || name === "sim";
  show("sim", lab);
  show("library", name === "library");
  show("studies", name === "studies" || name === "board");
  for (const id of ["strip", "timelinePanel", "sensors", "inspect", "projectBar"]) show(id, !setup);
  show("editor", setup);
  show("proof", setup);
  $("sim").classList.toggle("design", setup);
  if (name === "setup") {
    s.previousView = s.view?.viewName() || "spine";
    await (await import("./setup.js")).editSetup(s);
  } else if (name === "library") {
    await (await import("./workspace.js")).list(s);
  } else if (name === "studies") {
    await (await import("./studies.js")).list(s);
  } else if (name === "board") {
    await (await import("./board.js")).board(s);
  } else if (s.packet) {
    if (prev === "setup" || s.wasSetup) {
      s.view?.changeView(s.previousView || "spine");
      await s.view?.displayScene(s.packet);
      readout(s.packet, true);
      s.wasSetup = false;
    }
    s.view?.refreshScene();
  }
  window.scrollTo(0, 0);
}
async function openProject(document, project = null, dirty = false) {
  if (!(await canReplace())) return false;
  await page("sim");
  return load("seek", document, { project, dirty, view: "spine" });
}
async function canReplace() {
  if (!s.dirty || !s.packet) return true;
  return confirmChoice(
    L("현재 실험을 바꿀까요?", "Replace this draft?"),
    L(
      "현재 자동 저장본은 새 실험으로 바뀝니다. 변경 내용을 남기려면 취소 후 프로젝트를 저장하세요.",
      "This replaces the autosaved draft. Cancel and save the current project first to keep your edits.",
    ),
    L("교체", "Replace"),
  );
}
async function run(cfg) {
  if (!(await canReplace())) return false;
  const was = s.mode;
  await page("sim");
  const ok = await load(
    cfg.tape ? "record" : "open",
    { ...cfg, tick: cfg.tick ?? 30, focus: cfg.focus ?? true },
    { project: null, dirty: true, view: cfg.view || "spine" },
  );
  if (!ok && was === "setup") await page("setup");
  return ok;
}
Object.assign(s, { doc, run, page, openProject, stop, seek, load, scheduleSave, canReplace });
function events() {
  $("labels").setAttribute("aria-pressed", "true");
  $("overlayToggle").setAttribute("aria-pressed", "false");
  bindChoices($("nav"), "data-page", (name) => (name === s.mode ? null : page(name)));
  bindChoices($("panelTabs"), "data-panel", changeTab);
  bind("new", () => page("setup"));
  bind("open", () => $("file").click());
  $("file").onchange = safe(async () => {
    const f = $("file").files[0];
    $("file").value = "";
    if (f) await (await import("./workspace.js")).importFile(s, f);
  });
  bind("save", async () => {
    stop();
    (await import("./workspace.js")).save(s);
  });
  bind("export", async () => {
    stop();
    (await import("./export.js")).exportMenu(s);
  });
  bind("printScore", async () => {
    stop();
    (await import("./export.js")).printScore(s);
  });
  bind("intervene", async () => {
    stop();
    (await import("./retraction.js")).reviewRetraction(s);
  });
  bind("mechanics", async () => {
    stop();
    await (await import("./review.js")).mechanics(s);
  });
  bind("scopeZoom", async () => {
    stop();
    await (await import("./review.js")).observe(s, "rgb");
  });
  bind("sectionZoom", async () => {
    stop();
    await (await import("./review.js")).observe(s, "section");
  });
  bind("help", async () => {
    stop();
    (await import("./review.js")).help(s);
  });
  bind("status", async () => {
    stop();
    await (await import("./review.js")).about(s);
  });
  bind("language", () => {
    stop();
    if (!local.write("language", lang === "ko" ? "en" : "ko"))
      return warn(L("브라우저 저장소를 확인하세요.", "Browser storage unavailable."));
    if (s.packet) scheduleSave();
    location.reload();
  });
  bind("start", () => seek(0));
  bind("end", () => seek(world.steps));
  bind("prev", () => seek(s.packet.tick - 1));
  bind("next", () => seek(s.packet.tick + 1));
  bind("play", play);
  bind("fork", fork);
  bind("jump", async () => {
    if (!s.packet) return;
    const focus = s.packet.focus;
    if (await seek(focus))
      s.view?.changeView(
        s.packet.project.policy === "rig_heat"
          ? "response"
          : s.packet.trace[focus].tool === "probe"
            ? "interface"
            : "cut",
      );
  });
  bind("control", () => load("control", doc()));
  $("timeline").oninput = () => {
    $("needle").style.left = (Number($("timeline").value) / world.steps) * 100 + "%";
    $("clock").textContent = time(Number($("timeline").value));
  };
  $("timeline").onchange = safe(() => seek(Number($("timeline").value)));
  $("metric").onchange = () => {
    s.metric = $("metric").value;
    changeTab("signals");
  };
  $("path").onchange = safe(() => {
    const index = Number($("path").value);
    return load("seek", { ...doc(), index, compare: s.packet.index });
  });
  $("compare").onchange = safe(() => load("seek", { ...doc(), compare: Number($("compare").value) }));
  $("plot").onclick = safe((e) => {
    const b = $("plot").getBoundingClientRect();
    stop();
    return seek(((e.clientX - b.left) / b.width) * world.steps);
  });
  $("sim").addEventListener(
    "click",
    safe(async (e) => {
      const el = e.target.closest("[data-k],[data-signal]");
      if (!el || s.busy) return;
      if (el.dataset.signal) {
        $("metric").value = el.dataset.signal;
        $("metric").onchange();
        return;
      }
      stop();
      const k = Number(el.dataset.k);
      if (await seek(k)) {
        const row = s.packet.stats;
        s.view?.changeView(row.ligament_load > 1e-6 ? "interface" : "cut");
      }
    }),
  );
  document.addEventListener(
    "keydown",
    safe(async (e) => {
      if (document.querySelector("dialog[open]") || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName))
        return;
      if (s.mode !== "sim" || !s.packet) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        $("save").click();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.code === "Space" && e.target.tagName !== "BUTTON") {
        e.preventDefault();
        play();
      }
      if (["ArrowLeft", "ArrowRight"].includes(e.key) && !s.busy) {
        e.preventDefault();
        stop();
        await seek(s.packet.tick + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1));
      }
      if (e.key === "Escape") {
        $("scenePanel").classList.remove("expanded");
        stop();
      }
    }),
  );
}
async function boot() {
  const params = new URLSearchParams(location.search);
  if (params.get("lab") === "milling") {
    const grainButton = document.querySelector('[data-layer="71"]');
    grainButton.dataset.layer = "93";
    grainButton.title = L("방출 입자", "Emitted grains");
    grainButton.lastChild.nodeValue = grainButton.title;
    let view;
    try {
      view = await import("./view.js");
    } catch (e) {
      $("lost").textContent = e.message;
      show("lost", true);
    }
    return (await import("./milling.js")).start(view, params);
  }
  events();
  lock();
  try {
    s.view = await import("./view.js");
  } catch (e) {
    console.error(e);
    $("lost").textContent = L(
      "3D 비활성 · 그래픽 가속을 확인하세요.",
      "3D offline · Check WebGL acceleration.",
    );
    show("lost", true);
  }
  const raw = local.read(s.storageKey);
  let restored = false;
  if (raw) {
    try {
      const d = JSON.parse(raw);
      if (d?.document) restored = await load("seek", d.document, { project: d.project, dirty: d.dirty });
    } catch {}
    if (!restored) {
      const d = modal(
        L("자동 저장본 복구", "Recover draft"),
        `<p>${L("자동 저장본을 열지 못했습니다. 원본을 보관한 뒤 다시 시도하세요.", "Could not open the draft. Download the original before restarting.")}</p><div class="dialogFoot row">${btn("recover", "download", L("원본 받기", "Download draft"))}${btn("retryDraft", "refresh-cw", L("다시 시도", "Retry"))}${btn("resetDraft", "plus", L("기본 실험", "Start example"), "primary")}</div>`,
      );
      d.oncancel = (e) => e.preventDefault();
      bind("recover", () => file("studio-recovery.json", raw));
      bind("retryDraft", () => location.reload());
      bind("resetDraft", () => {
        local.write("research.recovery", raw);
        local.remove(s.storageKey);
        location.reload();
      });
      return;
    }
  } else if (world.cases.length) {
    await load(
      "open",
      { case: world.cases[0], policy: "rig_access", lag: 0, focus: true, tick: 0 },
      { project: null, dirty: false, view: "spine" },
    );
  }
  if (!s.packet) {
    s.busy = false;
    lock();
    show("loading", false);
  }
  await page(s.packet ? "sim" : "library");
  const status = await api("status");
  $("device").textContent = status.device?.includes("cuda")
    ? "GPU · Local"
    : status.device
      ? "CPU · Local"
      : "Local";
  if (location.hash === "#leaderboard") await page("board");
  else if (["setup", "library", "studies"].includes(params.get("page"))) await page(params.get("page"));
}
safe(boot)();
