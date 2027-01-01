// Use the existing Studio viewer and inspector. The lab owns no draft or score.
import { L, lang } from "./locales.js";
import {
  $,
  all,
  fmt,
  options,
  icon,
  select,
  bindChoices,
  bind,
  safe,
  show,
  modal,
  api,
  local,
  warn,
  definition,
  file,
  busyButton,
} from "./ui.js";

const presets = {
  sweep: L("후궁 쓸기", "Lateral sweep"),
  narrow: L("좁은 진입", "Narrow entry"),
  "wet-sweep-inside": L("쓸기 · 홈 안 석션", "Sweep · in-groove suction"),
  "wet-narrow-inside": L("좁은 진입 · 석션", "Narrow · suction"),
  "wet-sweep-closed": L("출혈 · 밸브 닫힘", "Bleed · closed"),
  "wet-sweep-bleed": L("출혈 · −80 mmHg", "Bleed · −80 mmHg"),
  forced: L("과부하", "Overload"),
  locked: L("무회전", "Spindle off"),
};
const labels = {
  layer: L("층 진입", "Layer entry"),
  sweep: L("쓸기", "Sweep"),
  dwell: L("제자리 회전", "Dwell"),
  stop: L("회전 종료", "Stopped"),
  withdraw: L("버 후퇴", "Withdrawal"),
  park: L("버 이동", "Burr clearance"),
  wash: L("세척", "Wash"),
  inside: L("홈 안 석션", "In-groove suction"),
  suction: L("흡입 시작", "Suction on"),
  bleeding: L("출혈 시작", "Bleeding begins"),
  vein: L("정맥로 노출", "Vein exposed"),
  pressure: L("압력 경보", "Pressure alert"),
  clear: L("바닥 시야 회복", "Floor visible"),
  contact: L("관 접촉", "Tube contact"),
  alarm: L("하중 경보", "Load alert"),
  peak: L("최대 반력", "Peak load"),
  cut: L("첫 절삭", "First cut"),
  stall: L("모터 정지", "Stall"),
  slow: L("이송 감속", "Feed reduction"),
  off: L("정지 명령", "Spindle off"),
  break: L("잔류판 파손", "Plate break"),
  through: L("관통", "Breakthrough"),
  jump: L("추가 전진", "Overtravel"),
};
const mechanical = {
  load_n: [L("합력", "Load"), "N", 2],
  torque_nm: [L("토크", "Torque"), "N·m", 5],
  power_w: [L("축 일률", "Power"), "W", 2],
  local_bite_um: [L("국소 물림", "Local bite"), "µm", 3],
  rpm: [L("회전수", "Speed"), "rpm", 0],
  removed_mm3: [L("누적 제거", "Removed"), "mm³", 2],
  feed_mm_s: [L("실제 이송", "Actual feed"), "mm/s", 2],
  factor: [L("이송 배율", "Feed factor"), "×", 3],
};
const fluid = {
  transmission_pct: [L("투과율", "Transmission"), "%", 1],
  floor_visible_pct: [L("바닥 가시율", "Visible floor"), "%", 1],
  flow_ml_min: [L("흡입 유량", "Suction"), "mL/min", 0],
  suspended_mm3: [L("부유 광물", "Suspended"), "mm³", 2],
  deposited_mm3: [L("퇴적 광물", "Settled"), "mm³", 2],
  captured_mm3: [L("흡입 광물", "Collected"), "mm³", 2],
  exited_mm3: [L("배출 광물", "Outflow mineral"), "mm³", 2],
  suspended_marrow_mm3: [L("부유 골수", "Marrow"), "mm³", 2],
  roof_mm3: [L("천장 부유물", "At the lid"), "mm³", 3],
  aspirated_ml: [L("누적 흡입", "Aspirated"), "mL", 2],
  floor_open_pct: [L("바닥 노출", "Floor in view"), "%", 1],
  floor_haze_pct: [L("부유물 손실", "Haze loss"), "%", 1],
  floor_cover_pct: [L("퇴적물 손실", "Cover loss"), "%", 1],
};
const perfusion = {
  pressure_mmhg: [L("공간 압력", "Pressure"), "mmHg", 1],
  flow_ml_min: fluid.flow_ml_min,
  blood_ml_min: [L("출혈 유량", "Bleed rate"), "mL/min", 3],
  blood_ml: [L("누적 출혈", "Blood loss"), "mL", 4],
  transmission_pct: [L("녹색 투과율", "Green light"), "%", 1],
  floor_visible_pct: [L("녹색 바닥 가시율", "Visible floor G"), "%", 1],
  inlet_ml_min: [L("관류 유량", "Inflow"), "mL/min", 1],
  portal_ml_min: [L("포털 유량", "Outflow"), "mL/min", 1],
  height_cm: [L("수액 높이", "Reservoir"), "cm", 1],
  seal_mn: [L("막힘 흡착력", "Seal force"), "mN", 2],
  red_pct: [L("빨강 투과율", "Red light"), "%", 1],
  blue_pct: [L("파랑 투과율", "Blue light"), "%", 1],
  dust_pct: [L("가루만 · 녹색", "Dust only G"), "%", 1],
  blood_pct: [L("혈액만 · 녹색", "Blood only G"), "%", 1],
  blood_suction_ml: [L("흡입 혈액", "Blood in suction"), "mL", 4],
  blood_portal_ml: [L("배출 혈액", "Blood at portal"), "mL", 4],
  pressure_above_37_s: [L("37 mmHg 초과", "Over 37 mmHg"), "s", 3],
  blind_cutting_s: [L("저시야 절삭", "Low visibility cut"), "s", 3],
  wall_mm2: [L("노출 해면골", "Exposed wall"), "mm²", 2],
  floor_haze_pct: [L("가루 가림", "Dust loss"), "%", 1],
};
const hasBlood = () => replay?.summary.task === "l4-bleed/1";
const measures = () => (hasBlood() ? perfusion : replay.fluid ? fluid : mechanical);
let metrics = mechanical;
const pct = (x) => (x == null ? "—" : fmt(x, 1) + "%");
const seconds = (t) => fmt(t, 3) + " s";
const title = L("L4 후궁 절삭", "L4 lamina milling");
const volume = (x) => fmt(x, 2) + " mm³";
const loadingIds = [
  "timeline",
  "start",
  "prev",
  "next",
  "end",
  "play",
  "export",
  "jump",
  "scopeZoom",
  "sectionZoom",
  "metric",
  "mechanics",
  "path",
];
const outcome = (s) =>
  s.complete
    ? L("관통 확인", "Through")
    : s.path_complete
      ? L("경로 종료 · 미관통", "Finished · intact")
      : L("경로 중단", "Path interrupted");
let replay,
  preset,
  view,
  index = 0,
  tab = "signals",
  sequence = 0,
  playing = false,
  busy = false,
  timer;
const cache = new Map();

function chart() {
  const s = replay.summary,
    key = $("metric").value,
    d = Object.hasOwn(mechanical, key) ? replay.signals : replay.fluid;
  const data = d[key],
    bound = key === "load_n" ? s.entry_alarm_n : 0;
  const peak = Math.max(0, ...data.filter(Number.isFinite));
  const gauge = key === "pressure_mmhg" ? s.saline : null;
  const ceiling = gauge
    ? 1.1 * Math.max(gauge.alarm_mmhg, gauge.lesion.pressure_mmhg, peak)
    : Math.max(1e-8, bound, key.endsWith("_pct") ? 100 : peak);
  const x = (i) => fmt((360 * d.time_s[i]) / s.elapsed_s, 2);
  const y = (v) => fmt(115 - (105 * v) / ceiling, 2);
  // Keep both local extrema, in temporal order, in each pixel column.
  const n = Math.max(1, Math.floor(data.length / 360)),
    points = [];
  // Floor rays are undefined until the final cut. Do not plot them as zero.
  for (let i = 0; i < data.length; i += n) {
    if (data[i] == null) continue;
    let a = i,
      b = i;
    for (let j = i + 1; j < Math.min(i + n, data.length); ++j) {
      if (data[j] < data[a]) a = j;
      if (data[j] > data[b]) b = j;
    }
    for (const k of a === b ? [a] : [Math.min(a, b), Math.max(a, b)]) points.push(x(k) + "," + y(data[k]));
  }
  let guard = "";
  if (bound) {
    guard = `M0 ${y(d.alarm_n[0])}`;
    for (let i = 1; i < d.alarm_n.length; i++) {
      if (d.alarm_n[i] !== d.alarm_n[i - 1]) guard += `H${x(i - 1)}V${y(d.alarm_n[i])}`;
    }
    guard += "H360";
  }
  let ticks = "",
    legend = "";
  if (gauge) {
    const source = gauge.lesion.pressure_mmhg,
      alarm = gauge.alarm_mmhg;
    const tick = (p, label, color) =>
      `<g data-mmhg="${p}"><path stroke="var(--${color})" stroke-dasharray="4 4" d="M0 ${y(p)}H330"/><text x="358" y="${y(p)}" dy=".35em" text-anchor="end" font-size="12" fill="var(--${color})">${p}<title>${label} ${p} mmHg</title></text></g>`;
    const origin = L("골내압", "Source"),
      threshold = L("모사 경보", "Sim alert");
    ticks = tick(source, origin, "muted") + tick(alarm, threshold, "amber");
    legend = `${origin} ${source} · ${threshold} ${alarm} mmHg`;
  }
  $("plot").innerHTML =
    [12, 46, 80, 115].map((v) => `<path class="gridLine" d="M0 ${v}H360"/>`).join("") +
    (bound ? `<path class="reference" fill="none" d="${guard}"/>` : ticks) +
    `<polyline points="${points.join(" ")}" class="signalLine"/><path id="cursor" d="M0,3V119" stroke="currentColor" stroke-dasharray="3 3"/><circle id="valueDot" r="4" fill="currentColor"/>`;
  $("plot").dataset.high = ceiling;
  $("plot").setAttribute(
    "aria-label",
    metrics[key][0] +
      " · " +
      L("최대", "Peak") +
      " " +
      fmt(peak, metrics[key][2]) +
      " " +
      metrics[key][1] +
      (legend ? " · " + legend : ""),
  );
  $("mechanics").querySelector("span").textContent = d === replay.fluid ? "10 Hz" : "500 Hz";
  $("along").style.color = bound ? "" : "var(--muted)";
  $("along").textContent =
    legend ||
    (bound
      ? labels.alarm + " " + fmt(bound) + " N"
      : L("최대 ", "Peak ") + fmt(peak, metrics[key][2]) + " " + metrics[key][1]);
}
function inspect() {
  if (!replay) return;
  const r = replay.trace[index],
    s = replay.summary,
    key = $("metric").value;
  const value = (k) => (r[k] == null ? "—" : `${fmt(r[k], metrics[k][2])} <small>${metrics[k][1]}</small>`);
  select($("panelTabs"), "data-panel", tab);
  for (const k of ["signals", "events", "score", "joints"]) show(k, k === tab);
  if (tab === "events") {
    all(".eventButton").forEach((b) => b.classList.toggle("active", +b.dataset.frame === index));
  } else if (tab === "joints") {
    $("jointReadings").innerHTML = definition([
      ...r.joints_deg.map((a, i) => ["J" + (i + 1), fmt(a) + "°"]),
      ...r.tip_mm.map((p, i) => ["TCP " + "RSP"[i], fmt(p, 3) + " mm"]),
      ...(r.mouth_mm
        ? (r.mouth_world_mm || r.mouth_mm).map((p, i) => [
            L("석션 끝 ", "Suction tip ") + "RSP"[i],
            fmt(p, 3) + " mm",
          ])
        : []),
      [L("이송 배율", "Feed factor"), fmt(r.factor, 3)],
      [L("광물", "Mineral"), volume(r.mineral_mm3)],
      [L("골수", "Marrow"), volume(r.removed_mm3 - r.mineral_mm3)],
    ]);
  } else if (tab === "signals") {
    const a = (360 * r.time_s) / s.elapsed_s;
    $("cursor").setAttribute("transform", `translate(${a} 0)`);
    $("valueDot").setAttribute("cx", a);
    $("valueDot").setAttribute("visibility", r[key] == null ? "hidden" : "visible");
    if (r[key] != null) $("valueDot").setAttribute("cy", 115 - (105 * r[key]) / +$("plot").dataset.high);
    if (key === "load_n") $("along").textContent = labels.alarm + " " + fmt(r.alarm_n) + " N";
    const blank = r[key] == null;
    $("reading").classList.toggle("blank", blank);
    $("reading").innerHTML =
      blank && key.startsWith("floor_") ? L("절삭 후 측정", "After cutting") : value(key);
    $("measures").innerHTML = Object.keys(measures())
      .slice(0, 6)
      .map(
        (k) =>
          `<button data-signal="${k}" class="reading ${k === key ? "selected" : ""}"><span>${metrics[k][0]}</span><strong>${value(k)}</strong></button>`,
      )
      .join("");
    $("coveragePct").textContent = r.pass_no + " / " + s.passes;
    $("progress").style.width = (100 * r.time_s) / s.elapsed_s + "%";
    const tube = r.mouth_mm && !r.rpm;
    $("activeTool").textContent = r.alarm
      ? labels.alarm
      : tube
        ? L("석션 끝", "Suction tip")
        : L("날 버", "Fluted");
    $("toolPosition").textContent =
      (tube ? r.mouth_world_mm || r.mouth_mm : r.tip_mm).map((n) => fmt(n)).join(" · ") + " mm";
  }
}
function report() {
  const s = replay.summary,
    wash = s.saline,
    blood = hasBlood();
  metrics = wash ? { ...fluid, ...measures(), ...mechanical } : mechanical;
  $("sceneName").textContent = blood
    ? L("L4 · 출혈", "L4 · Bleeding")
    : wash
      ? L("L4 · 세척", "L4 · Lavage")
      : "L4 · M1";
  $("build").textContent = s.engine + "  ·  " + s.task;
  $("signals").classList.remove("pending");
  const grainButton = document.querySelector('[data-layer="93"]');
  grainButton.title = wash ? L("부유 입자", "Suspended particles") : L("방출 입자", "Emitted grains");
  grainButton.lastChild.nodeValue = grainButton.title;
  const preferred = blood ? "pressure_mmhg" : wash ? "floor_visible_pct" : "load_n";
  $("metric").innerHTML = options(
    Object.keys({ ...measures(), ...metrics }).map((k) => [k, metrics[k][0]]),
    preferred,
  );
  const end = replay.trace.at(-1);
  const floor = wash
    ? [
        ...(blood
          ? [
              [L("골내압 가정", "Source setting"), fmt(wash.lesion.pressure_mmhg, 1) + " mmHg"],
              [
                L("공간 압력 범위", "Pressure range"),
                fmt(wash.min_pressure_mmhg, 1) + "–" + fmt(wash.max_pressure_mmhg, 1) + " mmHg",
              ],
              [perfusion.pressure_above_37_s[0], seconds(wash.pressure_above_37_s)],
              [perfusion.blind_cutting_s[0], seconds(wash.blind_cutting_s)],
              [perfusion.blood_ml[0], fmt(wash.blood_ml, 4) + " mL"],
              [perfusion.blood_suction_ml[0], fmt(end.blood_suction_ml, 4) + " mL"],
              [
                L("가루만 회복", "Dust recovery"),
                wash.dust_recovery_s == null ? L("미회복", "Not recovered") : seconds(wash.dust_recovery_s),
              ],
              [
                L("함께 회복", "Joint recovery"),
                wash.censored ? L("미회복", "Not recovered") : seconds(wash.recovery_s),
              ],
            ]
          : []),
        [metrics.floor_visible_pct[0], pct(end.floor_visible_pct)],
        [
          L("버 이탈 후 회복", "After clearance"),
          wash.censored ? L("미회복", "Not recovered") : seconds(wash.after_clear_s),
        ],
        ...(blood ? [] : [[L("홈 퇴적 광물", "Bed mineral"), volume(wash.mineral_on_floor_mm3)]]),
        [L("흡입 광물", "Collected mineral"), volume(end.captured_mm3)],
        ...(blood
          ? [[L("최대 흡착력", "Peak seal force"), fmt(wash.max_seal_mn) + " mN"]]
          : [[L("석션 이동", "Tube travel"), fmt(wash.travel_mm) + " mm"]]),
        [labels.contact, wash.contacts + " · " + seconds(wash.contact_s)],
        [L("수중 묶음 수", "Wet packets"), String(wash.packets)],
        [
          L("바닥 절반 표본 차이", "Floor half-sample gap"),
          fmt(Math.abs(wash.half_end_floor_visible - wash.end_floor_visible) * 100, 1) + " %p",
        ],
      ]
    : [];
  $("reportTable").innerHTML =
    definition([
      ...floor,
      [L("경로", "Path"), outcome(s)],
      [labels.through, s.through ? seconds(s.through_s) : "—"],
      [labels.jump, s.through ? fmt(s.jump_mm, 4) + " mm" : "—"],
      [L("수직 추가 전진", "Axial travel"), s.through ? fmt(s.through.axial_jump_mm, 4) + " mm" : "—"],
      [labels.peak, fmt(s.peak_force_n, 3) + " N"],
      [L("피질골", "Cortex"), volume(s.layers_mm3.cortex)],
      [L("전이층", "Transition"), volume(s.layers_mm3.transition)],
      [L("해면골", "Trabecular"), volume(s.layers_mm3.trabecular)],
      [L("광물", "Mineral"), volume(s.mineral_mm3)],
      [L("골수", "Marrow"), volume(s.marrow_mm3)],
      [L("입자 묶음", "Parcels"), String(s.parcels)],
      [L("축 일", "Shaft work"), fmt(s.drive_j) + " J"],
      [L("열 발생량", "Heat generated"), fmt(s.heat_j) + " J"],
      [labels.alarm, seconds(s.alarm_s)],
      [labels.slow, seconds(s.slowed_s)],
      [L("이송 보류", "Hold"), seconds(s.held_s)],
      [labels.stall, seconds(s.stall_s)],
      [labels.off, seconds(s.command_off_s)],
      [L("모사 시간", "Simulated"), seconds(s.elapsed_s)],
      [L("계산 시간", "Computed in"), seconds(s.wall_s)],
      [L("계산 / 모사", "Wall / sim"), fmt(s.wall_per_sim_s) + "×"],
    ]) +
    (blood
      ? `<p class="note">${L("37 mmHg는 합성 과제의 경보값입니다. 골내압은 모사 조건으로 두고 실행이 끝난 뒤 공개합니다. 녹색 투과율이 50% 아래인 동안 실제로 깎은 시간을 셉니다.", "37 mmHg is a synthetic task alarm. The model reveals source pressure after the run. Low visibility counts active cutting below 50% green transmission.")}</p>`
      : "") +
    `<p class="note">${L("합성 평판 파괴 시험입니다. 공구 지름과 각도는 외삽이며 경보는 가상 제어기의 설정입니다.", "Synthetic destructive test. Diameter and inclination are extrapolated. Alerts are model settings.")}</p>`;
  const label = (e) =>
    labels[e.kind] +
    (e.kind === "layer" ? " " + e.pass_no : e.kind === "jump" ? " " + fmt(s.jump_mm, 4) + " mm" : "");
  $("eventList").innerHTML = replay.events
    .map(
      (e) =>
        `<button class="eventButton" data-frame="${e.frame}"><time>${seconds(e.time_s)}</time><span>${label(e)}</span><small>${fmt(e.load_n)} N</small></button>`,
    )
    .join("");
  $("pins").innerHTML = replay.events
    .filter((e) => ["through", "peak", "alarm", "inside", "clear", "vein", "pressure"].includes(e.kind))
    .map(
      (e) =>
        `<button class="marker${["alarm", "through", "pressure"].includes(e.kind) ? " warn" : ""}" data-frame="${e.frame}" style="left:${(100 * e.time_s) / s.elapsed_s}%" aria-label="${label(e)}" title="${label(e)} · ${seconds(e.time_s)}"></button>`,
    )
    .join("");
  const phases = [];
  for (const r of replay.trace.slice(1)) {
    let q = phases.at(-1);
    const p = wash && ["withdraw", "park", "wash"].includes(r.phase) ? labels.wash : r.pass_no;
    if (q?.pass !== p) phases.push((q = { pass: p, n: 0 }));
    ++q.n;
  }
  $("phases").innerHTML = phases
    .map((q) => `<div class="phase ${q.pass % 2 ? "drill" : "fine"}" style="flex:${q.n}">${q.pass}</div>`)
    .join("");
  $("ruler").innerHTML = Array.from(
    { length: 8 },
    (_, i) => `<span>${fmt((s.elapsed_s * i) / 7, 1)}</span>`,
  ).join("");
  $("timeline").max = replay.trace.length - 1;
  $("coverageLine").firstElementChild.textContent = L("현재 층", "Pass");
  document.querySelector(".chartAxis span:nth-child(3)").textContent = fmt(s.elapsed_s, 1) + " s";
  $("context").innerHTML =
    `UR5e <i></i> ${L("날 버", "Fluted")} Ø3.3 mm<i></i> ${fmt(s.layer_mm, 2)} mm × ${s.passes} <i></i> ${s.speed_mm_s} mm/s <i></i> ${s.command_rpm} rpm`;
  $("findings").innerHTML =
    `<button data-frame="${focus()}">${outcome(s)} ${s.through ? seconds(s.through_s) + " · +" + fmt(s.jump_mm, 4) + " mm" : ""}</button><button data-frame="${eventFrame("peak")}">${labels.peak} ${fmt(s.peak_force_n)} N</button>`;
  if (wash) {
    $("context").innerHTML += blood
      ? ` <i></i> ${L("수액", "Reservoir")} ${fmt(end.height_cm, 0)} cm`
      : ` <i></i> ${L("관류", "Inflow")} 170 mL/min`;
    const inFrame = eventFrame("inside");
    if (inFrame != null)
      $("findings").innerHTML =
        `<button data-frame="${inFrame}">${labels.inside} ${seconds(replay.trace[inFrame].time_s)}</button><button data-frame="${replay.trace.length - 1}">${L("최종 바닥 가시율", "Final visible floor")} ${pct(end.floor_visible_pct)}</button>`;
  }
  if (blood) {
    const vein = eventFrame("vein"),
      endFrame = replay.trace.length - 1;
    $("findings").innerHTML =
      (vein == null
        ? ""
        : `<button data-frame="${vein}">${labels.vein} ${seconds(replay.trace[vein].time_s)}</button>`) +
      `<button data-frame="${endFrame}">${perfusion.blood_ml[0]} ${fmt(wash.blood_ml, 4)} mL</button>`;
  }
  bindChoices($("sim"), "data-frame", (i) => seek(+i));
  $("path").value = preset;
  chart();
}
const eventFrame = (kind) => replay.events.find((e) => e.kind === kind)?.frame;
const focus = () => eventFrame("through") ?? eventFrame("alarm") ?? eventFrame("peak");
let device;
function read(i, frame) {
  device = frame.device;
  $("device").textContent = device?.includes("cuda") ? "GPU · Local" : "CPU · Local";
  const r = replay.trace[i];
  index = i;
  $("sim").dataset.tick = i;
  $("sim").dataset.preset = preset;
  $("timeline").value = i;
  $("timeline").setAttribute("aria-valuetext", seconds(r.time_s));
  $("needle").style.left = (100 * i) / (replay.trace.length - 1) + "%";
  $("clock").innerHTML = fmt(r.time_s, 1) + " <span>/ " + fmt(replay.summary.elapsed_s, 1) + " s</span>";
  $("sceneStatus").textContent = presets[preset] + " · " + fmt(r.time_s, 2) + " s";
  const inGroove = r.mouth_mm && r.mouth_mm[2] < 0;
  $("command").innerHTML = inGroove
    ? `<b>${labels.inside}</b><span>${fmt(r.flow_ml_min, 0)} mL/min</span>`
    : `<b>${labels[r.phase]}</b><span>${fmt(r.feed_mm_s)} mm/s</span>`;
  for (const name of ["scope", "section"]) $(name).src = "data:image/jpeg;base64," + frame[name];
  $("scopeNote").innerHTML = frame.wet
    ? `<span>${metrics.transmission_pct[0]} ${pct(r.transmission_pct)}</span><span>${L("바닥", "Floor")} ${pct(r.floor_visible_pct)}</span>`
    : `<span>${L("입자 표시용", "Display only")} · 20 ms</span><span>${fmt(r.rpm, 0)} rpm</span>`;
  $("sectionNote").innerHTML =
    `<span>Y ${fmt(frame.fields.y_mm)} mm</span><span>${volume(r.removed_mm3)}</span>`;
  inspect();
}
function request(i) {
  if (!cache.has(i)) {
    const result = api("mill-frame", { preset, tick: i });
    cache.set(i, result);
    result.catch(() => {
      if (cache.get(i) === result) cache.delete(i);
    });
    if (cache.size > 32) cache.delete(cache.keys().next().value);
  }
  return cache.get(i);
}
async function display(i, token) {
  const f = await request(i);
  if (token !== sequence) return;
  await view?.displayScene({ ...f, plan: replay.trace.map((r) => r.tip_mm) });
  if (token === sequence) read(i, f);
}
function toggle(on) {
  playing = on;
  const t = on ? L("일시정지", "Pause") : L("재생", "Play");
  $("play").title = t;
  $("play").setAttribute("aria-label", t);
  $("play").innerHTML = icon(on ? "pause" : "play");
}
function stop() {
  ++sequence;
  clearTimeout(timer);
  toggle(false);
}
async function seek(i) {
  if (!replay || busy) return;
  stop();
  return display(Math.max(0, Math.min(Math.round(i), replay.trace.length - 1)), sequence);
}
function play() {
  const was = playing;
  stop();
  if (was || busy || !replay) return;
  toggle(true);
  const token = sequence,
    trace = replay.trace,
    last = trace.length - 1;
  let next = index === last ? 0 : index + 1,
    due = trace[next].time_s,
    mark = performance.now();
  // The selected rate is a promise about time. When frames arrive later than
  // they were recorded, leave some out; never play the wash in slow motion.
  const step = async () => {
    if (token !== sequence) return;
    try {
      await display(next, token);
      if (token !== sequence) return;
      if (next === last) return stop();
      const rate = +$("speed").value,
        now = performance.now();
      due = Math.min(due + ((now - mark) / 1000) * rate, trace[next].time_s + 0.5);
      mark = now;
      do ++next;
      while (next < last && trace[next].time_s < due);
      request(next);
      timer = setTimeout(step, Math.max(0, ((trace[next].time_s - due) / rate) * 1000));
    } catch (e) {
      if (token === sequence) {
        stop();
        warn(e);
      }
    }
  };
  step();
}

function monitor(name) {
  const handle = new AbortController();
  let clock;
  const pace = [];
  // From the last 20 frames only: later ones carry more grains and take longer.
  const remaining = (done, total) => {
    const now = performance.now();
    if (done && done !== pace.at(-1)?.[0]) pace.push([done, now]);
    if (pace.length > 20) pace.shift();
    if (pace.length < 5) return "";
    const s = ((now - pace[0][1]) / 1000 / (done - pace[0][0])) * (total - done);
    if (s < 10) return "";
    return (
      " · " +
      (s < 60
        ? L(`약 ${Math.ceil(s / 10) * 10}초 남음`, `about ${Math.ceil(s / 10) * 10} s left`)
        : L(`약 ${Math.ceil(s / 60)}분 남음`, `about ${Math.ceil(s / 60)} min left`))
    );
  };
  const readProgress = async () => {
    try {
      const { done, total } = await api("mill-progress", { preset: name }, handle.signal);
      if (!handle.signal.aborted && total > 0) {
        $("loadingLabel").textContent =
          L("수중 관측 계산 중", "Computing underwater observations") +
          " · " +
          done +
          " / " +
          total +
          " (" +
          Math.floor((100 * done) / total) +
          "%)" +
          remaining(done, total);
      }
    } catch {
      // The main request owns failure reporting and can finish independently.
    }
    if (!handle.signal.aborted) clock = setTimeout(readProgress, 700);
  };
  if (name.startsWith("wet-")) clock = setTimeout(readProgress, 350);
  return () => {
    handle.abort();
    clearTimeout(clock);
  };
}

async function load(name) {
  stop();
  busy = true;
  document.body.setAttribute("aria-busy", "true");
  loadingIds.forEach((id) => ($(id).disabled = true));
  $("path").value = name;
  show("loading", true);
  $("loadingLabel").textContent = name.startsWith("wet-")
    ? L(
        "절삭과 관류, 입자 이동을 계산합니다. 첫 실행은 몇 분 걸릴 수 있습니다.",
        "Simulating cutting, irrigation and particles. The first run can take a few minutes.",
      )
    : L("후궁 시편과 공구 반력을 계산합니다", "Simulating the lamina and tool contact");
  const finish = monitor(name);
  try {
    const result = await api("mill", { preset: name });
    cache.clear();
    preset = name;
    replay = result;
    report();
    view?.fitBurr(replay.burr);
    view?.fitNet(replay.net);
    view?.changeView(replay.fluid ? "cut" : "detail");
    const begin = hasBlood()
      ? Math.min((eventFrame("vein") ?? eventFrame("peak")) + 6, replay.trace.length - 1)
      : replay.fluid
        ? Math.min((eventFrame("inside") ?? eventFrame("peak")) + 5, replay.trace.length - 1)
        : preset === "sweep"
          ? Math.round((replay.trace.length - 1) * 0.48)
          : eventFrame("peak");
    await display(begin, sequence);
    history.replaceState(null, "", `/spine?lab=milling&preset=${name}`);
  } finally {
    finish();
    busy = false;
    document.body.setAttribute("aria-busy", "false");
    show("loading", false);
    loadingIds.forEach((id) => ($(id).disabled = !replay && id !== "path"));
    if (preset) $("path").value = preset;
  }
}
function mechanics() {
  stop();
  const r = replay.trace[index],
    signals = replay.signals;
  const rows = [];
  if (replay.fluid && !Object.hasOwn(mechanical, $("metric").value)) {
    const keys = hasBlood()
      ? ["pressure_mmhg", "flow_ml_min", "inlet_ml_min", "blood_ml_min", "blood_ml", "transmission_pct"]
      : [
          "transmission_pct",
          "floor_haze_pct",
          "floor_cover_pct",
          "floor_visible_pct",
          "flow_ml_min",
          "captured_mm3",
        ];
    const header = keys.map((k) => `<th>${metrics[k][0]} (${metrics[k][1]})</th>`).join("");
    for (const p of replay.trace.slice(Math.max(0, index - 5), index + 6)) {
      rows.push(
        `<tr><td>${fmt(p.time_s, 1)}</td>${keys.map((k) => `<td>${fmt(p[k], metrics[k][2])}</td>`).join("")}</tr>`,
      );
    }
    return modal(
      L("수중 관측", "Wet observations") + " · " + seconds(r.time_s),
      `<div class="tableWrap"><table><thead><tr><th>s</th>${header}</tr></thead><tbody>${rows.join("")}</tbody></table></div>
      <p class="note">${L("바닥 값은 절삭 직후부터 표시합니다. 부유물과 퇴적물은 같은 광선을 가릴 수 있어 손실을 단순히 더할 수 없습니다.", "Floor readings begin after cutting. Haze and deposits can obscure the same ray, so the losses overlap.")}</p>`,
      "large",
    );
  }
  for (let i = Math.max(0, r.step - 6); i < Math.min(signals.time_s.length, r.step + 5); i++) {
    const cell = (k) => fmt(signals[k][i], metrics[k]?.[2] ?? 3);
    rows.push(
      `<tr><td>${cell("time_s")}</td><td>${cell("load_n")}</td><td>${cell("torque_nm")}</td><td>${cell("power_w")}</td><td>${cell("local_bite_um")}</td><td>${cell("rpm")}</td></tr>`,
    );
  }
  modal(
    L("원본 기계 표본", "Mechanical samples") + " · " + seconds(r.time_s),
    `<div class="tableWrap"><table><thead><tr><th>s</th><th>N</th><th>N·m</th><th>W</th><th>µm</th><th>rpm</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>
    <p class="note">${L("시간, 합력, 토크, 축 일률, 최대 국소 물림, 회전수 순입니다. 전체 표본과 초기 입자 속도는 NPZ에 있습니다.", "Time, load, torque, power, local bite and spindle speed. Export the full series and grain velocities as NPZ.")}</p>`,
    "large",
  );
}
function zoom(id) {
  stop();
  modal(
    $(id).alt + " · " + seconds(replay.trace[index].time_s),
    `<div class="sensorView"><img id="largeImage" alt="${$(id).alt}" src="${$(id).src}"></div>`,
    "large",
  );
}
async function download() {
  stop();
  const name = preset;
  const r = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op: "mill-data", preset: name }),
  });
  if (!r.ok) throw new Error(L("실험 기록을 받지 못했습니다.", "Could not export the trial."));
  file("lamina-" + name + ".npz", await r.blob());
}
export async function start(viewer, params) {
  view = viewer;
  document.title = title + " · DrillBench Studio";
  $("title").textContent = title;
  const panel = $("score").closest(".panelScroll");
  panel.tabIndex = 0;
  panel.setAttribute("role", "region");
  panel.setAttribute("aria-label", L("실험 상세", "Trial details"));
  $("draft").textContent = L("가상 시편 · 연구용", "Synthetic sample");
  // Nothing is measured yet: no task, no figures, no filled progress bar.
  $("sceneName").textContent = "L4";
  $("build").textContent = "";
  $("signals").classList.add("pending");
  const cross = L("시편 단면", "Specimen section");
  $("sectionZoom").querySelector("strong").textContent = cross;
  $("sectionZoom").setAttribute("aria-label", cross);
  $("section").alt = cross;
  $("labels").setAttribute("aria-pressed", "true");
  $("overlayToggle").setAttribute("aria-pressed", "false");
  $("spine").textContent = L("위에서", "Top");
  $("gl").setAttribute("aria-label", L("3D 후궁 시편과 로봇", "3D lamina sample and robot"));
  $("new").querySelector("span").textContent = L("시험대로", "Rig design");
  $("export").querySelector("span").textContent = "NPZ";
  $("export").setAttribute("aria-label", L("전체 표본 NPZ 다운로드", "Download NPZ"));
  $("events").querySelector(".note").textContent = L(
    "선택하면 해당 시각 이후 첫 프레임을 표시합니다. 유체 이벤트는 0.1초 간격으로 기록합니다.",
    "Select an event to see the frame at or just after it. Fluid events are sampled every 0.1 s.",
  );
  $("path").parentElement.firstChild.nodeValue = L("실험", "Run");
  $("path").innerHTML = options(Object.entries(presets), "sweep");
  $("path").onchange = safe(() => load($("path").value));
  $("compare").parentElement.hidden = true;
  ["fork", "intervene", "control", "open", "save", "printScore", "interface", "response"].forEach((id) =>
    show(id, false),
  );
  all("[data-layer]").forEach((el) => (el.hidden = !["23", "91", "93"].includes(el.dataset.layer)));
  select($("nav"), "data-page", "sim");
  bindChoices($("nav"), "data-page", (k) =>
    location.assign(k === "sim" ? "/spine" : k === "board" ? "/spine#leaderboard" : "/spine?page=" + k),
  );
  bindChoices($("panelTabs"), "data-panel", (t) => {
    tab = t;
    inspect();
  });
  bind("new", () => location.assign("/spine?page=setup"));
  bind("language", () => {
    if (!local.write("language", lang === "ko" ? "en" : "ko"))
      return warn(L("브라우저 저장소를 확인하세요.", "Browser storage unavailable."));
    location.reload();
  });
  bind("help", () => {
    stop();
    modal(
      title,
      hasBlood()
        ? `<p>${L("후궁 쓸기 중 관 끝 위치와 수액 높이는 두 실험에서 같습니다. 밸브를 닫거나 −80 mmHg로 흡입할 때의 공간 압력과 출혈량을 비교하세요. 실험별 첫 계산에는 몇 분이 걸립니다.", "Both sweeps use the same tube motion and reservoir height. Compare pressure and bleeding with a closed valve and suction at −80 mmHg. First runs take a few minutes.")}</p>
        <p>${L("점선은 가정한 골내압과 합성 과제의 압력 경보입니다. 골내압과 실제 공간 압력은 실행 후에 공개합니다. 37 mmHg 경보를 임상 기준으로 사용할 수 없습니다.", "Dashed lines show the assumed source pressure and synthetic alarm. True pressures are revealed after the run. The 37 mmHg marker has no clinical use.")}</p>
        <p>${L("가루와 혈액이 시야를 가리는 정도를 빨강·녹색·파랑으로 계산합니다. 회복은 버가 비킨 뒤 녹색 바닥 가시율 90%가 0.3초 유지되는지로 판정합니다. 회복 시간은 회전 종료부터 셉니다.", "The model measures dust and blood in red, green and blue. Recovery requires at least 90% green floor visibility for 0.3 s after the burr clears. Time runs from spin-down.")}</p>`
        : replay?.fluid
          ? `<p>${L("합성 후궁을 깎는 동안 관류와 포털 흡입이 이어집니다. 버가 물러나면 석션 관이 홈에 들어가 왕복합니다. 관 끝 위치는 시편 윗면 중심을 기준으로 표시합니다.", "Irrigation and portal suction run during milling. Once the burr clears, the tube traverses the groove. Tube positions are relative to the centre of the specimen top.")}</p>
    <p>${L("3D 화면은 일부 부유 입자를 확대합니다. 선은 흡입 직전 경로입니다. 내시경은 깊이에 따라 미세 입자의 흐림을 그리고 0.09 mm 이상 입자는 따로 표시합니다. 천장에 붙은 부유물은 시야에서 제외합니다.", "The 3D view enlarges a sample of suspended particles. Trails show the approach to suction. The scope integrates haze to each surface and draws particles of 0.09 mm and larger. Suspension against the lid lies behind the lens.")}</p>
    <p>${L("투과율은 부유물의 영향을 나타냅니다. 바닥 가시율은 절삭 종료 이후 공구 가림과 퇴적물도 반영합니다. 버 이탈 후 90% 이상이 0.3초 이어지면 회복으로 셉니다. 한 번의 합성 실험으로 임상 성능이나 순위를 판단할 수 없습니다.", "Transmission measures haze. After cutting, visible floor also accounts for instruments and deposits. Recovery needs 90% for 0.3 s after burr clearance. A single synthetic run does not establish clinical performance or rank.")}</p>`
          : `<p>${L("날 버가 합성 후궁을 층별로 쓸어 깎습니다. 실험 목록에서 좁은 진입, 과부하, 무회전을 비교하세요. 절단면에서 공구 표시를 끄면 홈과 잔여판을 볼 수 있습니다.", "A fluted burr sweeps a synthetic lamina. Compare narrow entry, overload and spindle-off runs. Hide the tool in Section to inspect the floor.")}</p>
    <p>${L("입자 표식은 방출 후 20 ms까지 초기 속도와 중력으로 움직이고 남은 뼈에 처음 닿으면 멈춥니다. 작은 표식은 알아보기 쉽게 키웠습니다. 수류와 퇴적은 포함하지 않습니다.", "Markers show up to 20 ms of initial motion with gravity, stopping at first contact with the remaining bone. Small markers are enlarged. Water and sediment are excluded.")}</p>
    <p>${L("광물 비율과 제어 한도는 가정이며 임상적으로 검증되지 않았습니다. 기존 프로젝트와 순위는 변경되지 않습니다.", "Mineral fractions and limits are research assumptions without clinical validation. Drafts and ranks are unchanged.")}</p>`,
    );
  });
  bind("status", async () => {
    stop();
    const status = await api("status");
    modal(
      title,
      definition([
        ["Engine", replay?.summary.engine ?? "atlas-l4-m1/1"],
        ["Task", replay?.summary.task ?? "l4-milling/1"],
        ["MuJoCo / NumPy", status.mujoco + " / " + status.numpy],
        ["Warp", device || "—"],
        [L("모사 시간", "Simulated"), replay ? seconds(replay.summary.elapsed_s) : "—"],
        [L("실제 계산 시간", "Computation"), replay ? seconds(replay.summary.wall_s) : "—"],
        [L("기계 / 재생", "Mechanics / replay"), "500 Hz / 10 Hz"],
      ]),
    );
  });
  bind("scopeZoom", () => zoom("scope"));
  bind("sectionZoom", () => zoom("section"));
  $("export").onclick = busyButton($("export"), download);
  bind("mechanics", mechanics);
  bind("start", () => seek(0));
  bind("end", () => seek(replay.trace.length - 1));
  bind("prev", () => seek(index - 1));
  bind("next", () => seek(index + 1));
  bind("jump", async () => {
    view?.changeView("cut");
    await seek(focus());
  });
  bind("play", play);
  bind("plot", (e) => {
    if (!replay) return;
    const box = $("plot").getBoundingClientRect();
    return seek(((replay.trace.length - 1) * (e.clientX - box.left)) / box.width);
  });
  $("timeline").oninput = () => {
    stop();
    $("clock").textContent = seconds(replay.trace[+$("timeline").value].time_s);
    $("needle").style.left = (100 * +$("timeline").value) / +$("timeline").max + "%";
  };
  $("timeline").onchange = safe(() => seek(+$("timeline").value));
  $("metric").innerHTML = options(
    Object.entries(mechanical).map(([key, [label]]) => [key, label]),
    "load_n",
  );
  $("metric").onchange = () => {
    chart();
    inspect();
  };
  $("measures").onclick = (e) => {
    const b = e.target.closest("[data-signal]");
    if (b) {
      $("metric").value = b.dataset.signal;
      $("metric").onchange();
    }
  };
  document.addEventListener(
    "keydown",
    safe((e) => {
      if (
        !replay ||
        busy ||
        document.querySelector("dialog[open]") ||
        /BUTTON|INPUT|SELECT|TEXTAREA/.test(e.target.tagName) ||
        e.ctrlKey ||
        e.altKey ||
        e.metaKey
      )
        return;
      if (e.code === "Space") {
        e.preventDefault();
        play();
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        return seek(index + (e.key === "ArrowLeft" ? -1 : 1));
      }
    }),
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  const name = params.get("preset");
  await load(Object.hasOwn(presets, name) ? name : "sweep");
}
