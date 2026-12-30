import { L, actions, metrics, reasons, criterion, tools } from "./locales.js";
import {
  $,
  html,
  icon,
  btn,
  tool,
  all,
  fmt,
  time,
  unit,
  val,
  letter,
  show,
  options,
  select,
  definition,
} from "./ui.js";

const keys = [
  "coverage",
  "cut",
  "spill",
  "peak_n",
  "peak_drill_load",
  "peak_probe_load",
  "peak_protected",
  "peak_nerve",
  "peak_heat",
  "leak",
  "blocked",
  "max_error",
  "joint_margin",
];
export function plot(rows, other, key, tick, ref = null, id = "signal") {
  const data = rows.map((r) => r[key]),
    b = other?.map((r) => r[key]) || [];
  const low = Math.min(0, ...data, ...b);
  const high = Math.max(0.00001, ...data, ...b, ref ?? 0);
  const x = (k) => (k * 360) / world.steps;
  const y = (v) => 115 - ((v - low) / (high - low)) * 105;
  const points = (d) => d.map((v, i) => [fmt(x(i), 2), fmt(y(v), 2)].join(",")).join(" ");
  const threshold = ref === null ? "" : `<path class="reference" d="M0 ${y(ref)}H360"/>`;
  return `<defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop stop-color="currentColor" stop-opacity=".28"/><stop offset="100%" stop-color="currentColor" stop-opacity=".01"/></linearGradient></defs>
 ${[12, 46, 80, 115].map((a) => `<path class="gridLine" d="M0 ${a}H360"/>`).join("")}
 ${threshold}
 <polygon points="0,115 ${points(data)} 360,115" fill="url(#${id})"/>
 <polyline points="${points(data)}" class="signalLine"/>
 ${b.length ? `<polyline points="${points(b)}" class="signalLine compareLine"/>` : ""}
 <path d="M${x(tick)},3V119" stroke="currentColor" stroke-dasharray="3 3"/>
 <circle cx="${Math.max(3, Math.min(357, x(tick)))}" cy="${y(data[tick])}" r="4.5" fill="currentColor" stroke="var(--panel)" stroke-width="1.75"/>`;
}
export function findings(f) {
  const rows = f.trace,
    end = rows.at(-1),
    items = [];
  const first = (fn, label, status, detail) => {
    const r = rows.find(fn);
    if (r) items.push({ k: r.step, label, status, detail: detail?.(r) });
  };
  first((r) => r.cut > 0, L("절삭 시작", "First removal"), "ok");
  first((r) => r.openings > 0, L("유출 경로 개방", "Channel opened"), "info");
  first(
    (r) => r.spill > 0,
    L("깊이 경계 초과", "Depth overrun"),
    "risk",
    (r) => fmt(r.spill) + " mm³",
  );
  first(
    (r) => r.alarm != null,
    L("하중 경보", "Force alert"),
    "warn",
    (r) => fmt(r.peak_n) + " N",
  );
  first((r) => r.peak_drill_load > 1e-6, L("드릴 · 인대 접촉", "Burr touched ligament"), "risk");
  first((r) => r.peak_protected > 0, L("보호 조직 접촉", "Protected contact"), "risk");
  first(
    (r) => r.status !== "ok",
    L("명령 차단", "Blocked command"),
    "warn",
    (r) => actions[r.command],
  );
  first(
    (r) => r.swaps > 0,
    L("도구 교체", "Tool change"),
    "info",
    (r) => tools[r.tool],
  );
  first((r) => r.heating_s > 0, L("가열 시작", "Heat applied"), "info");
  first((r) => r.command === "rinse", L("세척 시작", "Rinse applied"), "info");
  first(
    (r) => r.first_touch != null,
    L("탐침 · 인대 접촉", "Probe touched ligament"),
    "ok",
    (r) => fmt(end.first_touch, 3) + " s",
  );
  first(
    (r) => r.peak_n === end.peak_n && r.peak_n > 0,
    L("최대 반력", "Peak force"),
    "info",
    (r) => fmt(r.peak_n) + " N",
  );
  return items.sort((a, b) => a.k - b.k);
}
export function phases(rows) {
  const out = [];
  for (const r of rows.slice(1)) {
    if (out.at(-1)?.action === r.command) out.at(-1).n++;
    else out.push({ action: r.command, n: 1 });
  }
  return out
    .map(
      (o) =>
        `<div class="phase ${o.action}" style="flex:${o.n}" title="${actions[o.action]} · ${time(o.n)}">${o.n >= 7 ? actions[o.action] : ""}</div>`,
    )
    .join("");
}
export function summaryTable(f) {
  const a = f.scores[f.index],
    b = f.other ? f.scores[f.compare] : null;
  const pass = (r) =>
    r.complete
      ? `<strong class="ok">${L("충족", "Met")}</strong>`
      : `<strong class="warn">${L("미충족", "Missed")}</strong>`;
  return `<table class="summary"><thead><tr><th>${L("종료 시점", "Final")} · 10.5 s</th><th>${letter(f.index)}</th>${b ? `<th class="compareText">${letter(f.compare)}</th>` : ""}</tr></thead><tbody>
 <tr><th>${L("골 과제", "Bone task")}</th><td>${pass(a)}</td>${b ? `<td>${pass(b)}</td>` : ""}</tr>
 ${keys
   .filter((k) => k in a)
   .map(
     (k) =>
       `<tr><th>${metrics[k][0]} <small>${unit(k)}</small></th><td>${val(a, k)}</td>${b ? `<td>${val(b, k)}</td>` : ""}</tr>`,
   )
   .join("")}
 </tbody></table>`;
}
export function paintInspector(f, tab, currentKey, reset) {
  const r = f.stats;
  const layer = r.ligament_load != null;
  const key = typeof r[currentKey] === "number" ? currentKey : "force";
  const other = f.other?.[f.tick];
  select($("panelTabs"), "data-panel", tab);
  ["signals", "joints", "score", "events"].forEach((k) => show(k, k === tab));
  if (reset) {
    $("metric").innerHTML = options(
      Object.entries(metrics)
        .filter(([k]) => typeof r[k] === "number")
        .map(([k, item]) => [k, item[0]]),
      key,
    );
    const events = findings(f);
    $("eventList").innerHTML =
      events
        .map(
          (event) =>
            `<button data-k="${event.k}" class="eventButton ${event.status}"><time>${time(event.k)}</time><span>${event.label}</span><small>${event.detail ?? ""}</small>${icon("chevron-right", 14)}</button>`,
        )
        .join("") || `<p>${L("기록된 이벤트가 없습니다.", "No events recorded.")}</p>`;
    $("pins").innerHTML = events
      .filter(
        (a, i) =>
          ["risk", "warn", "ok"].includes(a.status) &&
          !events.slice(0, i).some((b) => b.k === a.k && ["risk", "warn", "ok"].includes(b.status)),
      )
      .map(
        (e) =>
          `<button class="marker ${e.status}" style="left:${(e.k / world.steps) * 100}%" data-k="${e.k}" aria-label="${time(e.k)} ${e.label}" title="${time(e.k)} · ${e.label}"></button>`,
      )
      .join("");
    $("phases").innerHTML = phases(f.trace);
    $("reportTable").innerHTML = summaryTable(f) + `<p class="note">${criterion}</p>`;
  }
  if (tab === "signals") {
    show("mechanics", !!f.project.rig);
    let ref = null;
    if (key === "force") ref = f.project.rig?.load_limit ?? null;
    $("reading").innerHTML = `${val(r, key)} <small>${unit(key)}</small>`;
    $("plot").innerHTML = plot(f.trace, f.other, key, f.tick, ref);
    $("along").innerHTML = other
      ? `<span class="compareText">${letter(f.compare)} · ${val(other, key)} ${unit(key)}</span>`
      : ref
        ? `<span class="warn">${L("경보", "Alert")} ${fmt(ref, 1)} N</span>`
        : time(f.tick);
    const list =
      f.project.policy === "rig_heat"
        ? ["coverage", "spill", "issued", "leak", "nerve_heat", "heat"]
        : ["coverage", "cut", "spill", layer ? "ligament_load" : "leak", "nerve", "heat"];
    if (key === "ligament_load") list[3] = "force";
    $("measures").innerHTML = list
      .map(
        (k) =>
          `<button data-signal="${k}" class="reading ${k === key ? "selected" : ""}"><span>${metrics[k][0]}</span><strong class="${k === "spill" && r[k] > 0 ? "warn" : ""}">${val(r, k)} <small>${unit(k)}</small></strong></button>`,
      )
      .join("");
    $("progress").style.width = Math.max(0, Math.min(100, r.coverage)) + "%";
    $("coveragePct").textContent = fmt(r.coverage, 1) + "%";
    $("activeTool").textContent = tools[r.tool];
    $("toolPosition").textContent = [r.x, r.y, r.z].map((n) => fmt(n, 1)).join("　") + " mm";
  }
  if (tab === "events") {
    all("[data-k]", $("eventList")).forEach((el) =>
      el.classList.toggle("active", Number(el.dataset.k) === f.tick),
    );
  }
  if (tab === "joints") {
    const cfg = f.project.rig;
    $("jointReadings").innerHTML =
      definition([
        [L("현재 공구", "Tool"), tools[r.tool]],
        [
          L("요청 / 적용", "Request / applied"),
          actions[r.request || f.trace[f.tick].request] + " / " + actions[r.command],
        ],
        ["TCP", fmt(cfg?.tcp ?? 215, 1) + " mm"],
        ["X · Y · Z", [r.x, r.y, r.z].map((v) => fmt(v, 1)).join(" / ") + " mm"],
      ]) +
      (cfg
        ? `<table class="summary joint"><thead><tr><th>UR5e</th><th>${L("관절각", "Angle")} °</th><th>${L("토크", "Torque")} N·m</th><th>${L("최대", "Peak")}</th></tr></thead><tbody>
  ${Array.from({ length: 6 }, (_, j) => `<tr><th>J${j + 1}</th><td>${fmt(r["q" + (j + 1)], 1)}</td><td>${fmt(r["tau" + (j + 1)])}</td><td>${fmt(r["max_tau" + (j + 1)])}</td></tr>`).join("")}
  </tbody></table>` +
          definition([
            [L("추종 오차", "Tracking error"), fmt(r.error, 3) + " mm"],
            [L("최소 관절 여유", "Joint margin"), fmt(r.joint_margin, 1) + "°"],
            [L("최대 토크 사용률", "Peak effort"), fmt(r.peak_effort * 100, 1) + "%"],
            [L("최대 반력", "Peak force"), fmt(r.peak_n) + " N"],
          ])
        : `<p>${L("새 시험대에서 관절 계측이 지원됩니다.", "Joint telemetry is available in new experiments.")}</p>`);
  }
}
