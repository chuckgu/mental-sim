import { L, programs, actions, tools, metrics, split, names, criterion, research } from "./locales.js";
import {
  $,
  api,
  all,
  btn,
  bind,
  icon,
  html,
  tool,
  fmt,
  time,
  date,
  letter,
  toast,
  modal,
  show,
  safe,
  Failure,
  busyButton,
  file,
  definition,
} from "./ui.js";
import { summaryTable, findings, plot } from "./charts.js";

const scalar = (v) =>
  typeof v === "string" && /^[\s\u0000-\u001F]*[=+@-]/.test(v) ? "'" + v : (v ?? "");
const quote = (v) => {
  const t = String(scalar(v));
  return /[,\r\n"]/.test(t) ? '"' + t.replaceAll('"', '""') + '"' : t;
};
export function csv(name, rows, bom = true) {
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  const content = [keys.join(","), ...rows.map((r) => keys.map((k) => quote(r[k])).join(","))].join(
    "\r\n",
  );
  file(name + ".csv", (bom ? "\uFEFF" : "") + content + "\r\n", "text/csv;charset=utf-8");
}
function entry(id, i, label, note) {
  return `<button id="${id}">${icon(i, 22)}<span>${label}<small>${note}</small></span></button>`;
}
async function frameZip(doc, name) {
  const res = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op: "bundle", document: doc }),
  });
  if (!res.ok) throw new Failure((await res.json()).error);
  if (res.headers.get("Content-Type") !== "application/zip") throw new Failure("unexpected");
  file(name + ".zip", await res.blob());
}
function sources(cases) {
  const items = [];
  if (cases.some((c) => c.startsWith("local-")))
    items.push(L("로컬 CT 포함 · 외부 공유 주의", "Contains local CT · Keep private"));
  if (cases.some((c) => !c.startsWith("local-"))) items.push("VerSe 2020 · CC BY-SA 4.0");
  return items.join(" / ");
}
export function exportMenu(s) {
  const doc = s.doc(),
    f = s.packet;
  const stem = "drillbench-" + doc.project.case + "-" + doc.project.policy + "-" + letter(doc.index);
  const d = modal(
    L("실험 내보내기", "Export trial"),
    `${f.case.startsWith("local-") ? `<p class="warn">${L("로컬 CT의 형상과 원본 좌표가 포함될 수 있습니다. 내보낸 파일은 별도로 보호하세요.", "Output may include local geometry and source coordinates. Protect the exported files.")}</p>` : ""}<div class="actionList">
 ${entry("bundle", "box", L("분석 패키지 · ZIP", "Analysis bundle · ZIP"), L("명령·시계열·프로젝트·형상 NPZ·센서 PNG", "Commands, traces, project, NPZ state and PNG channels") + " · " + time(f.tick))}
 ${entry("downloadProject", "file-json", L("프로젝트 · JSON", "Project · JSON"), L("설정, 경로 트리, 현재 시점, 재현 검증값", "Setup, branches, cursor and replay digests"))}
 ${entry("resultJSON", "file-text", L("평가 기록 · JSON", "Evaluation · JSON"), L("모든 경로의 측정값과 최종 점수", "All traces and final scores"))}
 ${entry("traceCSV", "table-2", L("시계열 · CSV", "Time series · CSV"), L("현재 경로의 초기 상태와 105개 시점", "Reset and 105 samples from the current path"))}
 ${entry("commandsCSV", "terminal", L("재실행 명령 · CSV", "Replay requests · CSV"), L("현재 경로에서 요청한 명령 105개", "All 105 requests of this path"))}
 ${entry("print", "printer", L("평가 보고서 · PDF 인쇄", "Evaluation report · Print PDF"), L("관측 영상, 그래프, 비교표, 검증 범위", "Images, signal, comparison and limitations"))}
 </div>`,
  );
  $("bundle").onclick = busyButton($("bundle"), async () => {
    await frameZip(doc, stem + "-" + f.tick);
    d.close();
  });
  bind("downloadProject", () => {
    file(stem + ".json", doc);
    d.close();
  });
  bind("resultJSON", async () => {
    file(stem + "-report.json", await api("report", doc));
    d.close();
  });
  bind("traceCSV", () => {
    csv(stem + "-trace", f.trace);
    d.close();
  });
  bind("commandsCSV", () => {
    csv(
      stem + "-commands",
      f.trace.slice(1).map((r) => ({ step: r.step, request: r.request })),
      false,
    );
    d.close();
  });
  bind("print", () => {
    d.close();
    return printScore(s);
  });
}
function pageTitle(title, label) {
  return `<div class="row line printLogo"><strong>DrillBench Studio</strong><span>${label} · ${world.version}</span></div><h1>${html(title)}</h1>`;
}
function printBody(content) {
  const node = $("paper");
  node.innerHTML = content;
  node.hidden = false;
  document.body.classList.add("printing");
  window.onafterprint = () => {
    node.hidden = true;
    document.body.classList.remove("printing");
  };
  return Promise.all(all("img", node).map((i) => i.decode())).then(() => window.print());
}
export function printScore(s) {
  const f = s.packet,
    p = f.project;
  const path = p.paths[f.index];
  const events = findings(f);
  return printBody(`
 ${pageTitle($("title").textContent, L("실험 결과", "Trial report"))}
 <p>CT ${f.case} · ${split(f.case)} · ${programs[p.policy]} · ${p.lag * 100} ms · ${letter(f.index)} · ${time(f.tick)}</p>
 <div class="paperImages">
 ${s.view ? `<img alt="3D" src="${$("gl").toDataURL("image/png")}">` : ""}<img alt="RGB" src="data:image/jpeg;base64,${f.scope}"><img alt="CT" src="data:image/jpeg;base64,${f.section}">
 </div>
 <div class="paperGrid"><div>${summaryTable(f)}<p>${criterion}</p></div><div>
 <h3>${metrics[s.metric][0]} · ${metrics[s.metric][1]}</h3>
 <svg class="paperPlot" viewBox="0 0 360 124">${plot(f.trace, f.other, s.metric, f.tick, null, "printSignal")}</svg>
 <div class="row line"><small>0 s</small><small>${time(f.tick)}</small><small>10.5 s</small></div>
 <h3>${L("실행 중 이벤트", "Events")}</h3>${definition(events.map((e) => [time(e.k), e.label + " " + (e.detail || "")]))}
 </div></div>
 ${
   p.rig
     ? `<h3>UR5e · ${L("시험대 설정", "Rig settings")}</h3>
 <div class="paperSettings">${Object.entries(p.rig)
   .map(([k, v]) => `<div>${names[k]}　<b>${html(v)} ${world.bounds[k]?.[3] || ""}</b></div>`)
   .join("")}</div>`
     : ""
 }
 <div class="paperEnd">${p.engine} · ${path.digest}<br>${research} · ${sources([f.case])}</div>`);
}
export function studyReport(d) {
  const stem = "drillbench-study-" + d.id;
  const m = modal(
    L("평가 내보내기", "Export study"),
    `<p class="note">${html(d.title)} · ${d.done} / ${d.total}</p>
 <div class="actionList">
 ${entry("studyJSON", "file-json", "JSON", L("전체 설정과 재현 가능한 개별 프로젝트", "Full settings and replayable projects"))}
 ${entry("studyCSV", "table-2", "CSV", L("오류를 포함한 실행별 원자료", "Trial rows including errors"))}
 ${entry("studyGroups", "chart-column", L("조건별 통계 · CSV", "Grouped metrics · CSV"), L("분할, 정책, 지연, 설정별 집계", "Split, policy, lag and variant"))}
 ${entry("studyPrint", "printer", L("인쇄 · PDF", "Print PDF"), L("진행률, 조건별 결과와 한계", "Progress, results and caveats"))}
 </div>`,
  );
  bind("studyJSON", () => {
    file(stem + ".json", d);
    m.close();
  });
  bind("studyCSV", () => {
    csv(
      stem,
      d.results.map(({ project, score, ...r }) => ({
        ...r,
        digest: project?.paths[0].digest,
        asset: project?.asset,
        ...score,
      })),
    );
    m.close();
  });
  bind("studyGroups", () => {
    csv(stem + "-groups", d.groups);
    m.close();
  });
  bind("studyPrint", () => {
    m.close();
    return printBody(`${pageTitle(d.title, L("일괄 평가", "Batch results"))}<p>${date(d.created)}　${d.done} / ${d.total} · ${L("오류 ", "Errors ")}${d.errors} · ${html(d.spec.protocol || "Custom")}</p><div>${$("groupResults").querySelector("table").outerHTML}</div>
  <p>${criterion} ${L("같은 CT 반복은 독립 사례가 아닙니다.", "Repeated trials share CTs.")}</p><div class="paperEnd">${research}<br>${html(d.spec.fingerprint || d.id)} · ${sources(d.spec.cases || d.results.map((r) => r.case))}</div>`);
  });
}
