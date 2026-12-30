import { L, programs, split } from "./locales.js";
import {
  $,
  api,
  all,
  icon,
  html,
  btn,
  tool,
  bind,
  select,
  modal,
  toast,
  date,
  show,
  local,
  confirmChoice,
  busyButton,
  Failure,
  safe,
  warn,
  file,
} from "./ui.js";

function csvActions(text) {
  const lines = text
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/);
  const pairs = lines.map((line) => line.split(",").map((v) => v.trim().replace(/^"([^"]*)"$/, "$1")));
  if (
    pairs[0].join(",") !== "step,request" ||
    pairs.length !== 106 ||
    pairs
      .slice(1)
      .some(([k, v, ...extra], i) => extra.length || String(i + 1) !== k || !world.actions.includes(v))
  ) {
    throw new Error(
      L(
        "CSV에는 step,request 열과 1~105번 명령이 순서대로 필요합니다.",
        "Use CSV columns step,request with steps 1 through 105 in order.",
      ),
    );
  }
  return pairs.slice(1).map((r) => r[1]);
}
export async function importFile(s, input) {
  if (input.size > 16 * 1024 * 1024) throw new Failure("size");
  const text = await input.text();
  if (input.name.toLowerCase().endsWith(".csv")) {
    const tape = csvActions(text);
    const current = s.packet?.project;
    const cfg = {
      case: current?.case || world.cases[0] || world.localCases[0],
      lag: current?.lag || 0,
      rig: current?.rig || world.defaults,
    };
    const d = modal(
      L("명령 CSV 실행", "Execute action CSV"),
      `<p>${html(input.name)} · 105 ${L("명령", "actions")} · CT ${cfg.case} · ${cfg.lag * 100} ms</p>
  <p class="note">${L("현재 설정에서 명령을 적용하고 새 프로젝트를 만듭니다. CSV에 적힌 명령만 사용합니다.", "Apply these commands on the current setup as a new project. Only the requests in the CSV are used.")}</p>
  <div class="dialogFoot row">${btn("runCSV", "play", L("실행", "Run"), "primary")}</div>`,
    );
    bind("runCSV", () => {
      d.close();
      return s.run({ ...cfg, tape });
    });
    return;
  }
  let data;
  try {
    data = JSON.parse(text.replace(/^\uFEFF/, ""));
  } catch {
    throw new Failure("invalid");
  }
  if (data?.format === "drillbench.submission/1") {
    if (input.size > 250000) throw new Failure("size");
    return (await import("./board.js")).challenge(s, data);
  }
  if (data?.format === "drillbench.commands/1") {
    if (
      !Array.isArray(data.tape) ||
      data.tape.length !== 105 ||
      data.tape.some((k) => !world.actions.includes(k))
    )
      throw new Failure("invalid");
    $("dialog").close();
    return s.run({ case: data.case, lag: data.lag, rig: data.rig, tape: data.tape });
  }
  const d = data?.document || data;
  if (!d?.project) throw new Failure("invalid");
  const { project, index, compare, tick } = d;
  if (JSON.stringify(project).length > 16384) throw new Failure("size");
  $("dialog").close();
  await s.openProject({ project, index, compare, tick }, null, true);
}

export function save(s) {
  const doc = s.doc(),
    meta = s.project;
  const title = meta?.title || $("title").textContent + " · " + doc.project.case;
  const d = modal(
    L("프로젝트 저장", "Save project"),
    `
 <p>CT ${doc.project.case} · ${programs[doc.project.policy]} · ${doc.project.paths.length} ${L("개 경로", "paths")}</p>
 <form id="saveForm"><div class="fields">
 <label>${L("프로젝트 이름", "Project name")}<input id="projectName" required maxlength="120" value="${html(title)}"></label>
 <label>${L("실험 메모", "Notes")}<textarea id="notes" maxlength="2000" placeholder="${L("변경한 조건과 관찰 내용을 기록하세요.", "Record configuration changes and observations.")}">${html(meta?.notes || "")}</textarea></label>
 </div><p class="note">${L("이 장비에만 저장됩니다. 이름과 메모에 환자 정보를 입력하지 마세요.", "Stored on this computer. Keep patient identifiers out of names and notes.")}</p>
 <div class="dialogFoot row">${meta ? btn("copyProject", "copy", L("사본 저장", "Save copy")) : ""}
 <button class="primary" type="submit" id="saveRevision">${icon("save")}${meta ? "v" + (meta.revision + 1) + L(" 저장", " · Save") : L("저장", "Save")}</button></div></form>`,
  );
  $("projectName").select();
  let busy = false;
  async function commit(copy = false) {
    if (busy || !$("saveForm").reportValidity()) return;
    busy = true;
    const name = $("projectName").value;
    const notes = $("notes").value;
    const buttons = all("button", d);
    buttons.forEach((b) => (b.disabled = true));
    try {
      const out = await api("save", {
        title: name,
        notes,
        document: doc,
        ...(meta && !copy ? { id: meta.id, revision: meta.revision } : {}),
      });
      s.project = { id: out.id, revision: out.revision, title: out.title, notes: out.notes };
      s.dirty = false;
      s.scheduleSave();
      d.close();
      toast(out.title + " · v" + out.revision + L(" 저장됨", " saved"));
    } catch (e) {
      warn(e);
    } finally {
      busy = false;
      buttons.forEach((b) => (b.disabled = false));
    }
  }
  $("saveForm").onsubmit = (e) => {
    e.preventDefault();
    commit();
  };
  if (meta) bind("copyProject", () => commit(true));
}
async function loadRevision(s, item, rev) {
  const d = await api("project", { id: item.id, ...(rev ? { revision: rev } : {}) });
  const meta = { id: item.id, revision: item.revision, title: d.title, notes: d.notes };
  $("dialog").close();
  const ok = await s.openProject(d.document, meta, rev != null && rev !== item.revision);
  if (ok && rev && rev !== item.revision)
    toast(
      L(
        "이전 기록을 열었습니다. 저장하면 새 버전으로 남습니다.",
        "Older revision opened. Save to create a new version.",
      ),
    );
}
async function history(s, item) {
  const rows = await api("history", { id: item.id });
  modal(
    item.title,
    `<p class="note">${L("이전 버전을 열고 저장하면 기존 버전을 보존하고 새 버전을 만듭니다.", "Open and save an earlier revision to append a new one.")}</p>
 <div class="actionList">${rows.items.map((row) => btn("history" + row.revision, "history", "v" + row.revision + " · " + date(row.updated) + " · " + row.title)).join("")}</div>`,
  );
  for (const row of rows.items) bind("history" + row.revision, () => loadRevision(s, item, row.revision));
}
export async function list(s) {
  let archived = false,
    rows = [];
  const root = $("library");
  root.innerHTML = `<div class="row pageHead">
 <div><h1>${L("프로젝트", "Projects")}</h1>
 <p>${L("이 장비에 저장한 실험과 변경 기록입니다.", "Experiments and revisions on this workstation.")}</p></div>
 <div class="row">${btn("import", "upload", L("파일 열기", "Open file"))}${btn("addProject", "plus", L("새 실험", "New trial"), "primary")}</div>
 </div>
 <section class="panel">
 <div class="toolbar row">
 <div class="chips"><button data-arch="0">${L("프로젝트", "Active")}</button><button data-arch="1">${L("보관됨", "Archived")}</button></div>
 <label class="search">${icon("search", 15)}<input id="query" type="search" aria-label="${L("프로젝트 검색", "Search projects")}" placeholder="${L("이름, CT, 메모 검색", "Name, CT, notes")}"></label>
 </div><div id="items"></div></section>
 ${world.cases.length ? `<div class="row sampleHead"><h2>${L("시작 예제", "Starter experiments")}</h2></div>` : `<section class="panel empty"><h2>${L("공개 예제 준비", "Prepare examples")}</h2><pre>./studio prepare --track quick</pre><p>${L("실행 후 Studio를 다시 시작하세요. 가져온 로컬 CT는 시험대 설정에서 선택할 수 있습니다.", "Restart Studio after setup. Imported local CTs are available in Rig design.")}</p></section>`}
 <section class="samples">
 ${[
   ["rig_access", "005", "activity", L("드릴과 탐침의 접촉 시점 비교", "Compare drill and probe touch")],
   [
     "rig_bound",
     "034",
     "shield-check",
     L("−0.8 mm 위치 오차와 100 ms 지연", "−0.8 mm bias with 100 ms delay"),
   ],
   ["rig_heat", "113", "waves", L("가열 후 색소 유출량 비교", "Inspect tracer flow after heating")],
 ]
   .filter(() => world.cases.length)
   .map(([policy, c, ic, label]) => [policy, world.cases.includes(c) ? c : world.cases[0], ic, label])
   .map(
     ([policy, c, ic, label]) =>
       `<button class="panel" data-example="${policy}" data-ct="${c}">${icon(ic, 22)}<strong>${programs[policy]}</strong><small>CT ${c} · ${label}</small></button>`,
   )
   .join("")}</section>
 <p class="note">${L("프로젝트 JSON, 명령 CSV, 리더보드 제출 JSON을 열 수 있습니다. 자동 저장본은 시뮬레이터 탭에서 확인하세요.", "Open project JSON, command CSV or leaderboard submission JSON. Autosaved drafts stay in Simulator.")}</p>`;
  const open = () => {
    if (s.mode === "library") $("file").click();
  };
  bind("import", open);
  bind("addProject", () => s.page("setup"));
  all("[data-example]", root).forEach(
    (el) =>
      (el.onclick = safe(() => {
        const { example, ct } = el.dataset;
        return s.run({
          case: ct,
          view: example === "rig_heat" ? "response" : "cut",
          policy: example,
          lag: example === "rig_bound" ? 1 : 0,
          rig: {
            ...world.defaults,
            ...(example === "rig_bound" ? { bias: -0.8, uncertainty: 0.8, load_limit: 3 } : {}),
          },
        });
      })),
  );
  function draw() {
    const q = $("query").value.trim().toLowerCase();
    const items = rows.filter((d) =>
      [d.title, d.notes, d.case, programs[d.policy]].join(" ").toLowerCase().includes(q),
    );
    if (!items.length) {
      $("items").innerHTML =
        `<div class="empty">${icon(archived ? "archive" : "folders", 34)}<h2>${q ? L("검색 결과가 없습니다", "No matching projects") : archived ? L("보관한 프로젝트가 없습니다", "Archive is empty") : L("저장한 프로젝트가 없습니다", "No saved projects yet")}</h2>
    <p>${q ? L("다른 이름이나 CT 번호를 입력하세요.", "Try a different name or CT.") : L("시뮬레이터에서 저장하거나 외부 프로젝트를 불러오세요.", "Save from the simulator or open a project file.")}</p>${btn("browse", "folder-open", L("파일 열기", "Open file"))}</div>`;
      bind("browse", open);
      return;
    }
    $("items").innerHTML =
      `<div class="tableWrap"><table><thead><tr>${[L("프로젝트", "Project"), "CT", L("제어 정책", "Policy"), L("버전", "Revision"), L("경로", "Paths"), L("최근 변경", "Updated"), ""].map((k) => `<th>${k}</th>`).join("")}</tr></thead>
  <tbody>${items
    .map(
      (
        d,
        i,
      ) => `<tr><td class="title"><strong>${html(d.title)}</strong><small>${html(d.notes.slice(0, 92))}</small></td><td>${d.case}</td><td>${programs[d.policy]}</td><td>v${d.revision}</td><td>${d.paths}</td>
  <td>${date(d.updated)}</td><td><div class="row">
  ${archived ? "" : btn("openProject" + i, "arrow-up-right", L("열기", "Open"), "small") + tool("history" + i, "history", L("버전 기록", "History"), "ghost")}
  ${tool("archive" + i, archived ? "archive-restore" : "archive", archived ? L("복원", "Restore") : L("보관", "Archive"), "ghost")}</div></td></tr>`,
    )
    .join("")}</tbody></table></div>`;
    items.forEach((d, i) => {
      if (!archived) {
        bind("openProject" + i, () => loadRevision(s, d));
        bind("history" + i, () => history(s, d));
      }
      bind("archive" + i, async () => {
        await api("archive", { id: d.id, revision: d.revision, archived: !archived });
        if (s.project?.id === d.id && !archived) {
          s.project = null;
          s.scheduleSave();
        }
        toast(archived ? L("복원했습니다.", "Restored.") : L("보관함으로 옮겼습니다.", "Archived."));
        await refresh();
      });
    });
  }
  async function refresh() {
    const result = await api("projects", { archived });
    if (s.mode !== "library") return;
    rows = result.items;
    select(root, "data-arch", archived ? "1" : "0");
    draw();
  }
  all("[data-arch]", root).forEach(
    (b) =>
      (b.onclick = safe(() => {
        archived = b.dataset.arch === "1";
        return refresh();
      })),
  );
  $("query").oninput = draw;
  await refresh();
}
