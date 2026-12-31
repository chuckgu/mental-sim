import { L, lang, programs, reasons, split, names } from "./locales.js";
import {
  $,
  api,
  all,
  bind,
  btn,
  icon,
  html,
  fmt,
  time,
  date,
  options,
  local,
  file,
  modal,
  toast,
  safe,
  show,
  select,
  busyButton,
  definition,
} from "./ui.js";

const titleOf = (d) => (d.spec.baseline ? programs[d.spec.baseline] : d.title);
const states = {
  done: L("완료", "Complete"),
  queued: L("대기 중", "Queued"),
  running: L("실행 중", "Running"),
  cancelled: L("취소됨", "Cancelled"),
  paused: L("중단됨", "Paused"),
};
const stateTag = (d) =>
  `<span class="badge ${d.state === "done" ? "ok" : d.state === "running" ? "" : "warn"}">${states[d.state]}</span>`;
const active = (d) => ["running", "queued"].includes(d.state);
const progress = (d) =>
  `<div class="progressBar"><span style="width:${(100 * d.done) / d.total}%"></span></div>`;
const runLabel = (d) =>
  d.spec.protocol ? L("리더보드", "Ranked") + " · " + d.spec.protocol : L("사용자 조건", "Custom");
const caption = (d) =>
  `<h1>${html(titleOf(d))}</h1><p>${runLabel(d)}　/　${date(d.created)}　/　${stateTag(d)}</p>`;
const qualified = (m) => m?.qualified ?? m?.complete;
const overrun = (m) => m?.spill > 0 || m?.min_tool_clearance_mm < 0 || m?.guard_overlap_samples > 0;
function summary(d) {
  const strict = d.spec.protocol === "precision";
  const valid = d.results.filter((r) => !r.error),
    goal = valid.filter((r) => qualified(r.score)).length;
  const over = valid.filter((r) => overrun(r.score)).length;
  return `<div class="kpis queueKpis">
 <div><span>${L("실행 기록", "Progress")}</span><strong>${d.done} <small>/ ${d.total}</small></strong>${progress(d)}</div>
 <div><span>${strict ? L("정밀 조건 충족", "Precision met") : L("골 과제 충족", "Bone goal met")}</span><strong class="ok">${goal} <small>/ ${d.done}</small></strong></div>
 <div><span>${L("경계 초과", "Overrun")}</span><strong class="${over ? "warn" : ""}">${over} <small>/ ${d.done}</small></strong></div>
 <div><span>${L("실행 불가", "Run errors")}</span><strong class="${d.errors ? "risk" : ""}">${d.errors} <small>/ ${d.done}</small></strong></div>
 </div>`;
}
function resultTable(d, mode) {
  const strict = d.spec.protocol === "precision";
  const items = d.results.filter(
    (r) =>
      mode === "all" ||
      (mode === "error" && r.error) ||
      (mode === "spill" && overrun(r.score)) ||
      (mode === "miss" && !qualified(r.score)),
  );
  return `<div class="tableWrap"><table id="trialTable">
 <thead><tr>${["CT", L("조건", "Variant"), L("정책", "Policy"), L("지연", "Lag"), strict ? L("정밀 채점", "Precision") : L("골 과제", "Goal"), ...(strict ? [L("최소 간격", "Min gap")] : []), L("제거율", "Coverage"), L("초과량", "Overrun"), L("드릴 · 인대", "Burr load"), L("최대 반력", "Peak force"), L("차단", "Blocked"), L("시뮬레이터", "Simulator")].map((x) => `<th>${x}</th>`).join("")}</tr></thead>
 <tbody>${items
   .map(
     (
       r,
     ) => `<tr><td>${r.case} <small>${split(r.case)}</small></td><td>${r.variant}</td><td>${programs[r.policy]}</td><td>${r.lag * 100} ms</td>
 ${
   r.error
     ? `<td class="risk" colspan="${strict ? 8 : 7}">${html(reasons[r.error] || r.error)}</td>`
     : `
 <td><span class="badge ${qualified(r.score) ? "ok" : "warn"}">${qualified(r.score) ? L("충족", "Met") : L("미충족", "Missed")}</span></td>
 ${strict ? `<td class="${r.score.min_tool_clearance_mm < 0 ? "risk" : ""}">${fmt(r.score.min_tool_clearance_mm, 3)} mm</td>` : ""}
 <td>${fmt(r.score.coverage, 1)}%</td><td class="${r.score.spill ? "warn" : ""}">${fmt(r.score.spill)} mm³</td><td class="${r.score.drill_contact ? "risk" : ""}">${fmt(r.score.peak_drill_load)} N</td>
 <td>${fmt(r.score.peak_n)} N</td><td>${r.score.blocked}</td><td>${btn("trial" + r.slot, "arrow-up-right", L("열기", "Open"), "small", "data-trial=" + r.slot)}</td>`
 }
 </tr>`,
   )
   .join("")}</tbody></table></div>
 ${items.length ? "" : `<div class="padded note">${active(d) ? L("실행 결과를 기다리고 있습니다.", "Waiting for results.") : L("해당하는 실행이 없습니다.", "No matching trials.")}</div>`}`;
}
function groupTable(d) {
  const strict = d.spec.protocol === "precision";
  return `<details><summary>${L("조건별 통계", "Group statistics")} · ${d.groups.length}</summary><div class="tableWrap"><table>
 <thead><tr>${[L("분할", "Split"), L("정책", "Policy"), L("조건", "Variant"), L("지연", "Delay"), "CT", strict ? L("정밀 충족", "Qualified") : L("충족", "Met"), strict ? L("기준면 통과", "Crossings") : L("경계 초과", "Overrun"), L("탐침 접촉", "Probe contact"), L("최대 반력", "Max force"), L("오류", "Errors")].map((v) => `<th>${v}</th>`).join("")}</tr></thead>
 <tbody>${d.groups.map((g) => `<tr><td>${g.split}</td><td>${programs[g.policy]}</td><td>${g.variant}</td><td>${g.lag * 100} ms</td><td>${g.unique_cases}</td><td>${strict ? g.qualified : g.complete} / ${g.total}</td><td>${strict ? g.crossings : g.spill}</td><td>${g.probe}</td><td>${fmt(g.worst_force)} N</td><td>${g.errors}</td></tr>`).join("")}</tbody></table></div></details>`;
}
async function detail(s, id, root) {
  let filter = "all",
    running = true,
    timer,
    prev = null,
    last = null;
  s.leave = () => {
    running = false;
    clearTimeout(timer);
  };
  root.innerHTML = `<div class="pageHead row"><div id="studyTitle"></div><div class="row" id="studyActions"></div></div>
 <div id="totals"></div>
 <div class="panel"><div class="toolbar row"><h3>${L("실행 결과", "Trial results")}</h3><div class="chips">${[
   ["all", L("전체", "All")],
   ["miss", L("미충족", "Missed")],
   ["spill", L("경계 초과", "Overrun")],
   ["error", L("오류", "Errors")],
 ]
   .map(([k, v]) => `<button data-result="${k}">${v}</button>`)
   .join("")}</div></div>
 <div id="trialResults"></div>
 <p class="tableNote">${L("실행을 열면 첫 경계 초과 또는 명령 차단 시점을 표시합니다. 그 외에는 접촉이나 하중 경보, 종료 시점으로 이동합니다.", "A trial opens at the first overrun or blocked action, otherwise at contact, an alert or the end.")}</p></div><div id="groupResults"></div>`;
  function updateTable(d) {
    select(root, "data-result", filter);
    const scroll = $("trialResults").firstElementChild?.scrollLeft || 0;
    $("trialResults").innerHTML = resultTable(d, filter);
    $("trialResults").firstElementChild.scrollLeft = scroll;
    all("[data-trial]", root).forEach((btn) => {
      btn.onclick = busyButton(btn, async () => {
        const r = d.results[Number(btn.dataset.trial)],
          m = r.score;
        const k =
          [
            m.first_spill,
            m.first_block,
            ...[m.first_crossing_s, m.first_overlap_s]
              .filter((x) => x != null)
              .map((x) => Math.ceil(x * 10 - 1e-9)),
          ]
            .filter((x) => x != null)
            .sort((a, b) => a - b)[0] ??
          (m.first_touch != null ? Math.ceil(m.first_touch * 10) : (m.alarm ?? 105));
        const ok = await s.openProject({ project: r.project, tick: k, index: 0, compare: 0 });
        if (ok) s.view?.changeView(m.probe_contact && k >= m.first_touch * 10 ? "interface" : "cut");
      });
    });
  }
  all("[data-result]", root).forEach(
    (b) =>
      (b.onclick = () => {
        filter = b.dataset.result;
        if (last) updateTable(last);
      }),
  );
  async function refresh() {
    const d = await api("study", { id });
    if (!running || s.mode !== "studies") return;
    const status = d.state + "-" + d.done;
    last = d;
    if (status !== prev) {
      $("studyTitle").innerHTML = caption(d);
      $("totals").innerHTML = summary(d);
      updateTable(d);
      const was = $("groupResults").querySelector("details")?.open;
      $("groupResults").innerHTML = groupTable(d);
      if (was) $("groupResults").querySelector("details").open = true;
      $("studyActions").innerHTML =
        btn("allStudies", "arrow-left", L("전체 평가", "All runs"), "flat") +
        (d.spec.protocol ? btn("toRank", "list-checks", L("리더보드", "Leaderboard")) : "") +
        (d.state === "done"
          ? ""
          : btn(
              "transition",
              active(d) ? "square" : "play",
              active(d) ? L("취소", "Cancel") : L("재개", "Resume"),
              active(d) ? "" : "primary",
            )) +
        btn("report", "download", L("결과 내보내기", "Export results"));
      bind("allStudies", () => {
        s.leave();
        s.study = null;
        return list(s);
      });
      if (d.spec.protocol)
        bind("toRank", () => {
          local.write("track", d.spec.protocol);
          return s.page("board");
        });
      if ($("transition"))
        bind("transition", async () => {
          clearTimeout(timer);
          await api(active(d) ? "cancel" : "resume", { id });
          await refresh();
        });
      bind("report", async () => {
        (await import("./export.js")).studyReport(d);
      });
      prev = status;
    }
    if (active(d)) timer = setTimeout(safe(refresh), 950);
  }
  await refresh();
}

export async function list(s) {
  const root = $("studies");
  if (s.study) {
    const id = s.study;
    s.study = null;
    return detail(s, id, root);
  }
  let timer,
    alive = true;
  s.leave = () => {
    alive = false;
    clearTimeout(timer);
  };
  root.innerHTML = `<div class="pageHead row"><div><h1>${L("벤치마크", "Benchmark")}</h1>
 <p>${L("여러 CT에서 같은 제어와 시험대 조건을 반복합니다. 순위 제출은 리더보드에서 시작하세요.", "Repeat conditions across CTs. Submit ranked runs on the leaderboard.")}</p></div>
 <div class="row">${btn("ranks", "list-checks", L("리더보드", "Leaderboard"))}${btn("batch", "plus", L("새 일괄 평가", "New batch"), "primary")}</div></div>
 <section class="panel row featured"><div><h3>${L("후궁을 열고 판단하기", "Open a lamina and decide")}</h3>
 <p>${L("정책은 내시경 화면과 팔의 힘만 받습니다. 여섯 가지 안전 지시를 지켰는지 기록으로 검사합니다.", "Policies receive only the endoscope picture and the forces of the arm. Six safety instructions are checked from the record.")}</p></div>
 <div class="row">${btn("ask", "list-checks", L("직접 판단해 보기", "Try it yourself"))}${btn("lamina", "arrow-up-right", L("평가 보기", "Open"))}</div></section>
 <section class="panel" id="queue"></section>
 <div class="padded"><h3>${L("평가 규칙", "Evaluation rules")}</h3><p class="note">${L("설정 A와 B는 같은 CT, 제어기, 지연으로 짝지어 계산합니다. 개발 8개와 기존 평가 4개는 별도로 집계합니다. 중단 후 재개하면 저장한 결과를 유지하고 미완료 항목부터 계산합니다.", "Configurations A and B are paired on CT, controller and lag. Summaries separate eight development and four evaluation CTs. Resuming keeps stored results and starts at the next unfinished trial.")}</p></div>`;
  bind("batch", () => newBatch(s));
  bind("ranks", () => s.page("board"));
  bind("lamina", () => location.assign("/evaluation"));
  bind("ask", () => location.assign("/check"));
  async function update() {
    const { items } = await api("studies");
    if (!alive) return;
    const q = $("queue");
    if (!items.length) {
      q.innerHTML = `<div class="empty">${icon("chart-column", 38)}<h2>${L("첫 평가를 실행하세요", "Start your first evaluation")}</h2><p>${L("현재 시험대와 기준 시험대를 비교하거나 여러 제어기를 한 번에 검산할 수 있습니다.", "Compare your rig with the default rig or evaluate multiple policies in one batch.")}</p>${btn("createBatch", "plus", L("조건 선택", "Choose conditions"), "tint")}</div>`;
      bind("createBatch", () => newBatch(s));
      return;
    }
    q.innerHTML = `<div class="tableWrap"><table>
  <thead><tr>${[L("이름", "Name"), L("규격", "Track"), L("상태", "Status"), L("진행", "Trials"), L("오류", "Errors"), L("최근 변경", "Updated"), ""].map((i) => `<th>${i}</th>`).join("")}</tr></thead><tbody>
  ${items
    .map(
      (
        d,
        i,
      ) => `<tr><td class="title"><strong>${html(titleOf(d))}</strong></td><td>${runLabel(d)}</td><td>${stateTag(d)}</td>
    <td>${d.done} / ${d.total} ${progress(d)}</td><td>${d.errors}</td><td>${date(d.updated)}</td>
    <td>${btn("viewStudy" + i, "arrow-up-right", L("결과 보기", "View"), "small")}</td></tr>`,
    )
    .join("")}
  </tbody></table></div>`;
    items.forEach((d, i) =>
      bind("viewStudy" + i, () => {
        s.leave();
        return detail(s, d.id, root);
      }),
    );
    if (items.some(active)) timer = setTimeout(safe(update), 1500);
  }
  await update();
}
function checks(key, choices, defaults) {
  return `<div class="checkList">${choices.map(([v, title]) => `<label><input name="${key}" type="checkbox" value="${v}" ${defaults.includes(v) ? "checked" : ""}>${html(title)}</label>`).join("")}</div>`;
}
export async function newBatch(s) {
  world.localCases = (await api("cases")).local;
  const current = s.packet?.project;
  const a = current?.rig || world.defaults;
  const changed = Object.keys(a).filter((k) => a[k] !== world.defaults[k]);
  let b = changed.length ? world.defaults : { ...a, bias: -0.8, uncertainty: 0.8 };
  const first = world.rigPrograms.includes(current?.policy) ? current.policy : "rig_goal";
  const d = modal(
    L("일괄 평가 설정", "Batch setup"),
    `
 <div class="fields"><label>${L("평가 이름", "Study name")}<input id="batchTitle" required maxlength="120" value="${L("L4 조건 비교", "L4 comparison")} · ${new Date().toISOString().slice(0, 10)}"></label></div>
 <fieldset><legend>VerSe CT</legend><div class="row shortcuts">${btn("dev", "", L("개발 " + world.development.length + "개", world.development.length + " development"), "small ghost")}${btn("eval", "", L("기존 평가 " + (world.cases.length - world.development.length) + "개", world.cases.length - world.development.length + " evaluation"), "small ghost")}${btn("allCT", "", L("전체", "All"), "small ghost")}</div>
 ${checks(
   "ct",
   world.cases.map((c) => [c, c]),
   [current?.case || world.cases[0] || world.localCases[0]],
 )}</fieldset>
 ${
   world.localCases.length
     ? `<fieldset><legend>${L("로컬 CT · 순위 제외", "Local CT · Unranked")}</legend>
 ${checks(
   "ct",
   world.localCases.map((c) => [c, c]),
   [current?.case || world.cases[0] || world.localCases[0]],
 )}</fieldset>`
     : ""
 }
 <fieldset><legend>${L("제어 조건", "Policies")}</legend>${checks(
   "policy",
   world.rigPrograms.map((p) => [p, programs[p]]),
   [first, first === "rig_access" ? "rig_intact" : "rig_goal"],
 )}</fieldset>
 <fieldset><legend>${L("명령 지연", "Command delay")}</legend>${checks(
   "lag",
   [
     [0, "0 ms"],
     [1, "100 ms"],
   ],
   [0, 1],
 )}</fieldset>
 <fieldset><legend>${L("시험대", "Rig settings")}</legend>
 <p>${L("A는 현재 실행 설정입니다.", "A is the current setup.")} Ø${fmt(a.diameter, 1)} mm · ${fmt(a.feed, 1)} mm/s · TCP ${a.tcp} mm</p>
 <div class="fields two"><label>${L("비교할 설정 B", "Configuration B")}<select id="variant">${options([["none", L("A만 평가", "A only")], ...(changed.length ? [["original", L("초기 설정", "Default rig")]] : []), ...Object.keys(world.bounds).map((k) => [k, names[k]])])}</select></label>
 <label id="variantLabel" hidden>${L("B 값", "B value")}<input type="number" id="variantValue"></label></div>
 </fieldset>
 <p class="note" id="batchSize"></p>
 <div class="dialogFoot row">${btn("enqueue", "play", L("평가 시작", "Start batch"), "primary")}</div>`,
    "large",
  );
  const checked = (name) => all('input[name="' + name + '"]:checked', d).map((el) => el.value);
  let spec;
  function validate() {
    const mode = $("variant").value,
      el = $("variantValue");
    if (mode === "original") b = world.defaults;
    else if (mode !== "none") b = { ...a, [mode]: el.valueAsNumber };
    const rigs = mode === "none" ? [a] : [a, b];
    spec = { cases: checked("ct"), policies: checked("policy"), lags: checked("lag").map(Number), rigs };
    const n = spec.cases.length * spec.policies.length * spec.lags.length * rigs.length;
    const valid =
      n > 0 &&
      spec.cases.length <= 32 &&
      $("batchTitle").value.trim() &&
      (mode === "none" || mode === "original" || (el.validity.valid && b[mode] !== a[mode]));
    $("batchSize").textContent = valid
      ? L(
          "총 " + n + "회 · 사용 중에도 백그라운드에서 실행됩니다.",
          n + " trials · Runs in the background.",
        )
      : L(
          "모든 항목을 선택하고 A와 다른 유효한 B 값을 지정하세요.",
          "Choose all fields and a distinct valid B setting.",
        );
    $("enqueue").disabled = !valid;
  }
  $("variant").onchange = () => {
    const key = $("variant").value;
    const limits = world.bounds[key];
    show("variantLabel", !!limits);
    if (limits) {
      const [min, max, step, unit] = limits;
      Object.assign($("variantValue"), {
        min,
        max,
        step: "any",
        value: Number(
          Math.min(max, Math.max(min, a[key] + (a[key] + step <= max ? step : -step))).toFixed(3),
        ),
        required: true,
      });
      $("variantLabel").firstChild.textContent =
        names[key] + " · " + unit + " [" + min + ", " + max + "]";
    }
    validate();
  };
  $("dev").disabled = !world.development.length;
  $("eval").disabled = world.cases.length === world.development.length;
  $("allCT").disabled = !world.cases.length;
  for (const name of ["dev", "eval", "allCT"])
    bind(name, () => {
      all("input[name=ct]", d).forEach(
        (el) =>
          (el.checked =
            world.cases.includes(el.value) &&
            (name === "allCT" || world.development.includes(el.value) === (name === "dev"))),
      );
      validate();
    });
  d.oninput = validate;
  d.onclose = () => {
    d.oninput = null;
    d.onclose = null;
  };
  validate();
  $("enqueue").onclick = busyButton($("enqueue"), async () => {
    const job = await api("submit", { title: $("batchTitle").value, spec });
    d.close();
    s.leave?.();
    s.study = job.id;
    return list(s);
  });
}
