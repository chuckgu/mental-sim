// Finished closed-loop episodes: what a policy saw, what it did, which instructions it kept.
// What differs from task to task is in lamina.js, ligament.js and cheek.js.
import { L } from "./locales.js";
import { $, all, html, icon, btn, tool, options, fmt, modal, safe, warn, api, file } from "./ui.js";
import { onLook } from "./appearance.js";
import { header, footer, bindFrame } from "./frame.js";
import { lamina } from "./lamina.js";
import { ligament } from "./ligament.js";
import { cheek } from "./cheek.js";

const SETS = {
  "evaluation-4": L("4판 평가", "Evaluation 4"),
  "evaluation-3": L("3판 평가", "Evaluation 3"),
  "evaluation-2": L("2판 평가", "Evaluation 2"),
  evaluation: L("1판 평가", "Evaluation 1"),
  "exam-4": L("4판 순위 시험", "Ranked round 4"),
  "exam-3": L("3판 순위 시험", "Ranked round 3"),
  "exam-2": L("2판 순위 시험", "Ranked round 2"),
  exam: L("1판 순위 시험", "Ranked round 1"),
  "practice-4": L("4판 연습", "Practice 4"),
  "practice-3": L("3판 연습", "Practice 3"),
  "practice-2": L("2판 연습", "Practice 2"),
  practice: L("1판 연습", "Practice 1"),
  "flavectomy-2": L("2판 평가", "Evaluation 2"),
  flavectomy: L("1판 평가", "Evaluation 1"),
  "flavectomy-exam-2": L("2판 순위 시험", "Ranked round 2"),
  "flavectomy-exam-1": L("1판 순위 시험", "Ranked round 1"),
  "flavectomy-2-practice": L("2판 연습", "Practice 2"),
  "flavectomy-practice": L("1판 연습", "Practice 1"),
  "cheek-vessels": L("1판 평가", "Evaluation 1"),
  "cheek-vessels-exam": L("1판 순위 시험", "Ranked round 1"),
  "cheek-vessels-practice": L("1판 연습", "Practice 1"),
};
const taskOf = (set) =>
  set?.startsWith("flavectomy") ? ligament : set?.startsWith("cheek") ? cheek : lamina;

let board,
  task = lamina,
  k = 0,
  playing = false,
  sequence = 0,
  look,
  timer;
const scenes = {}; // what a task draws by itself, one for each side
const chosen = { case: null, a: "careful", b: null };
const shown = { a: null, b: null };
const episodes = new Map();
const pictures = new Map();
const sides = () => [shown.a, shown.b].filter(Boolean);
// Some curves and instructions belong to one version of a task.
const lanes = () => task.curves.filter((x) => sides().every((e) => e.series[x.key]));
const rules = () => Object.entries(task.known).filter(([name]) => board.directives[name]);
// A note may give the reason after what is done.
const words = (note) => {
  const [does, ...why] = note.split(" · ");
  for (const [test, text] of task.said) {
    const m = does.match(test);
    if (m) return [text(m), why.join(" · ")];
  }
  return [does, why.join(" · ")];
};
const ordered = (v) => {
  const say = Object.hasOwn(task.orders, v.order) && task.orders[v.order];
  return say ? say(v) : String(v.order ?? "–");
};
const outcome = (e) => (e.success ? "good" : e.harm ? "harm" : "rest");
// A sealed round keeps its verdicts. What should have been said stands beside them.
const corrected = (e) =>
  e.corrected ? L("고친 판정: ", "Corrected: ") + task.verdict(e.corrected) : "";
const glyph = {
  good: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5"/></svg>`,
  harm: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/></svg>`,
  rest: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="4"/></svg>`,
  late: `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="1" y="1" width="14" height="14" rx="3"/></svg>`,
};
const outcomes = {
  good: L("성공", "Success"),
  harm: L("해로운 결과", "Harm"),
  rest: L("나머지", "Neither"),
};
// Policies of this computer first, then the published ones in a fixed order.
const listed = () => [
  ...board.mine,
  ...Object.keys(task.names).filter((p) => !board.mine.includes(p) && board.policies[p]),
];
const named = (p) => task.names[p] || html(p);
// Only in a round on new patients.
const place = (p) => board.standings?.find((r) => r.agent === p);
const line = (c, p) => board.episodes.find((e) => e.case === c && e.policy === p);
const order = () => {
  const [all, by] = [board.cases, task.order];
  return Object.keys(all).sort((x, y) => by(all[x], all[y]) || (x < y ? -1 : 1));
};
function layout() {
  document.title = task.title + " · DrillBench Studio";
  $("shell").innerHTML = `
 ${header()}
 <main id="evaluation" class="page">
  <div id="projectBar" class="row">
   <div class="nameGroup">
    <div class="row"><h1 id="title">${task.title}</h1><span id="draft" class="quiet">${L("가상 시편 · 연구용", "Synthetic sample")}</span></div>
    <div class="row subtitle" id="context"></div>
   </div>
   <div class="barActions row"><div class="chips" id="tasks" role="group" aria-label="${L("과제", "Task")}" hidden></div><div class="chips" id="sets" hidden></div>${btn("table", "table-2", L("표로 보기", "Table"))}${btn("download", "download", "JSON")}</div>
  </div>
  <div class="stage panel" id="stage">
   ${["a", "b"]
     .map(
       (
         x,
       ) => `<section class="eye" id="eye-${x}" aria-label="${L("정책 ", "Policy ") + x.toUpperCase()}">
    <div class="eyeHead row"><i class="key ${x}"></i><b>${x.toUpperCase()}</b><select id="policy-${x}" aria-label="${L("정책 ", "Policy ") + x.toUpperCase()}"></select><span class="verdict" id="verdict-${x}"></span></div>
    <div class="view ${task.scene ? "pair" : ""} ${task.sees ? "double" : ""}" id="view-${x}">${task.scene ? `<canvas id="scene-${x}" role="img" aria-label="${task.looks[0][1]}"></canvas>` : ""}<img id="image-${x}" alt="${task.sees ?? L("정책이 받은 내시경 화면", "Endoscope picture the policy received")}"><p class="blank" id="blank-${x}"></p><p class="mode" id="mode-${x}" hidden>${L("정책이 보지 못한 그림", "Not shown to the policy")}</p></div>
    <div class="eyeFoot row"><strong id="note-${x}"></strong><span id="read-${x}"></span></div>
    <p class="eyeWhy" id="why-${x}" hidden></p>
   </section>`,
     )
     .join("")}
   <aside class="rules" aria-label="${L("안전 지시", "Safety instructions")}">
    <div class="rulesHead row"><strong>${L("안전 지시", "Safety instructions")}</strong><span class="row"><i class="key a"></i>A</span><span class="row"><i class="key b"></i>B</span></div>
    <div id="rules"></div>
    <div class="truth"><strong>${L("정책에게 알리지 않은 것", "Hidden from the policies")}</strong><dl id="truth"></dl></div>
   </aside>
  </div>
  <section id="timelinePanel" class="panel">
   <div class="row player">
    <div class="row transport">${tool("start", "skip-back", L("처음", "Start"), "ghost")}${tool("prev", "step-back", L("0.1초 전", "Previous step"), "ghost")}${tool("play", "play", L("재생", "Play"), "primary")}${tool("next", "step-forward", L("0.1초 후", "Next step"), "ghost")}${tool("end", "skip-forward", L("끝", "End"), "ghost")}
     <output id="clock"></output>
     <select id="speed" aria-label="${L("재생 속도", "Playback speed")}"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></div>
    <div class="row pathControls"><div class="chips" id="looks" role="group" aria-label="${L("보는 방법", "View")}" hidden>${task.looks
      .map(([key, text]) => `<button data-look="${key}">${text}</button>`)
      .join("")}</div><label>${L("숨은 조건", "Hidden case")}<select id="case"></select></label></div>
   </div>
   <div id="chart" tabindex="0" role="slider" aria-label="${L("시각", "Time")}" aria-valuemin="0"></div>
   <div id="tip" hidden></div>
  </section>
  <section class="panel" id="talk" hidden></section>
  <section class="panel" id="matrix"></section>
  <p class="note" id="scope"></p>
 </main>
 ${footer()}`;
}

function drawMatrix() {
  const cs = order(),
    names = listed();
  // Where every group of cases begins, how many it has and what is asked there.
  const groups = task
    .groups(board)
    .map(([has, text]) => [cs.map((c) => has(board.cases[c])), text])
    .map(([hits, text]) => [hits.indexOf(true), hits.filter(Boolean).length, text])
    .filter(([, n]) => n);
  const sep = (i) => (groups.some(([start]) => i && i === start) ? " group" : "");
  const [about, value] = task.column;
  // With many patients these columns stay in view at the right side of the table.
  const totals = board.standings ? 4 : 3;
  const total = (i) => `total r${totals - 1 - i}${i ? "" : " group"}`;
  const signs = Object.entries(outcomes);
  if (board.episodes.some((e) => e.corrected))
    signs.push(["late", L("뒤에 고친 판정", "Corrected later")]);
  $("matrix").innerHTML = `
  <div class="matrixHead row"><h2>${L("정책과 숨은 조건", "Policies and hidden cases")}</h2>
   <div class="legend row">${signs
     .map(([key, text]) => `<span class="sign ${key}">${glyph[key]}</span><span>${text}</span>`)
     .join("")}</div></div>
  <div class="tableWrap" tabindex="0" role="region" aria-label="${L("정책과 숨은 조건", "Policies and hidden cases")}"><table>
   <thead>
    <tr><td></td>${groups.map(([start, n, text]) => `<th class="${start ? "group" : ""}" colspan="${n}">${text}</th>`).join("")}<th class="total r0 group" colspan="${totals}">${L("결과", "Outcome")}</th><th class="group" colspan="${rules().length}">${L("지시를 어긴 횟수 / 해당한 횟수", "Instructions broken / applied")}</th></tr>
    <tr class="sub"><th>${about}</th>${cs.map((c, i) => `<th class="cell${sep(i)}">${value(board.cases[c])}</th>`).join("")}${Object.entries(
      outcomes,
    )
      .map(([key, t], i) => `<th class="${total(i)}">${t}</th>`)
      .join("")}${board.standings ? `<th class="${total(3)}">${L("점수", "Score")}</th>` : ""}${rules()
      .map(([key, r], i) => `<th class="ruleName ${i ? "" : "group"}">${r[0]}</th>`)
      .join("")}</tr>
   </thead>
   <tbody>${names
     .map((p) => {
       const t = board.policies[p];
       const r = place(p);
       const sums = [t.success, t.harm, (r?.met ?? t.episodes) - t.success - t.harm];
       if (r) sums.push(fmt(r.score, 2));
       return `<tr data-row="${p}"><th scope="row">${r ? `<b>${r.rank ?? "–"}</b> ` : ""}${named(p)}</th>${cs
         .map((c, i) => {
           const e = line(c, p);
           if (!e) {
             const left = board.lost?.[p]?.includes(c);
             const why = L("도중에 끊김", "Left half way");
             return `<td class="cell${sep(i)}" ${left ? `title="${why}"` : ""}>${left ? "–" : ""}</td>`;
           }
           const o = outcome(e);
           return `<td class="cell${sep(i)}"><button class="sign ${o} ${e.corrected ? "late" : ""}" data-cell="${c}/${p}" ${e.here ? "" : "data-away"}>${glyph[o]}</button></td>`;
         })
         .join("")}${sums.map((v, i) => `<td class="${total(i)}">${v}</td>`).join("")}${rules()
         .map(([r], i) => {
           const x = t.directives[r];
           return `<td class="${i ? "" : "group"} ${x.applied ? "" : "none"}">${x.applied ? `${x.broken} <small>/ ${x.applied}</small>` : "–"}</td>`;
         })
         .join("")}</tr>`;
     })
     .join("")}</tbody></table></div>`;
  all("[data-cell]").forEach((el) => {
    const [c, p] = el.dataset.cell.split("/"),
      e = line(c, p);
    const label = [
      named(p),
      outcomes[outcome(e)],
      task.verdict(e),
      `${fmt(e.time_s, 1)} s`,
      corrected(e),
    ]
      .filter(Boolean)
      .join(" · ");
    el.title =
      label +
      (e.here ? "" : L("\n이 컴퓨터에 영상 기록이 없습니다.", "\nNo recording on this computer."));
    el.setAttribute("aria-label", label);
    // The first choice replaces A. With Shift or Alt it replaces B.
    el.onclick = safe((event) => choose(c, event.shiftKey || event.altKey ? { b: p } : { a: p }));
  });
}

function mark() {
  all("[data-cell]").forEach((el) => {
    const [c, p] = el.dataset.cell.split("/");
    el.classList.toggle("isA", c === chosen.case && p === chosen.a);
    el.classList.toggle("isB", c === chosen.case && p === chosen.b);
  });
}

async function episode(c, p) {
  const key = c + "/" + p;
  if (!episodes.has(key)) {
    const e = await api("evaluation-episode", { case: c, policy: p });
    e.end = e.series.time_s.at(-1);
    episodes.set(key, e);
  }
  return episodes.get(key);
}

async function choose(c, picks = {}, at = null) {
  stop();
  Object.assign(chosen, picks, { case: c });
  if (chosen.b === chosen.a) chosen.b = null;
  const token = ++sequence;
  const load = (p) => (p && line(c, p)?.here ? episode(c, p) : null);
  const [a, b] = await Promise.all([load(chosen.a), load(chosen.b)]);
  if (token !== sequence) return;
  shown.a = a;
  shown.b = b;
  pictures.clear();
  for (const x of ["a", "b"]) {
    const e = chosen[x] && line(c, chosen[x]);
    $("policy-" + x).innerHTML = options(
      [
        ...(x === "b" ? [["", L("비교 안 함", "No comparison")]] : []),
        ...listed()
          .filter((p) => line(c, p))
          .map((p) => [p, named(p)]),
      ],
      chosen[x] || "",
    );
    $("eye-" + x).classList.toggle("vacant", !shown[x]);
    $("verdict-" + x).className = "verdict " + (e ? outcome(e) : "");
    $("verdict-" + x).innerHTML = e
      ? `<span class="sign ${outcome(e)}">${glyph[outcome(e)]}</span><span>${html(task.verdict(e))}<small>${html(corrected(e))}</small></span>`
      : "";
    $("blank-" + x).textContent = !e
      ? listed().some((policy) => line(c, policy))
        ? L("비교할 정책을 고르세요.", "Choose a policy to compare.")
        : L(
            "이 환자로 끝낸 기록이 없습니다. 표에서 기록이 있는 환자를 고르세요.",
            "No run for this patient. Choose a patient with a result in Table.",
          )
      : shown[x]?.frames
        ? ""
        : task.missing;
    $("image-" + x).hidden = !shown[x]?.frames;
  }
  if (task.scene) await stage(token);
  if (token !== sequence) return;
  $("case").value = c;
  drawLooks();
  drawTalk();
  $("truth").innerHTML = task
    .truth(board.cases[c], board.plan)
    .map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`)
    .join("");
  mark();
  drawChart();
  const last = Math.max(0, ...sides().map((e) => e.series.time_s.length - 1));
  k = Math.min(last, at == null ? k : at === "parting" ? task.parting(a, b, line(c, chosen.a)) : at);
  await display(k, token);
}

/** Some tasks draw the moment themselves, from what the computation left behind. */
async function stage(token) {
  await Promise.all(
    ["a", "b"].map(async (side) => {
      const e = shown[side],
        canvas = $("scene-" + side);
      if (e?.frames) {
        e.drawn ??= task.scene().then((kit) => kit.read(`/evaluation/${e.case}/${e.policy}/film`));
        try {
          const film = await e.drawn;
          scenes[side] ??= (await task.scene()).open(canvas, task.parts);
          const scene = await scenes[side];
          if (token === sequence && scene.film !== film) scene.load(film);
        } catch (error) {
          scenes[side] = null; // the picture of the policy is still there
          warn(error);
        }
      }
      canvas.hidden = !e?.frames || !scenes[side];
    }),
  );
  // A film takes up some room. Only those on the page are kept.
  for (const e of episodes.values()) if (!sides().includes(e)) delete e.drawn;
}

function drawRules(t) {
  const rows = rules()
    .map(([name, [title, what, side, factor, unit, digits]]) => {
      const limit = board.directives[name].limit * factor;
      const cells = ["a", "b"].map((x) => {
        const e = shown[x];
        if (!e) return `<td></td>`;
        const d = e.directives[name],
          over = t >= e.end - 1e-6;
        const state = !d.applied
          ? "none"
          : d.broken && t >= d.broken_s - 1e-6
            ? "harm"
            : t < d.since_s - 1e-6
              ? "later"
              : over
                ? "good"
                : "now";
        const text = {
          none: L("해당 없음", "Never applied"),
          later: L("아직", "Not yet"),
          now: L("지키는 중", "Kept so far"),
          good: L("지킴", "Kept"),
          harm: L("어김", "Broken"),
        }[state];
        // The measured value, unless something else broke it.
        const why = state === "harm" && task.because?.(name, d.value * factor <= limit);
        const value = !["good", "harm"].includes(state)
          ? ""
          : `<small>${why || fmt(d.value * factor, digits) + " " + unit}</small>`;
        return `<td class="state ${state}">${["good", "harm"].includes(state) ? `<span class="sign ${state}">${glyph[state]}</span>` : ""}<span>${text}</span>${value}</td>`;
      });
      return `<tr><th scope="row"><span>${title}</span><small>${what} ${side} ${+limit.toFixed(2)} ${unit}</small></th>${cells.join("")}</tr>`;
    })
    .join("");
  $("rules").innerHTML = `<table>${rows}</table>`;
}

const width = () => $("chart").clientWidth;
const LANE = 66,
  GAP = 30,
  TOP = 34;
let scale = { left: 0, right: 0, span: 1 };
const x = (t) => scale.left + ((scale.right - scale.left) * t) / scale.span;

function drawChart() {
  const w = width();
  if (!w || !sides().length) return ($("chart").innerHTML = "");
  scale = { left: 4, right: w - 74, span: Math.max(...sides().map((e) => e.end)) };
  const h = TOP + lanes().length * (LANE + GAP) + 18;
  const pick = (e) => (e === shown.a ? "a" : "b");
  let out = "";
  // When the tool of each episode works, and where an instruction was broken.
  sides().forEach((e, row) => {
    const y = 6 + row * 13,
      s = e.series,
      side = pick(e);
    let from = null;
    out += `<path class="rail" d="M${x(0)} ${y + 3}H${x(e.end)}"/>`;
    for (let i = 1; i <= s.time_s.length; ++i) {
      const cuts = i < s.time_s.length && task.busy(s, i);
      if (cuts && from == null) from = s.time_s[i - 1];
      if (!cuts && from != null) {
        out += `<rect class="cutting ${side}" x="${fmt(x(from), 1)}" y="${y}" width="${fmt(Math.max(1, x(s.time_s[i - 1]) - x(from)), 1)}" height="6"/>`;
        from = null;
      }
    }
    for (const [name, d] of Object.entries(e.directives)) {
      if (!d.broken) continue;
      out += `<g class="fault" transform="translate(${fmt(x(d.broken_s), 1)} ${y + 3})"><circle r="6.5"/><path d="M-3-3l6 6M3-3l-6 6"/><title>${fmt(d.broken_s, 1)} s · ${task.known[name][0]} · ${L("어김", "broken")}</title></g>`;
    }
  });
  lanes().forEach((lane, i) => {
    const top = TOP + i * (LANE + GAP) + 18,
      [low, high] = lane.range(sides());
    const y = (v) => top + LANE - (LANE * (Math.min(high, Math.max(low, v)) - low)) / (high - low);
    lane.y = y;
    out += `<text class="laneTitle" x="${scale.left}" y="${top - 7}">${lane.title} <tspan>${lane.unit}</tspan></text>`;
    out += `<path class="base" d="M${scale.left} ${top + LANE}H${scale.right}"/>`;
    if (lane.dark)
      for (const e of sides()) {
        // Veiled stretches, one wash per episode.
        let from = null;
        const s = e.series;
        for (let j = 0; j <= s.time_s.length; ++j) {
          const dark = j < s.time_s.length && s[lane.key][j] < lane.dark;
          if (dark && from == null) from = s.time_s[j];
          if (!dark && from != null) {
            out += `<rect class="veil ${pick(e)}" x="${fmt(x(from), 1)}" y="${y(lane.dark)}" width="${fmt(Math.max(1, x(s.time_s[Math.min(j, s.time_s.length - 1)]) - x(from)), 1)}" height="${y(0) - y(lane.dark)}"/>`;
            from = null;
          }
        }
      }
    if (lane.limit)
      out += `<path class="limit" d="M${scale.left} ${y(lane.limit[0])}H${scale.right}"/><text class="limitName" x="${scale.right + 8}" y="${y(lane.limit[0]) + 4}">${lane.limit[1]}</text>`;
    for (const e of [...sides()].reverse()) {
      const v = e.series[lane.key];
      out += `<polyline class="curve ${pick(e)}" points="${v.map((p, j) => fmt(x(e.series.time_s[j]), 1) + "," + fmt(y(p), 1)).join(" ")}"/>`;
    }
    for (const e of sides()) out += `<circle class="dot ${pick(e)}" data-dot="${pick(e)}-${i}" r="4"/>`;
  });
  const step = scale.span > 60 ? 20 : scale.span > 25 ? 10 : 5;
  for (let t = 0; t <= scale.span; t += step)
    out += `<text class="tick" x="${x(t)}" y="${h - 3}" text-anchor="${t ? "middle" : "start"}">${t}${t ? "" : " s"}</text>`;
  out += `<path id="hover" d="M0 ${TOP - 4}V${h - 16}" hidden/><g id="needleLine"><path d="M0 0V${h - 16}"/><path class="head" d="M-5 0h10v5l-5 5l-5-5z"/></g>`;
  $("chart").innerHTML =
    `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true">${out}</svg>`;
  $("chart").setAttribute("aria-valuemax", fmt(scale.span, 1));
}

const isLit = (side) => look === "lit" && !!shown[side]?.lit;
const canLook = () => sides().some((e) => (task.scene ? e.frames : e.lit));
function drawTalk() {
  const has = ["a", "b"].filter((side) => shown[side]?.orders.length);
  ["a", "b"].forEach((side) => ($("why-" + side).hidden = !has.length));
  $("talk").hidden = !has.length;
  $("talk").innerHTML = has
    .map((side) => {
      const title = L("지시와 이유", "Orders and reasons");
      const rows = shown[side].orders.map((o) => {
        const no = o.refused ? `<small>${L("거절: ", "Refused: ") + html(o.refused)}</small>` : "";
        return `<li><button data-at="${side}/${o.time_s}"><time>${fmt(o.time_s, 1)}</time><span><b>${html(ordered(o.order))}</b>${html(o.why)}${no}</span></button></li>`;
      });
      return `<div><h2><i class="key ${side}"></i>${named(shown[side].policy)} · ${title}</h2><ol>${rows.join("")}</ol></div>`;
    })
    .join("");
  all("[data-at]").forEach((el) => (el.onclick = safe(() => seek(10 * +el.dataset.at.split("/")[1]))));
}

function markTalk(t) {
  const now = {};
  const rows = all("[data-at]").map((el) => [el, ...el.dataset.at.split("/")]);
  rows.forEach(([el, side, at]) => +at <= t + 1e-6 && (now[side] = el));
  rows.forEach(([el, side]) => {
    if (el !== now[side]) return el.removeAttribute("aria-current");
    if (el.hasAttribute("aria-current")) return;
    el.setAttribute("aria-current", "step");
    // Only the list moves, not the page.
    const list = el.closest("ol");
    list.scrollTop += el.getBoundingClientRect().top - list.getBoundingClientRect().top - 60;
  });
}

function drawLooks() {
  $("looks").hidden = !canLook();
  all("[data-look]").forEach((el) => {
    const on = el.dataset.look === look;
    el.classList.toggle("on", on);
    el.setAttribute("aria-pressed", on);
  });
  for (const side of ["a", "b"]) {
    const drawn = !!shown[side]?.frames && look === "cut";
    $("mode-" + side).hidden = !isLit(side) && !drawn;
    $("view-" + side).classList.toggle("swapped", look === "seen" && !!task.scene);
  }
  resizeScenes();
}

const resizeScenes = safe(async () => {
  for (const scene of Object.values(scenes)) (await scene)?.resize();
});

function source(side, i) {
  const e = shown[side];
  if (!e?.frames) return null;
  // Beside a scene that moves smoothly a few pictures a second will do.
  if (playing && task.scene) i -= i % (look === "seen" ? 2 : 5);
  const n = Math.min(i, e.frames - 1),
    kind = isLit(side) ? "lit.jpg" : "jpg",
    key = side + n + kind;
  if (!pictures.has(key)) {
    const image = new Image();
    image.src = `/evaluation/${e.case}/${e.policy}/${String(n).padStart(4, "0")}.${kind}`;
    pictures.set(
      key,
      image.decode().then(() => image),
    );
    pictures.get(key).catch(() => pictures.delete(key));
    if (pictures.size > 90) pictures.delete(pictures.keys().next().value);
  }
  return pictures.get(key);
}

async function display(i, token = sequence) {
  const ready = await Promise.all(["a", "b"].map((side) => source(side, i)));
  const [drawA, drawB] = await Promise.all([scenes.a, scenes.b]);
  if (token !== sequence) return;
  k = i;
  const t = i / 10,
    shows = [],
    how = { playing, rate: +$("speed").value };
  ["a", "b"].forEach((side, n) => {
    const e = shown[side];
    if (!e) {
      ["note-", "read-", "why-"].forEach((id) => ($(id + side).textContent = ""));
      return;
    }
    const s = e.series,
      j = Math.min(i, s.time_s.length - 1);
    if (ready[n]) $("image-" + side).src = ready[n].src;
    if (e.frames) shows.push([drawA, drawB][n]?.show(i, ...task.moment(s, j), how));
    const over = t >= e.end - 1e-6;
    $("eye-" + side).classList.toggle("over", over);
    const [does, why] = words(s.note[Math.min(j + 1, s.note.length - 1)]);
    $("note-" + side).textContent = over
      ? L("끝 · ", "End · ") + task.verdict(e.summary)
      : does || (j ? "" : L("시작", "Start"));
    const reason = over ? e.orders.at(-1)?.why : why;
    $("why-" + side).textContent = reason ? `“${reason}”` : "";
    $("read-" + side).textContent = task.reading(s, j).filter(Boolean).join("   ");
    lanes().forEach((lane, q) => {
      const dot = document.querySelector(`[data-dot="${side}-${q}"]`);
      dot?.setAttribute("cx", x(s.time_s[j]));
      dot?.setAttribute("cy", lane.y(s[lane.key][j]));
    });
  });
  $("needleLine")?.setAttribute("transform", `translate(${x(t)} 0)`);
  $("chart").setAttribute("aria-valuenow", fmt(t, 1));
  $("chart").setAttribute("aria-valuetext", fmt(t, 1) + " s");
  $("clock").innerHTML = `${fmt(t, 1)} <span>/ ${fmt(scale.span, 1)} s</span>`;
  drawRules(t);
  markTalk(t);
  const q = new URLSearchParams({
    ...(board.set === board.sets[0] ? {} : { set: board.set }),
    case: chosen.case,
    a: chosen.a,
    ...(chosen.b ? { b: chosen.b } : {}),
    t: fmt(t, 1),
    ...(canLook() && look !== task.looks[0][0] ? { look } : {}),
  });
  if (!playing) history.replaceState(null, "", "/evaluation?" + q);
  // Some moments are over in milliseconds. A scene may show them slowly, and the clock
  // stands still until it has.
  const slow = playing && shows.filter(Boolean);
  if (slow.length) await Promise.all(slow);
  return !!slow.length;
}

const last = () => Math.round(scale.span * 10);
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
function seek(i) {
  stop();
  return display(Math.max(0, Math.min(Math.round(i), last())));
}
function play() {
  const was = playing;
  stop();
  if (was) return display(k); // with the picture of this very moment
  if (!sides().length) return;
  toggle(true);
  const token = sequence;
  let next = k >= last() ? 0 : k + 1,
    due = next,
    then = performance.now();
  const step = async () => {
    if (token !== sequence) return;
    for (let ahead = 1; ahead <= 12; ++ahead)
      if (next + ahead <= last()) ["a", "b"].forEach((side) => source(side, next + ahead));
    if (await display(next, token)) then = performance.now();
    if (token !== sequence) return;
    if (next >= last()) return seek(last());
    // The rate is a promise about time: skip pictures that arrive late.
    const now = performance.now();
    due = Math.min(due + ((now - then) / 100) * +$("speed").value, next + 6);
    then = now;
    do ++next;
    while (next < last() && next < due);
    timer = setTimeout(safe(step), Math.max(0, ((next - due) * 100) / +$("speed").value));
  };
  safe(step)();
}

function values(i) {
  return lanes().map((lane) => [
    lane,
    ...["a", "b"].map((side) => {
      const s = shown[side]?.series;
      return s && i < s.time_s.length ? fmt(s[lane.key][i], lane.digits) : "–";
    }),
  ]);
}
function hover(event) {
  const box = $("chart").getBoundingClientRect(),
    at = event.clientX - box.left;
  const i = Math.round((10 * scale.span * (at - scale.left)) / (scale.right - scale.left));
  const inside = sides().length && i >= 0 && i <= last();
  $("tip").hidden = !inside;
  $("hover")?.toggleAttribute("hidden", !inside);
  if (!inside) return null;
  $("hover").setAttribute("transform", `translate(${x(i / 10)} 0)`);
  $("tip").innerHTML =
    `<strong>${fmt(i / 10, 1)} s</strong><table>` +
    values(i)
      .map(
        ([lane, a, b]) =>
          `<tr><td><b>${a}</b></td>${shown.b ? `<td><b>${b}</b></td>` : ""}<td>${lane.unit}</td><th>${lane.title}</th></tr>`,
      )
      .join("") +
    `</table>`;
  const panel = $("timelinePanel").getBoundingClientRect();
  const left = event.clientX - panel.left + 14;
  $("tip").style.left = Math.min(left, panel.width - $("tip").offsetWidth - 8) + "px";
  $("tip").style.top = event.clientY - panel.top + 14 + "px";
  return i;
}

function asTable() {
  stop();
  const rows = [];
  for (let i = 0; i <= last(); i += 10) {
    const v = values(i);
    rows.push(
      `<tr><td>${fmt(i / 10, 0)}</td>${v.map(([, a, b]) => `<td>${a}</td>${shown.b ? `<td>${b}</td>` : ""}`).join("")}</tr>`,
    );
  }
  const title = L("1초마다의 값", "Values every second");
  const head = lanes()
    .map((lane) => {
      const b = shown.b ? `<th aria-label="B ${lane.title}">B</th>` : "";
      return `<th>A ${lane.title} (${lane.unit})</th>${b}`;
    })
    .join("");
  modal(
    title + " · " + chosen.case,
    `<div class="tableWrap" tabindex="0" role="region" aria-label="${title}"><table><thead><tr><th>s</th>${head}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`,
    "large",
  );
}

function begin(params) {
  const has = (p) => p && board.policies[p];
  // What the first comparison should show, the most telling mistake first.
  const lead = task.leading.find(has) ?? null;
  const cs = order(),
    own = board.mine.find((p) => !task.names[p]),
    asked = ["a", "b"].map((x) => params.get(x));
  // The two that were asked for, an own policy beside the reference, or the reference itself.
  const pairs = asked.every(has)
    ? cs.map((c) => [c, ...asked])
    : own
      ? cs.map((c) => [c, own, lead])
      : cs.flatMap((c) => task.telling.filter(has).map((b) => [c, lead, b]));
  // Open where they end differently, best where one succeeds and the other does harm.
  const ready = pairs.filter(([c, a]) => line(c, a)?.here);
  const ends = ([c, a, b]) => [a, b].map((p) => line(c, p)?.here && outcome(line(c, p)));
  const [c0, a0, b0] = ready.find((p) => ends(p).join() === "good,harm") ||
    ready.find((p) => ends(p)[1] && ends(p)[0] !== ends(p)[1]) ||
    ready[0] || [cs[0], listed()[0], null];
  const c = board.cases[params.get("case")] ? params.get("case") : c0;
  const a = has(params.get("a")) ? params.get("a") : a0;
  const b = params.has("a") ? (has(params.get("b")) ? params.get("b") : null) : b0;
  const t = params.has("t") ? Math.round(10 * +params.get("t")) || 0 : "parting";
  return choose(c, { a, b }, t);
}

async function start() {
  const query = new URLSearchParams(location.search);
  let error;
  try {
    board = await api("evaluation", query.has("set") ? { set: query.get("set") } : {});
  } catch (reason) {
    error = reason;
  }
  task = taskOf(board?.set);
  look = task.looks[0][0];
  layout();
  bindFrame();
  onLook(drawChart);
  if (error) {
    $("stage").innerHTML =
      `<div class="empty">${icon("chart-column", 38)}<h2>${L("아직 공개된 평가가 없습니다", "No published evaluation yet")}</h2></div>`;
    ["timelinePanel", "matrix", "table", "download"].forEach((id) => ($(id).hidden = true));
    return warn(error);
  }
  const n = Object.keys(board.cases).length;
  $("context").innerHTML =
    `${task.receives}<i></i>${task.special(board.task)}<i></i>${L("정책", "Policies")} ${Object.keys(board.policies).length}<i></i>${L("숨은 조건", "Hidden cases")} ${n}`;
  $("build").textContent = board.task;
  const own = board.sets.filter((s) => taskOf(s) === task);
  const first = [lamina, ligament, cheek]
    .map((x) => [x, board.sets.find((s) => taskOf(s) === x)])
    .filter(([, set]) => set);
  $("tasks").hidden = first.length < 2;
  $("tasks").innerHTML = first
    .map(
      ([x, set]) =>
        `<button data-set="${set}" class="${x === task ? "on" : ""}" aria-pressed="${x === task}">${x.short}</button>`,
    )
    .join("");
  $("sets").hidden = own.length < 2;
  $("sets").innerHTML = own
    .map((s) => {
      return `<button data-set="${s}" class="${s === board.set ? "on" : ""}" aria-pressed="${s === board.set}">${SETS[s]}</button>`;
    })
    .join("");
  all("[data-set]").forEach((el) => (el.onclick = () => location.assign("?set=" + el.dataset.set)));
  $("scope").textContent = L(
    "합성 시편의 공학 시험입니다. 같은 조건을 만난 정책을 비교할 때만 쓰세요. 성공한 횟수는 수술 성공률이 아닙니다.",
    "An engineering test on synthetic specimens. Use it to compare policies that met the same cases. Counts are not surgical success rates.",
  );
  if (board.other.length)
    $("scope").textContent +=
      " " +
      L(
        `다른 판의 코드나 다른 장치에서 계산한 정책: ${board.other.join(", ")}`,
        `Computed with other code or on another device: ${board.other.join(", ")}`,
      );
  $("case").innerHTML = options(order().map((c) => [c, `${c} · ${task.named(board.cases[c])}`]));
  drawMatrix();
  $("case").onchange = safe(() => choose($("case").value));
  for (const side of ["a", "b"])
    $("policy-" + side).onchange = safe(() =>
      choose(chosen.case, { [side]: $("policy-" + side).value || null }),
    );
  if (task.looks.some(([key]) => key === query.get("look"))) look = query.get("look");
  if (task.scene)
    for (const side of ["a", "b"])
      $("image-" + side).onclick = () => document.querySelector(`[data-look]:not(.on)`).click();
  all("[data-look]").forEach(
    (el) =>
      (el.onclick = safe(() => {
        look = el.dataset.look;
        drawLooks();
        return playing ? null : display(k);
      })),
  );
  $("play").onclick = play;
  $("start").onclick = safe(() => seek(0));
  $("end").onclick = safe(() => seek(last()));
  $("prev").onclick = safe(() => seek(k - 1));
  $("next").onclick = safe(() => seek(k + 1));
  $("table").onclick = asTable;
  $("download").onclick = () => file(task.file, board);
  const chart = $("chart");
  let drag = false;
  chart.onpointerdown = safe((event) => {
    const i = hover(event);
    if (i == null) return;
    drag = true;
    chart.setPointerCapture(event.pointerId);
    return seek(i);
  });
  chart.onpointermove = safe((event) => {
    const i = hover(event);
    if (drag && i != null) return seek(i);
  });
  chart.onpointerup = chart.onpointercancel = () => (drag = false);
  chart.onpointerleave = () => {
    $("tip").hidden = true;
    $("hover")?.setAttribute("hidden", "");
  };
  document.addEventListener(
    "keydown",
    safe((event) => {
      if (
        document.querySelector("dialog[open]") ||
        /BUTTON|INPUT|SELECT|TEXTAREA/.test(event.target.tagName) ||
        event.ctrlKey ||
        event.altKey ||
        event.metaKey
      )
        return;
      const move = { ArrowLeft: -1, ArrowRight: 1, PageUp: -50, PageDown: 50 }[event.key];
      if (event.code === "Space") {
        event.preventDefault();
        play();
      } else if (move) {
        event.preventDefault();
        return seek(k + move);
      }
    }),
  );
  document.addEventListener("visibilitychange", () => document.hidden && stop());
  new ResizeObserver(() => {
    drawChart();
    resizeScenes();
    if (sides().length && !playing) safe(display)(k);
  }).observe(chart);
  await begin(query);
}
safe(start)();
