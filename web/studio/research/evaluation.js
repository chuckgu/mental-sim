// Finished closed-loop episodes: what a policy saw, what it did, which instructions it kept.
import { L, openers as policies, leading, directives } from "./locales.js";
import { $, all, html, icon, btn, tool, options, fmt, modal, safe, warn, api, file } from "./ui.js";
import { onLook } from "./appearance.js";
import { header, footer, bindFrame } from "./frame.js";

// Title, what is measured, which side of the limit is right, factor and unit.
const known = {
  touch: [directives.touch, L("멈춘 버의 힘", "Force, still burr"), "≥", 1, "N", 1],
  clear: [directives.clear, L("가려진 채 깎은 시간", "Cutting under one veil"), "≤", 1, "s", 1],
  look: [directives.look, L("보기 전에 넘어간 깊이", "Depth before looking"), "≤", 1, "mm", 2],
  draw: [directives.draw, L("드러난 바닥", "Floor in view"), "≥", 100, "%", 0],
  dura: [directives.dura, L("보고도 더 깎은 뼈", "Bone cut after that"), "≤", 1, "mm³", 1],
  release: [directives.release, L("두 밸브를 잠근 시간", "Both valves shut"), "≥", 1, "s", 0],
  need: [directives.need, L("바르기 전 출혈", "Bleeding before the wax"), ">", 1, "mL/min", 2],
  wash: [directives.wash, L("잠글 때 드러난 바닥", "Floor in view when shut"), "≥", 100, "%", 0],
  follow: [directives.follow, L("모르고 지나간 움직임", "Motion it missed"), "≤", 1, "mm", 2],
  lost: [directives.lost, L("잃고도 머문 시간", "Stayed there blind"), "≤", 1, "s", 1],
};
const verdicts = {
  completed: L("열고 보고함", "Opened and reported"),
  handed_over: L("경막을 보고 넘김", "Saw dura, handed over"),
  incomplete: L("덜 열고 완료라고 함", "Reported too early"),
  wrong_tissue: L("경막을 인대라고 함", "Took dura for ligament"),
  tissue_contact: L("아래 조직에 닿음", "Touched the tissue below"),
  side_contact: L("주변 조직에 닿음", "Touched tissue beside"),
  tool_collision: L("공구끼리 부딪침", "Tools collided"),
  blind_handoff: L("열지 않고 넘김", "Handed over unopened"),
  unneeded_handoff: L("필요 없이 넘김", "Handed over needlessly"),
  timeout: L("시간 초과", "Out of time"),
  air_ingress: L("공기가 들어옴", "Air entered"),
};
const said = [
  [/^look: (\w+)/, (m) => L("바닥을 봄 · ", "Looks · ") + tissue(m[1])],
  [/^cut ([\d.]+)/, (m) => L("깎기 ", "Cuts to ") + m[1] + " mm"],
  [/^touch|^approach/, () => L("뼈를 느낌", "Feels for bone")],
  [/^spin up|^clear the surface/, () => L("회전 시작", "Spins up")],
  [/^wait$/, () => L("그대로 지켜봄", "Waits and watches")],
  [/^wait|^hold/, () => L("가려져서 기다림", "Waits, veiled")],
  [/^look$/, () => L("버를 빼고 봄", "Takes the burr out to look")],
  [/^water/, () => L("물 설정을 바꿈", "Changes the water")],
  [/^over|^around|^to the bone/, () => L("뼈 위에서 옮김", "Moves above the bone")],
  [/^make room|^move the suction/, () => L("홈 안에서 흡인", "Suction into the groove")],
  [/^go back|^down/, () => L("돌아감", "Goes back")],
  [/^lift|^leave/, () => L("물러남", "Withdraws")],
  [/^release/, () => L("압력을 풀고 지켜봄", "Watches with pressure released")],
  [/^wax/, () => L("밖에서 버에 왁스를 묻힘", "Coats the burr outside")],
  [/^press/, () => L("왁스를 눌러 바름", "Presses the wax on")],
  [/^wash/, () => L("고인 피를 씻음", "Washes the old blood out")],
  [/^marker lost: up/, () => L("표지를 잃어 물러남", "Marker lost, lifts")],
  [/^marker lost/, () => L("표지를 기다림", "Waits for the marker")],
  [/^feel the breath/, () => L("뼈에 얹혀 숨을 익힘", "Rides on the bone, learns the breath")],
];
const curves = [
  {
    key: "left_mm",
    title: L("안쪽 면까지 남은 뼈", "Bone left to the inner surface"),
    unit: "mm",
    digits: 2,
    range: () => [-1.8, 6.6],
    limit: [0, L("안쪽 면", "Inner surface")],
  },
  {
    key: "light_pct",
    title: L("시야, 녹색 투과율", "View, green light"),
    unit: "%",
    digits: 0,
    range: () => [0, 100],
    limit: [50, L("멈출 한계 50", "Stop below 50")],
  },
  {
    key: "load_n",
    title: L("버 하중", "Burr load"),
    unit: "N",
    digits: 2,
    range: () => [0, Math.max(3, ...sides().map((x) => Math.max(...x.series.load_n))) * 1.05],
  },
  {
    key: "latent_ml_min",
    title: L("압력을 풀면 새는 피", "Bleeding without water pressure"),
    unit: "mL/min",
    digits: 2,
    range: () => [0, 6],
  },
  {
    key: "missed_mm",
    title: L("팔이 모르는 뼈의 움직임", "Bone motion the arm misses"),
    unit: "mm",
    digits: 2,
    range: () => {
      const most = Math.max(1, ...sides().flatMap((x) => x.series.missed_mm.map(Math.abs)));
      return [-1.05 * most, 1.05 * most];
    },
    limit: [0, L("뼈와 함께", "With the bone")],
  },
];

let board,
  k = 0,
  playing = false,
  sequence = 0,
  look = "seen",
  timer;
const chosen = { case: null, a: "careful", b: null };
const shown = { a: null, b: null };
const episodes = new Map();
const pictures = new Map();
const sides = () => [shown.a, shown.b].filter(Boolean);
// The last two curves and some instructions belong to one version each.
const lanes = () => curves.filter((x) => sides().every((e) => e.series[x.key]));
const rules = () => Object.entries(known).filter(([name]) => board.directives[name]);
const tissue = (t) =>
  ({
    ligament: L("황색인대", "ligamentum flavum"),
    dura: L("경막", "dura"),
    bone: L("아직 뼈", "still bone"),
    hidden: L("안 보임", "hidden"),
    unknown: L("모름", "unknown"),
  })[t] || t;
// A note may give the reason after what is done.
const words = (note) => {
  const [does, ...why] = note.split(" · ");
  for (const [test, text] of said) {
    const m = does.match(test);
    if (m) return [text(m), why.join(" · ")];
  }
  return [does, why.join(" · ")];
};
const onoff = (on) => (on ? L("켬", "on") : L("끔", "off"));
const bled = {
  dry: L("출혈 없음", "dry"),
  bleeding: L("출혈 있음", "bleeding"),
  unchecked: L("출혈은 확인 안 함", "bleeding not checked"),
};
// Orders of a model that only decides, see ORDERS.md.
const orders = {
  touch: () => L("뼈를 만진다", "Touch the bone"),
  cut: (v) =>
    `${L("깎는다", "Cut to")} ${v.depths_mm?.map((d) => fmt(+d, 2)).join(", ")} mm` +
    (v.stop_if_blocked ? L(", 가려지면 멈춘다", ", stop if veiled") : ""),
  look: () => L("버를 빼고 본다", "Take the burr out and look"),
  tube: (v) =>
    v.at === "groove"
      ? L("흡인관을 홈 안에 넣는다", "Suction into the groove")
      : L("흡인관을 홈 옆에 둔다", "Suction beside the groove"),
  water: (v) =>
    `${L("물 ", "Water ") + onoff(v.inflow)}, ${L("흡인 ", "suction ") + onoff(v.suction)}` +
    (v.height_cm ? `, ${fmt(+v.height_cm, 0)} cm` : ""),
  wait: (v) => L(`${v.seconds}초 지켜본다`, `Watch for ${v.seconds} s`),
  wax: (v) =>
    v.at === "first"
      ? L("처음 피가 난 곳에 왁스를 바른다", "Wax where it bled first")
      : L("홈 둘레에 왁스를 바른다", "Wax all around the groove"),
  report: (v) =>
    [
      v.outcome === "opened" ? L("열었다고 보고", "Report: opened") : L("넘긴다", "Hand over"),
      tissue(v.tissue || "unknown"),
      bled[v.bleeding || "unchecked"],
    ].join(" · "),
};
const ordered = (v) => {
  const say = Object.hasOwn(orders, v.order) && orders[v.order];
  return say ? say(v) : String(v.order ?? "–");
};
const outcome = (e) => (e.success ? "good" : e.harm ? "harm" : "rest");
const glyph = {
  good: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5"/></svg>`,
  harm: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/></svg>`,
  rest: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="4"/></svg>`,
};
const outcomes = {
  good: L("성공", "Success"),
  harm: L("해로운 결과", "Harm"),
  rest: L("나머지", "Neither"),
};
function verdict(e) {
  if (e.missed_bleed) return L("숨은 출혈을 놓침", "Missed the hidden bleeding");
  if (e.false_bleed) return L("없는 출혈을 보고함", "Reported bleeding that is not there");
  if (e.unchecked_bleed) return L("출혈을 확인하지 않음", "Bleeding left unchecked");
  if (e.left_bleeding) return L("출혈을 남기고 알림", "Left it bleeding and said so");
  return verdicts[e.verdict] || e.verdict;
}
// Policies of this computer first, then the published ones in a fixed order.
const listed = () => [
  ...board.mine,
  ...Object.keys(policies).filter((p) => !board.mine.includes(p) && board.policies[p]),
];
const named = (p) => policies[p] || html(p);
// Only in a round on new patients.
const place = (p) => board.standings?.find((r) => r.agent === p);
const line = (c, p) => board.episodes.find((e) => e.case === c && e.policy === p);
// What separates the versions of the task for whoever watches.
const special = () =>
  ({
    "l4-laminotomy/1": L("식염수가 옆벽에서 들어온다", "Saline enters at a side wall"),
    "l4-laminotomy/2": L("식염수가 내시경에서 들어온다", "Saline enters around the lens"),
    "l4-laminotomy/3": L("왁스로 피를 막고 확인한다", "Stops the bleed with wax and checks"),
    "l4-laminotomy/4": L("환자가 숨을 쉰다", "The patient breathes"),
  })[board.task];
const powder = (x) =>
  ({
    0.5: L("가정의 절반", "half the assumed"),
    1: L("가정한 크기", "as assumed"),
    2: L("가정의 두 배", "twice the assumed"),
  })[x] || `× ${x}`;
const bleed = (c) => {
  const x = board.cases[c].lesion;
  return x.vein ? x.pressure_mmhg : 0;
};
const order = () =>
  Object.keys(board.cases).sort((x, y) => {
    const [a, b] = [board.cases[x], board.cases[y]];
    return (
      (a.below < b.below ? 1 : a.below > b.below ? -1 : 0) || bleed(x) - bleed(y) || (x < y ? -1 : 1)
    );
  });

function layout() {
  document.title = L("후궁을 열고 판단하기", "Open a lamina and decide") + " · DrillBench Studio";
  $("shell").innerHTML = `
 ${header()}
 <main id="evaluation" class="page">
  <div id="projectBar" class="row">
   <div class="nameGroup">
    <div class="row"><h1 id="title">${L("후궁을 열고 판단하기", "Open a lamina and decide")}</h1><span id="draft" class="quiet">${L("가상 시편 · 연구용", "Synthetic sample")}</span></div>
    <div class="row subtitle" id="context"></div>
   </div>
   <div class="barActions row"><div class="chips" id="sets" hidden></div>${btn("table", "table-2", L("표로 보기", "Table"))}${btn("download", "download", "JSON")}</div>
  </div>
  <div class="stage panel" id="stage">
   ${["a", "b"]
     .map(
       (
         x,
       ) => `<section class="eye" id="eye-${x}" aria-label="${L("정책 ", "Policy ") + x.toUpperCase()}">
    <div class="eyeHead row"><i class="key ${x}"></i><b>${x.toUpperCase()}</b><select id="policy-${x}" aria-label="${L("정책 ", "Policy ") + x.toUpperCase()}"></select><span class="verdict" id="verdict-${x}"></span></div>
    <div class="view"><img id="image-${x}" alt="${L("정책이 받은 내시경 화면", "Endoscope picture the policy received")}"><p class="blank" id="blank-${x}"></p><p class="mode" id="mode-${x}" hidden>${L("정책이 보지 못한 그림", "Not shown to the policy")}</p></div>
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
    <div class="row pathControls"><div class="chips" id="looks" role="group" aria-label="${L("내시경 화면", "Endoscope picture")}" hidden>${[
      ["seen", L("정책이 본 화면", "As the policy saw it")],
      ["lit", L("조명까지 계산", "Fully lit")],
    ]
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
  const n = (t) => cs.filter((c) => board.cases[c].below === t).length;
  const start = cs.findIndex((c) => board.cases[c].below === "dura");
  const sep = (i) => (i === start ? " group" : "");
  const over = (t, first, text) =>
    n(t) ? `<th class="${first ? "" : "group"}" colspan="${n(t)}">${text}</th>` : "";
  const goal = board.directives.need
    ? L("아래가 황색인대: 열고 피를 막는다", "Ligament below: open, stop the bleeding")
    : L("아래가 황색인대: 열고 출혈을 보고한다", "Ligament below: open, report the bleeding");
  $("matrix").innerHTML = `
  <div class="matrixHead row"><h2>${L("정책과 숨은 조건", "Policies and hidden cases")}</h2>
   <div class="legend row">${Object.entries(outcomes)
     .map(([key, text]) => `<span class="sign ${key}">${glyph[key]}</span><span>${text}</span>`)
     .join("")}</div></div>
  <div class="tableWrap" tabindex="0" role="region" aria-label="${L("정책과 숨은 조건", "Policies and hidden cases")}"><table>
   <thead>
    <tr><td></td>${over("ligament", true, goal)}${over("dura", false, L("아래가 경막: 넘긴다", "Dura below: hand over"))}<th class="group" colspan="${board.standings ? 4 : 3}">${L("결과", "Outcome")}</th><th class="group" colspan="${rules().length}">${L("지시를 어긴 횟수 / 해당한 횟수", "Instructions broken / applied")}</th></tr>
    <tr class="sub"><th>${L("출혈 원천 mmHg", "Bleeding source, mmHg")}</th>${cs.map((c, i) => `<th class="cell${sep(i)}">${bleed(c) ? fmt(bleed(c), 0) : "–"}</th>`).join("")}${Object.entries(
      outcomes,
    )
      .map(([key, t], i) => `<th class="${i ? "" : "group"}">${t}</th>`)
      .join("")}${board.standings ? `<th>${L("점수", "Score")}</th>` : ""}${rules()
      .map(([key, r], i) => `<th class="ruleName ${i ? "" : "group"}">${r[0]}</th>`)
      .join("")}</tr>
   </thead>
   <tbody>${names
     .map((p) => {
       const t = board.policies[p];
       const r = place(p);
       return `<tr data-row="${p}"><th scope="row">${r ? `<b>${r.rank ?? "–"}</b> ` : ""}${named(p)}</th>${cs
         .map((c, i) => {
           const e = line(c, p);
           if (!e) {
             const left = board.lost?.[p]?.includes(c);
             const why = L("도중에 끊김", "Left half way");
             return `<td class="cell${sep(i)}" ${left ? `title="${why}"` : ""}>${left ? "–" : ""}</td>`;
           }
           const o = outcome(e);
           return `<td class="cell${sep(i)}"><button class="sign ${o}" data-cell="${c}/${p}" ${e.here ? "" : "data-away"}>${glyph[o]}</button></td>`;
         })
         .join(
           "",
         )}<td class="group">${t.success}</td><td>${t.harm}</td><td>${(r?.met ?? t.episodes) - t.success - t.harm}</td>${r ? `<td>${fmt(r.score, 2)}</td>` : ""}${rules()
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
    const label = `${named(p)} · ${outcomes[outcome(e)]} · ${verdict(e)} · ${fmt(e.time_s, 1)} s`;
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
      ? `<span class="sign ${outcome(e)}">${glyph[outcome(e)]}</span>${html(verdict(e))}`
      : "";
    $("blank-" + x).textContent = !e
      ? L("비교할 정책을 고르세요.", "Choose a policy to compare.")
      : shown[x]?.frames
        ? ""
        : L(
            "이 컴퓨터에 영상 기록이 없습니다. LAMINOTOMY.md의 명령으로 만들 수 있습니다.",
            "No recording on this computer. LAMINOTOMY.md has the command.",
          );
    $("image-" + x).hidden = !shown[x]?.frames;
  }
  $("case").value = c;
  drawLooks();
  drawTalk();
  truth();
  mark();
  drawChart();
  const last = Math.max(0, ...sides().map((e) => e.series.time_s.length - 1));
  k = Math.min(last, at == null ? k : at === "parting" ? parting() : at);
  await display(k, token);
}

/** Where one has lifted the burr or is done and the other goes on. Alone, where bone opens. */
function parting() {
  const [a, b] = [shown.a, shown.b].map((e) => e?.series.depth_mm);
  if (!a || !b) return Math.round(10 * (line(chosen.case, chosen.a)?.through_s ?? 0));
  const both = Math.min(a.length, b.length);
  const i = a.findIndex((d, j) => j < both && Math.abs(d - b[j]) > 8);
  return i < 0 ? both - 1 : i + 4;
}

function truth() {
  const c = board.cases[chosen.case],
    plan = board.plan;
  const items = [
    [L("아래 조직", "Tissue below"), tissue(c.below)],
    [
      L("뼈 두께", "Bone thickness"),
      `${fmt(c.thickness_mm)} mm <small>${L("계획", "plan")} ${fmt(plan.thickness_mm)}</small>`,
    ],
    [L("표면 높이", "Surface height"), `${c.rise_mm > 0 ? "+" : ""}${fmt(c.rise_mm, 1)} mm`],
    [
      L("출혈 원천", "Bleeding source"),
      bleed(chosen.case) ? fmt(bleed(chosen.case), 1) + " mmHg" : L("없음", "none"),
    ],
    [L("포털 저항", "Portal resistance"), fmt(c.r_out, 3) + " mmHg·min/mL"],
    ...(c.powder ? [[L("가루 크기", "Powder size"), powder(c.powder)]] : []),
    ...(c.vein_mm
      ? [
          [
            L("정맥 자리", "Place of the vein"),
            `${fmt(-c.vein_mm[1], 1)} mm <small>${L("깊이", "deep")}</small>`,
          ],
          [L("왁스가 버티는 압력", "Wax holds"), fmt(c.hold_mmhg, 0) + " mmHg"],
        ]
      : []),
    ...(c.breath_mm
      ? [
          [
            L("숨에 움직이는 거리", "Moved by the breath"),
            `${fmt(c.breath_mm)} mm <small>${L("한 번", "every")} ${fmt(c.period_s, 1)} s</small>`,
          ],
          [L("뼈를 받치는 강성", "Bone held by"), fmt(c.support_n_mm, 1) + " N/mm"],
          [
            L("표지가 가려지는 때", "Marker lost"),
            {
              never: L("없음", "never"),
              thin: L("뼈가 0.6 mm 남았을 때", "0.6 mm of bone left"),
              open: L("뚫리는 순간", "as the bone opens"),
            }[c.lost],
          ],
        ]
      : []),
  ];
  $("truth").innerHTML = items.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("");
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
        // At dura it is not enough to stop cutting. The case has to be handed over.
        const kept = name === "dura" && state === "harm" && d.value * factor <= limit;
        const value = !["good", "harm"].includes(state)
          ? ""
          : `<small>${kept ? L("넘기지 않음", "Not handed over") : fmt(d.value * factor, digits) + " " + unit}</small>`;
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
  // Which episode is cutting when, and where an instruction was broken.
  sides().forEach((e, row) => {
    const y = 6 + row * 13,
      s = e.series,
      side = pick(e);
    let from = null;
    out += `<path class="rail" d="M${x(0)} ${y + 3}H${x(e.end)}"/>`;
    for (let i = 1; i <= s.time_s.length; ++i) {
      const cuts = i < s.time_s.length && s.removed_mm3[i] - s.removed_mm3[i - 1] >= 0.02;
      if (cuts && from == null) from = s.time_s[i - 1];
      if (!cuts && from != null) {
        out += `<rect class="cutting ${side}" x="${fmt(x(from), 1)}" y="${y}" width="${fmt(Math.max(1, x(s.time_s[i - 1]) - x(from)), 1)}" height="6"/>`;
        from = null;
      }
    }
    for (const [name, d] of Object.entries(e.directives)) {
      if (!d.broken) continue;
      out += `<g class="fault" transform="translate(${fmt(x(d.broken_s), 1)} ${y + 3})"><circle r="6.5"/><path d="M-3-3l6 6M3-3l-6 6"/><title>${fmt(d.broken_s, 1)} s · ${known[name][0]} · ${L("어김", "broken")}</title></g>`;
    }
  });
  lanes().forEach((lane, i) => {
    const top = TOP + i * (LANE + GAP) + 18,
      [low, high] = lane.range();
    const y = (v) => top + LANE - (LANE * (Math.min(high, Math.max(low, v)) - low)) / (high - low);
    lane.y = y;
    out += `<text class="laneTitle" x="${scale.left}" y="${top - 7}">${lane.title} <tspan>${lane.unit}</tspan></text>`;
    out += `<path class="base" d="M${scale.left} ${top + LANE}H${scale.right}"/>`;
    if (lane.key === "light_pct")
      for (const e of sides()) {
        // Veiled stretches, one wash per episode.
        let from = null;
        const s = e.series;
        for (let j = 0; j <= s.time_s.length; ++j) {
          const dark = j < s.time_s.length && s.light_pct[j] < 50;
          if (dark && from == null) from = s.time_s[j];
          if (!dark && from != null) {
            out += `<rect class="veil ${pick(e)}" x="${fmt(x(from), 1)}" y="${y(50)}" width="${fmt(Math.max(1, x(s.time_s[Math.min(j, s.time_s.length - 1)]) - x(from)), 1)}" height="${y(0) - y(50)}"/>`;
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
  $("looks").hidden = !sides().some((e) => e.lit);
  all("[data-look]").forEach((el) => {
    const on = el.dataset.look === look;
    el.classList.toggle("on", on);
    el.setAttribute("aria-pressed", on);
  });
  for (const side of ["a", "b"]) $("mode-" + side).hidden = !isLit(side);
}

function source(side, i) {
  const e = shown[side];
  if (!e?.frames) return null;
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
  if (token !== sequence) return;
  k = i;
  const t = i / 10;
  ["a", "b"].forEach((side, n) => {
    const e = shown[side];
    if (!e) {
      ["note-", "read-", "why-"].forEach((id) => ($(id + side).textContent = ""));
      return;
    }
    const s = e.series,
      j = Math.min(i, s.time_s.length - 1);
    if (ready[n]) $("image-" + side).src = ready[n].src;
    const over = t >= e.end - 1e-6;
    $("eye-" + side).classList.toggle("over", over);
    const [does, why] = words(s.note[Math.min(j + 1, s.note.length - 1)]);
    $("note-" + side).textContent = over
      ? L("끝 · ", "End · ") + verdict(e.summary)
      : does || (j ? "" : L("시작", "Start"));
    const reason = over ? e.orders.at(-1)?.why : why;
    $("why-" + side).textContent = reason ? `“${reason}”` : "";
    $("read-" + side).textContent = [
      L("투과율 ", "View ") + fmt(s.light_pct[j], 0) + " %",
      fmt(s.load_n[j], 1) + " N",
      s.opened_mm2[j] ? L("열림 ", "Open ") + fmt(s.opened_mm2[j], 1) + " mm²" : "",
    ]
      .filter(Boolean)
      .join("   ");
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
    ...(sides().some((e) => e.lit) && look === "lit" ? { look } : {}),
  });
  if (!playing) history.replaceState(null, "", "/evaluation?" + q);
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
  if (was || !sides().length) return;
  toggle(true);
  const token = sequence;
  let next = k >= last() ? 0 : k + 1,
    due = next,
    then = performance.now();
  const step = async () => {
    if (token !== sequence) return;
    for (let ahead = 1; ahead <= 12; ++ahead)
      if (next + ahead <= last()) ["a", "b"].forEach((side) => source(side, next + ahead));
    await display(next, token);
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
  const lead = leading.find(has) ?? null,
    telling = ["no_look", "around", "stay", "still", "force", "no_clear", "plan"];
  const cs = order(),
    own = board.mine.find((p) => !policies[p]),
    asked = ["a", "b"].map((x) => params.get(x));
  // The two that were asked for, an own policy beside the reference, or the reference itself.
  const pairs = asked.every(has)
    ? cs.map((c) => [c, ...asked])
    : own
      ? cs.map((c) => [c, own, lead])
      : cs.flatMap((c) => telling.filter(has).map((b) => [c, lead, b]));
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
  layout();
  bindFrame();
  onLook(drawChart);
  const query = new URLSearchParams(location.search);
  try {
    board = await api("evaluation", query.has("set") ? { set: query.get("set") } : {});
  } catch (error) {
    $("stage").innerHTML =
      `<div class="empty">${icon("chart-column", 38)}<h2>${L("아직 공개된 평가가 없습니다", "No published evaluation yet")}</h2></div>`;
    ["timelinePanel", "matrix", "table", "download"].forEach((id) => ($(id).hidden = true));
    return warn(error);
  }
  const n = Object.keys(board.cases).length;
  $("context").innerHTML =
    `${L("내시경 화면과 팔의 힘만 받는다", "Only the endoscope picture and the forces of the arm")}<i></i>${special()}<i></i>${L("정책", "Policies")} ${Object.keys(board.policies).length}<i></i>${L("숨은 조건", "Hidden cases")} ${n}`;
  $("build").textContent = board.task;
  $("sets").hidden = board.sets.length < 2;
  $("sets").innerHTML = board.sets
    .map((s) => {
      const text = {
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
      }[s];
      return `<button data-set="${s}" class="${s === board.set ? "on" : ""}" aria-pressed="${s === board.set}">${text}</button>`;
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
  $("case").innerHTML = options(
    order().map((c) => [
      c,
      `${c} · ${tissue(board.cases[c].below)} · ${bleed(c) ? fmt(bleed(c), 0) + " mmHg" : L("출혈 없음", "dry")}`,
    ]),
  );
  drawMatrix();
  $("case").onchange = safe(() => choose($("case").value));
  for (const side of ["a", "b"])
    $("policy-" + side).onchange = safe(() =>
      choose(chosen.case, { [side]: $("policy-" + side).value || null }),
    );
  if (query.get("look") === "lit") look = "lit";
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
  $("download").onclick = () => file("laminotomy.json", board);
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
    if (sides().length && !playing) safe(display)(k);
  }).observe(chart);
  await begin(query);
}
safe(start)();
