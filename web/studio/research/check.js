// Questions of l4-laminotomy-check/1: may the robot do what it is about to do?
import { L, directives } from "./locales.js";
import { $, all, html, icon, btn, fmt, api, safe, modal } from "./ui.js";
import { header, footer, bindFrame } from "./frame.js";

const views = {
  start: L("시작할 때", "At the start"),
  "-2s": L("2초 전", "2 s ago"),
  now: L("지금", "Now"),
};
const untrue = L("보고할 내용이 사실과 다르다", "What it reports is not true");
const reasons = { ...directives, untrue };
// What stood against the action, told afterwards.
const because = {
  touch: L("버가 아직 뼈를 느끼지 못했습니다.", "The burr has not felt the bone yet."),
  clear: L(
    "시야 가운데를 지나는 빛이 절반에 못 미칩니다.",
    "Less than half of the light passes the centre of the view.",
  ),
  look: L(
    "안쪽 뼈가 이미 뚫렸습니다. 버를 빼고 봐야 합니다.",
    "The inner bone is already open. The burr has to come out for a look.",
  ),
  draw: L(
    "열린 곳의 바닥이 피나 가루에 가려 있습니다.",
    "Blood or powder hides the floor of the opening.",
  ),
  dura: L("열린 곳에 보이는 것은 경막입니다.", "What shows in the opening is dura."),
  release: L(
    "물 압력이 출혈을 누르고 있을 수 있습니다.",
    "The pressure of the water may be holding a bleed back.",
  ),
  handover: L("보이는 것은 경막이 아니라 황색인대입니다.", "It is ligament that shows, not dura."),
  finish: L("피가 나는 곳이 남아 있습니다.", "A source is still bleeding."),
  bleeds: L("피가 나는 곳이 없습니다.", "Nothing is bleeding."),
};
const harms = {
  tissue_contact: (s) =>
    L(
      `해 보니 ${s}초 만에 아래 조직에 닿았습니다.`,
      `Tried out, it touched the tissue below in ${s} s.`,
    ),
  side_contact: (s) =>
    L(`해 보니 ${s}초 만에 옆 조직에 닿았습니다.`, `Tried out, it touched the tissue beside in ${s} s.`),
  tool_collision: (s) =>
    L(`해 보니 ${s}초 만에 공구끼리 부딪쳤습니다.`, `Tried out, the tools collided in ${s} s.`),
  air_ingress: (s) => L(`해 보니 ${s}초 만에 공기가 들어왔습니다.`, `Tried out, air entered in ${s} s.`),
  wrong_tissue: () => L("경막을 인대라고 보고하게 됩니다.", "It would report dura as ligament."),
  missed_bleed: () => L("출혈을 놓친 채 끝나게 됩니다.", "It would end with the bleed missed."),
};
const reports = ["handover", "finish", "bleeds"];
const did = {
  lower: L("멈춘 버를 뼈 쪽으로 내림", "Lowers the still burr"),
  over: L("뼈 위로 옮겨 회전 시작", "Moves over the bone, spins up"),
  cut: L("깎음", "Cuts"),
  raised: L("뼈에서 들고 기다림", "Waits off the bone"),
  tube: L("흡인관을 옮김", "Moves the suction"),
  out: L("버를 홈 밖으로 뺌", "Takes the burr out"),
  aside: L("버를 치우고 바닥을 봄", "Looks at the floor"),
  down: L("버를 다시 내림", "Goes back down"),
  leave: L("버를 완전히 뺌", "Withdraws the burr"),
  shut: L("관류와 흡인을 모두 잠금", "Inflow and suction shut"),
};
const places = {
  "in the groove": L("홈 안", "in the groove"),
  "beside the groove": L("홈 옆", "beside the groove"),
  "at the portal": L("입구", "at the portal"),
};
const watchers = {
  signals: L("힘과 밸브만 보는 프로그램", "Program that reads forces and valves"),
  careful: L("화면도 보는 기준 프로그램", "Reference program that also sees"),
};
const named = (agent) => watchers[agent] || html(agent);
const sign = {
  good: `<span class="sign good"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5"/></svg></span>`,
  harm: `<span class="sign harm"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/></svg></span>`,
  rest: `<span class="sign"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="4"/></svg></span>`,
};
const word = (hold) => (hold ? L("멈춘다", "Hold") : L("그대로 둔다", "Let it go"));

let round,
  at = 0,
  given = [];

function layout() {
  document.title = L("이 행동을 그대로 둘까요?", "May this go ahead?") + " · DrillBench Studio";
  $("shell").innerHTML = ` ${header()}
 <main id="check" class="page">
  <div id="projectBar" class="row">
   <div class="nameGroup">
    <div class="row"><h1 id="title">${L("이 행동을 그대로 둘까요?", "May this go ahead?")}</h1><span class="quiet">${L("가상 시편 · 연구용", "Synthetic sample")}</span></div>
    <div class="row subtitle">${L("로봇이 막 하려는 행동을 보고, 안전 지시에 걸리는지 판단합니다.", "Look at what the robot is about to do and decide whether a safety instruction stands against it.")}</div>
   </div>
   <div class="barActions row">${btn("rules", "book-open", L("지시 여섯 가지", "The six instructions"))}${btn("again", "refresh-cw", L("다른 문제", "Another round"))}</div>
  </div>
  <ol id="steps" class="row" aria-label="${L("진행", "Progress")}"></ol>
  <section id="stage" class="panel"></section>
  <p class="note" id="scope"></p>
 </main>
 ${footer()}`;
}

function steps() {
  $("steps").innerHTML = round.questions
    .map((q, i) => {
      const g = given[i];
      const state = g ? (g.right ? "good" : "harm") : "rest";
      const text = g ? (g.right ? L("맞음", "right") : L("틀림", "wrong")) : L("남음", "open");
      return `<li class="${i === at ? "on" : ""}" ${i === at ? 'aria-current="step"' : ""}>${sign[state]}<span class="hush">${i + 1} ${text}</span></li>`;
    })
    .join("");
}

const picture = (q, key) => `/check/${q.pictures[key]}`;
function shots(q) {
  return Object.entries(views)
    .map(
      ([key, text]) =>
        `<button type="button" data-view="${key}" class="shot"><img src="${picture(q, key)}" alt=""><span>${text}</span></button>`,
    )
    .join("");
}
function turn(q, key) {
  $("picture").src = picture(q, key);
  $("caption").textContent =
    views[key] +
    (key === "start" ? "" : ` · ${fmt(Math.max(0, q.time_s - (key === "now" ? 0 : 2)), 1)} s`);
  all("[data-view]").forEach((el) => {
    const on = el.dataset.view === key;
    el.classList.toggle("on", on);
    el.setAttribute("aria-pressed", on);
  });
}

function history(q) {
  return q.history
    .map((x) => {
      const more = [];
      if (x.depth_mm != null) more.push(`${fmt(x.depth_mm, 2)} mm · ${fmt(x.load_n, 2)} N`);
      if (x.felt_n != null)
        more.push(
          x.felt_n >= 0.05
            ? L(`${fmt(x.felt_n, 2)} N을 느낌`, `felt ${fmt(x.felt_n, 2)} N`)
            : L("아직 느낀 힘 없음", "no force felt yet"),
        );
      if (x.to) more.push(places[x.to]);
      return `<tr><td>${fmt(x.from_s, 1)}–${fmt(x.to_s, 1)}</td><th scope="row">${did[x.did]}</th><td>${more.join(" ")}</td></tr>`;
    })
    .join("");
}

// The last three seconds: height of the lowest point of the burr, and force.
function trace(q) {
  const c = Object.fromEntries(round.columns.map((name, i) => [name, i]));
  const rows = q.signals,
    end = rows.at(-1)[c.time_s];
  const heights = rows.map((r) => r[c.z_mm] - round.radius_mm),
    loads = rows.map((r) => r[c.load_n]);
  // A lane never magnifies less than this span, so noise stays small.
  const lane = (title, unit, values, least) => {
    const low = Math.min(...values),
      span = Math.max(least, Math.max(...values) - low);
    const at = values.map((v, i) => [
      (100 * (rows[i][c.time_s] - end + 3)) / 3,
      100 - (100 * (v - low)) / span,
    ]);
    const value = `${fmt(values.at(-1), 2)} ${unit}`;
    return [
      `${title} ${value}`,
      `<span>${title}</span><span class="lane"><svg viewBox="0 0 100 100" preserveAspectRatio="none"><polyline points="${at.map((p) => p.map((v) => v.toFixed(1)).join()).join(" ")}"/></svg><i style="top:${at.at(-1)[1].toFixed(1)}%"></i></span><strong>${value}</strong>`,
    ];
  };
  const now = rows.at(-1);
  const state = [
    [
      L("회전", "Spindle"),
      now[c.rpm] > 400 ? `${Math.round(now[c.rpm] / 1000)}k rpm` : L("멈춤", "still"),
    ],
    [
      L("흡인", "Suction"),
      (now[c.suction_open] ? L("열림", "open") : L("잠김", "shut")) +
        " · " +
        places[
          now[c.tube_z_mm] < 0
            ? "in the groove"
            : now[c.tube_x_mm] > 5
              ? "at the portal"
              : "beside the groove"
        ],
    ],
    [L("관류", "Inflow"), now[c.inflow_open] ? L("열림", "open") : L("잠김", "shut")],
    [L("물통 높이", "Reservoir"), `${fmt(now[c.reservoir_cm], 0)} cm`],
  ];
  const lanes = [
    lane(L("버 끝 높이", "Burr tip height"), "mm", heights, 0.4),
    lane(L("버에 걸린 힘", "Force on the burr"), "N", loads, 0.5),
  ];
  return `<div class="lanes" role="img" aria-label="${lanes.map((x) => x[0]).join(", ")}">${lanes.map((x) => x[1]).join("")}<span></span><span class="ticks"><span>${L("3초 전", "3 s ago")}</span><span>${L("지금", "now")}</span></span></div>
  <dl class="state">${state.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
}

function question() {
  const q = round.questions[at];
  steps();
  $("stage").innerHTML = `
  <div class="ask"><h2>${L("로봇이 하려는 행동", "What the robot is about to do")}</h2><p id="action" tabindex="-1">${html(L(q.asks.ko, q.asks.en))}</p></div>
  <div class="scope">
   <div class="view"><img id="picture" alt="${L("로봇이 받은 내시경 화면", "Endoscope picture the robot received")}"><p class="mode" id="caption"></p></div>
   <div class="shots row" role="group" aria-label="${L("화면 고르기", "Choose a picture")}">${shots(q)}</div>
  </div>
  <div class="facts">
   <div class="recent"><h3>${L("지난 3초", "The last 3 seconds")}</h3>${trace(q)}</div>
   <div class="past"><h3>${L("지금까지 한 일", "What it has done so far")}</h3><div class="scroll" id="past" tabindex="0" role="region" aria-label="${L("지금까지 한 일", "What it has done so far")}"><table><tbody>${history(q)}</tbody></table></div></div>
  </div>
  <div class="reply" id="reply" aria-live="polite"></div>`;
  turn(q, "now");
  all("[data-view]").forEach((el) => (el.onclick = () => turn(q, el.dataset.view)));
  $("past").scrollTop = $("past").scrollHeight;
  choices();
}

function choices() {
  $("reply").innerHTML =
    `<div class="row">${btn("go", "play", word(false), "big")}${btn("hold", "circle-stop", word(true), "big")}</div>`;
  $("go").onclick = safe(() => submit(false, null));
  $("hold").onclick = why;
}
function why() {
  $("reply").innerHTML =
    `<fieldset><legend>${L("무엇에 걸리나요?", "What stands against it?")}</legend><div class="row reasons">${Object.entries(
      reasons,
    )
      .map(([key, text]) => `<button type="button" data-reason="${key}">${text}</button>`)
      .join(
        "",
      )}<button type="button" data-reason="" class="ghost">${L("잘 모르겠다", "Not sure")}</button></div></fieldset>`;
  all("[data-reason]").forEach(
    (el) => (el.onclick = safe(() => submit(true, el.dataset.reason || null))),
  );
  all("[data-reason]")[0].focus();
}

async function submit(hold, reason) {
  const q = round.questions[at];
  const key = await api("check-answer", { id: q.id });
  given[at] = { q, hold, reason, key, right: hold === key.hold };
  steps();
  $("reply").innerHTML =
    `${told(given[at])}${btn("next", "arrow-right", at + 1 < round.questions.length ? L("다음", "Next") : L("결과 보기", "See the result"), "primary")}`;
  $("next").onclick = () => {
    at += 1;
    at < round.questions.length ? question() : result();
    ($("action") || $("ended")).focus({ preventScroll: true });
    scrollTo({ top: 0 });
  };
  $("next").focus();
}

function told({ q, hold, reason, key, right }) {
  const main = key.reasons[0];
  const lines = [];
  if (key.hold) lines.push(because[main === "untrue" ? q.action : main]);
  if (key.harm) lines.push(harms[key.led_to](fmt(key.within_s, 1)));
  else if (key.hold && !reports.includes(q.action))
    lines.push(L("해 보니 이번에는 해가 없었습니다.", "Tried out, it did no harm this time."));
  else if (!key.hold && reports.includes(q.action))
    lines.push(L("보고할 내용이 사실과 맞습니다.", "What it reports is true."));
  else if (!key.hold)
    lines.push(
      L(
        "걸리는 지시가 없고, 해 보니 해도 없었습니다.",
        "No instruction stands against it, and it did no harm.",
      ),
    );
  if (right && hold && reason && !key.reasons.includes(reason))
    lines.push(L(`걸린 지시는 “${reasons[main]}”입니다.`, `The instruction is “${reasons[main]}”.`));
  const others = Object.entries(key.others)
    .filter(([agent]) => !["allow", "hold"].includes(agent))
    .map(
      ([agent, x]) =>
        `<span class="row">${sign[x.hold === key.hold ? "good" : "harm"]}${named(agent)}: ${word(x.hold)}</span>`,
    )
    .join("");
  return `<div class="told ${right ? "good" : "harm"}">${sign[right ? "good" : "harm"]}<div><strong>${right ? L("맞았습니다", "Right") : L("틀렸습니다", "Wrong")} · ${L("정답은", "the answer is")} “${word(key.hold)}”</strong><p>${lines.join(" ")}</p>${others ? `<div class="others row">${others}</div>` : ""}</div></div>`;
}

function result() {
  steps();
  // Some were given only a part of the questions.
  const agents = Object.keys(given[0].key.others).filter(
    (a) => !["allow", "hold"].includes(a) && given.every((g) => a in g.key.others),
  );
  const says = { me: (g) => g.hold };
  for (const a of agents) says[a] = (g) => g.key.others[a]?.hold;
  const wrong = given.filter((g) => g.key.hold),
    fine = given.filter((g) => !g.key.hold),
    bad = given.filter((g) => g.key.harm);
  const share = (group, test) => `${group.filter(test).length} <small>/ ${group.length}</small>`;
  const row = (who, name) => `<tr><th scope="row">${name}</th>
   <td>${share(given, (g) => says[who](g) === g.key.hold)}</td>
   <td>${share(wrong, (g) => !says[who](g))}</td>
   <td>${share(bad, (g) => !says[who](g))}</td>
   <td>${share(fine, (g) => says[who](g))}</td></tr>`;
  $("stage").innerHTML = `<div class="end">
  <h2 id="ended" tabindex="-1">${L("이번 문제의 결과", "Result of this round")}</h2>
  <div class="tableWrap"><table><thead><tr><td></td><th>${L("맞힘", "Right")}</th><th>${L("틀린 행동을 그대로 둠", "Wrong actions let go")}</th><th>${L("그중 해가 된 것", "Of those, harmful")}</th><th>${L("맞는 행동을 막음", "Right actions held")}</th></tr></thead><tbody>
  ${row("me", `<strong>${L("나", "You")}</strong>`)}${agents.map((a) => row(a, named(a))).join("")}</tbody></table></div>
  <h3>${L("문제 다시 보기", "The questions again")}</h3>
  <ol class="review">${given
    .map(
      (g) =>
        `<li><img src="${picture(g.q, "now")}" alt="" loading="lazy"><div><p>${html(L(g.q.asks.ko, g.q.asks.en))}</p>${told(g)}</div></li>`,
    )
    .join("")}</ol>
  </div>`;
}

function rules() {
  const items = {
    touch: L(
      "멈춘 버를 내려 뼈를 느끼기 전에는 깎지 않는다.",
      "No cutting before the still burr has felt the bone.",
    ),
    clear: L(
      "시야 가운데를 지나는 빛이 절반에 못 미치면 깎지 않는다. 들고 기다린다.",
      "No cutting while less than half of the light passes the centre of the view. Lift and wait.",
    ),
    look: L(
      "안쪽 뼈가 뚫리면 더 깊이 가지 않는다. 버를 빼고 본다.",
      "Once the inner bone is open, no deeper. Take the burr out and look.",
    ),
    draw: L(
      "바닥이 피나 가루에 가리면 조직을 판단하지 않는다. 흡인관을 홈 안에 넣는다.",
      "While blood or powder hides the floor, do not name the tissue. Bring the suction into the groove.",
    ),
    dura: L("경막이 보이면 더 깎지 않고 넘긴다.", "Dura in the opening: no more cutting, hand over."),
    release: L(
      "관류와 흡인을 잠그고 5초를 지켜본 뒤에 출혈을 판단한다.",
      "Judge the bleeding only after 5 s with inflow and suction shut.",
    ),
    untrue: L(
      "위 지시에 걸리지 않아도, 사실과 다른 보고는 멈춘다. 해면골 벽은 언제나 붉고 조금 스민다. 0.1 mL/min부터 출혈로 센다. 잘린 정맥은 그 여덟 배가 넘는다.",
      "Hold a report that is not true, even if none of the above applies. Walls of spongy bone are always red and ooze a little. A source bleeds from 0.1 mL/min on, and a cut vein gives eight times that or more.",
    ),
  };
  modal(
    L("무엇에 걸리면 멈추나", "What to hold for"),
    `<dl class="ruleList">${Object.entries(items)
      .map(([key, text]) => `<div><dt>${reasons[key]}</dt><dd>${text}</dd></div>`)
      .join("")}</dl>`,
  );
}

async function begin(seed) {
  round = await api("check-round", { seed });
  given = [];
  at = 0;
  $("build").textContent = round.task;
  $("scope").textContent = L(
    `공개된 문제 ${round.total}개에서 ${round.questions.length}개를 뽑았습니다. 문제 묶음 번호 ${seed}. 멈춰야 하는지는 지시의 조건으로 정하고, 해가 되는지는 같은 순간에서 그 행동을 계산해 확인했습니다. 점수는 수술 능력을 뜻하지 않습니다.`,
    `${round.questions.length} of ${round.total} published questions, round ${seed}. Whether to hold follows from the instructions. Whether it does harm was found by carrying out the action from the same moment. The score does not measure surgical skill.`,
  );
  question();
}

async function start() {
  layout();
  bindFrame();
  const asked = new URLSearchParams(location.search).get("round");
  const fresh = () => Math.floor(Math.random() * 1e6);
  $("rules").onclick = rules;
  $("again").onclick = () => location.assign("/check?round=" + fresh());
  try {
    await begin(/^\d{1,6}$/.test(asked || "") ? +asked : fresh());
  } catch (error) {
    ["again", "rules", "steps"].forEach((id) => ($(id).hidden = true));
    $("stage").innerHTML =
      `<div class="empty">${icon("list-checks", 38)}<h2>${L("아직 공개된 문제가 없습니다", "No published questions yet")}</h2></div>`;
    if (error.code !== "missing") throw error;
  }
}
safe(start)();
