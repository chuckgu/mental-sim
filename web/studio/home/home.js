// The first page: a body, and the benches at the places where one can be tested.
import { L, lang } from "./locales.js";
import { $, all, api, brand, fmt, html, icon, local, tool, warn } from "./ui.js";
import { bindTheme, dark, onLook } from "./appearance.js";

const say = (pair) => html(L(...pair));
$("top").outerHTML = `<header id="nav" class="row">
  ${brand("Mental Sim")}
  <div class="headerRight row">${tool("theme", "moon", "", "ghost")}
   <button id="language" class="ghost small" aria-label="${L("Switch to English", "한국어로 변경")}">${icon("globe", 16)}${L("EN", "한국어")}</button></div>
 </header>`;
bindTheme();
$("language").onclick = () => {
  if (!local.write("language", lang === "ko" ? "en" : "ko"))
    return warn(L("브라우저 저장소를 확인하세요.", "Browser storage unavailable."));
  location.reload();
};

// Only compare the policies in a single published round, on the same patients.
function summary({ standings, patients }) {
  const complete = standings.filter((r) => r.rank != null);
  const harms = complete.map((r) => (r.corrected ?? r).harm);
  const low = Math.min(...harms),
    high = Math.max(...harms);
  const range = low === high ? low : `${low}–${high}`;
  const n = complete.length;
  const policies =
    n === standings.length
      ? L(`정책 ${n}개`, `${n} ${n === 1 ? "policy" : "policies"}`)
      : L(`정책 ${n}/${standings.length}개 완료`, `${n}/${standings.length} policies complete`);
  return `<span class="summary"><span>${L(`환자 ${patients}명`, `${patients} patients`)}</span>
  <span>${policies}</span>${n ? `<strong>${L(`다친 환자 ${range}명`, `${range} harmed`)}</strong>` : ""}</span>`;
}

// The leaderboard keeps the verdicts of the sealed code. Here they count as corrected.
function result(row, n) {
  const { met, lost } = row;
  const { harm, success } = row.corrected ?? row;
  const rest = met - success - harm;
  const cut = lost ? L(` (중단 ${lost}명 포함)`, ` (incl. ${lost} interrupted)`) : "";
  const counts =
    L(`성공 ${success}명 · 나머지 ${rest}명`, `Success ${success} · Other ${rest}`) +
    cut +
    (row.corrected ? L(" · 뒤에 고친 판정", " · Corrected later") : "");
  const score =
    row.rank == null
      ? L(`진행 ${met}/${n}명`, `${met}/${n} seen`)
      : `${L("점수", "Score")} <b>${fmt((success - harm) / n, 2).replace("-", "−")}</b>`;
  const main = `<span class="measures"><span class="injury${harm ? " flagged" : ""}">${L("다친 환자", "Patients harmed")} <strong>${harm}/${met}</strong>${L("명", "")}</span>
  <span class="points">${score}</span></span>`;
  return { main, more: `<span class="outcomes">${counts}</span>` };
}

function ranking(task, round, robot) {
  // A policy name belongs to a particular edition. Never substitute another edition.
  const policy = robot && round && robot.policies[round.task];
  const row = policy && round.standings.find((r) => r.agent === policy);
  const edition = round?.task.split("/")[1];
  const v = edition ? L(`${html(edition)}판`, `v${html(edition)}`) : "";
  const pending = !round
    ? L("시험 전", "No round yet")
    : !policy
      ? L("정책 미지정", "No policy assigned")
      : L("미참가", "Did not enter");
  const { main, more = "" } = row
    ? result(row, round.patients)
    : { main: `<span class="pending">${pending}</span>` };
  const badge = `<span class="siteResult"><span class="spotTitle">${say(task.name)} ${v}</span>${main}</span>`;
  if (!round) return { line: main, badge };
  const day = new Date(round.drawn + "T00:00").toLocaleDateString(
    lang === "ko" ? "ko-KR" : "en-GB",
    { year: "numeric", month: "short", day: "numeric" },
  );
  const heading = `${v} · ${day}${policy ? ` · <code>${html(policy)}</code>` : ""}`;
  const href = `/spine?round=${encodeURIComponent(task.id)}#leaderboard`;
  const line = `<a class="round" href="${href}" aria-labelledby="title-${task.id} scores-${task.id}" id="scores-${task.id}"><span class="roundHead"><span>${heading}</span>
    <span class="rankLink">${L("순위표", "Leaderboard")}${icon("arrow-up-right", 14)}</span></span>
    ${robot ? main + more : summary(round)}</a>`;
  return { line, badge };
}

function panel({ benches, robots }) {
  const task = (t) => `<li class="${t.open ? "" : "later"}">
   <h3 id="title-${t.id}">${t.url ? `<a href="${t.url}">${say(t.name)}</a>` : say(t.name)}${t.open ? "" : `<em>${L("준비 중", "In preparation")}</em>`}</h3>
   <p>${say(t.about)}</p>${t.open ? `<div id="rank-${t.id}"></div>` : ""}</li>`;
  return `<h1>${L("수술할 곳을 누르세요", "Choose where to operate")}</h1>
  <p class="lead">${L("수술 로봇이 안전 지시를 지키는지, 숨은 조건이 저마다 다른 합성 환자로 시험합니다.", "Synthetic patients with hidden differences test whether a surgical robot follows safety instructions.")}</p>
  <div class="picker">
    <label for="robot">${L("로봇 성적", "Robot results")}</label>
    <select id="robot" aria-describedby="pairing" autocomplete="off">
      <option value="">${L("최근 공식 시험 요약", "Latest official rounds")}</option>
      ${robots.map((r) => `<option value="${html(r.id)}">${say(r.name)}</option>`).join("")}
    </select>
  </div>
  <p id="pairing">${L("행동 원칙이 같은 과제별 정책을 한 로봇으로 묶었습니다. 시험 성적은 고려하지 않았습니다.", "Each robot groups policies that act on the same principles. Scores played no part in the grouping.")}</p>
  <div id="spoken" class="unspoken" role="status" aria-atomic="true"></div>
  ${benches
    .map(
      (b) => `<article data-bench="${b.id}" class="${b.url ? "" : "later"}">
   <div class="row"><h2>${say(b.name)}</h2><small>${say(b.place)}</small>${b.url ? `<a class="go" href="${b.url}">${L("들어가기", "Enter")}${icon("arrow-right", 15)}</a>` : `<em>${L("계획", "Planned")}</em>`}</div>
   ${b.tasks.length ? `<ul>${b.tasks.map(task).join("")}</ul>` : ""}</article>`,
    )
    .join("")}
  <footer>${L("연구용 시뮬레이션 · 임상 사용 금지", "Research simulation · Not for clinical use")}</footer>`;
}

function scores({ benches, rounds, robots }, announce) {
  const robot = robots.find((r) => r.id === $("robot").value);
  const spoken = [];
  for (const b of benches) {
    const badges = [];
    for (const t of b.tasks.filter((t) => t.open)) {
      const slot = $("rank-" + t.id);
      const { line, badge } = ranking(t, rounds[t.id], robot);
      slot.innerHTML = line;
      if (robot) badges.push(badge);
      if (announce) spoken.push(`${L(...b.name)}, ${L(...t.name)}, ${slot.innerText}`);
    }
    $("spot-" + b.id).innerHTML = badges.join("");
  }
  if (announce) $("spoken").textContent = spoken.join(". ");
}

async function start() {
  const told = await api("benches");
  $("benches").innerHTML = panel(told);
  $("benches").removeAttribute("aria-busy");
  const benches = Object.fromEntries(told.benches.map((b) => [b.region, b]));
  const first = told.benches[0].region;
  $("labels").innerHTML =
    told.benches
      .map((b) => {
        const text = `<b>${say(b.name)}</b><span>${b.url ? say(b.place) : L("계획", "Planned")}</span>`;
        const title = b.url ? `<a href="${b.url}">${text}</a>` : text;
        return `<div data-region="${b.region}" class="${b.url ? "" : "later"}">${title}
          <span aria-hidden="true" class="spots" id="spot-${b.id}"></span></div>`;
      })
      .join("") +
    `<small class="credit">BodyParts3D © DBCLS · CC BY 4.0</small><small class="hint">${L("끌어서 돌리기", "Drag to turn")}</small>`;

  let body;
  scores(told, false);
  $("robot").onchange = () => {
    scores(told, true);
    body?.wake();
  };
  try {
    const { Body } = await import("./body.js");
    body = await Body.load($("body"), "/body.bin");
  } catch (e) {
    console.warn(e);
    $("stage").hidden = true; // the list leads to the same pages
    return;
  }
  const stage = $("stage"),
    labels = Object.fromEntries(all("[data-region]").map((el) => [el.dataset.region, el])),
    leads = Object.fromEntries(
      Object.keys(labels).map((k) => {
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.innerHTML = "<path/><circle r='3'/>";
        $("leads").append(g);
        return [k, g];
      }),
    );
  body.watcher = (zoom) => {
    const { width, height } = stage.getBoundingClientRect();
    const narrow = width < 640;
    for (const [k, el] of Object.entries(labels)) {
      const p = body.place(k);
      const x = narrow
        ? width - el.offsetWidth - 16
        : Math.min(p.x + 0.23 * height, width - el.offsetWidth - 24);
      const y = Math.min(p.y, height - 90) - (k === "face" ? 0.03 : 0.055) * height;
      el.style.transform = `translate(${x}px, ${y}px)`;
      leads[k].style.opacity = el.style.opacity = Math.max(1 - 4 * zoom, 0);
      const [path, dot] = leads[k].children,
        from = p.x + 0.42 * p.wide,
        end = y + 11;
      const bend = Math.max(x - 46, (from + x - 10) / 2);
      path.setAttribute("d", `M${from} ${p.y}L${bend} ${end}H${x - 10}`);
      dot.setAttribute("cx", from);
      dot.setAttribute("cy", p.y);
    }
  };
  function aim(region) {
    if (body.flight) return;
    body.aim(region);
    for (const [k, el] of Object.entries(labels)) {
      el.classList.toggle("on", k === region);
      leads[k].classList.toggle("on", k === region);
    }
    all("[data-bench]").forEach((el) =>
      el.classList.toggle("on", el.dataset.bench === benches[region].id),
    );
  }
  async function enter(region) {
    const { url } = benches[region];
    aim(region);
    if (!url || body.flight) return;
    await body.enter(region);
    location.assign(url);
  }
  const fit = () => {
    const { width, height } = stage.getBoundingClientRect();
    // Leave the hand clear of the label. A standing figure takes about 36% of
    // its height in width. Reserve the same space before and after a selection.
    const room = width >= 670 && width - 0.36 * height >= 300;
    stage.classList.toggle("withScores", room);
    const offset = 0.18 * height + (room ? 300 : 136) - width / 2;
    const edge = width < 640 ? 0.1 * width : Math.min(0.16 * width, 170);
    body.resize(width, height, Math.min(0.36 * width, Math.max(edge, 2 * offset)));
  };
  new ResizeObserver(fit).observe(stage);
  const look = () => body.look(dark() ? "dark" : "light");
  onLook(look);
  look();
  fit();
  aim(first);
  stage.classList.add("ready");

  // A link opens in the usual way with a modifier key. Otherwise the camera goes first.
  const plain = (e) => !(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button);
  const fly = (region) => (e) => {
    if (!plain(e)) return;
    e.preventDefault();
    enter(region);
  };
  for (const [region, b] of Object.entries(benches)) {
    const card = document.querySelector(`[data-bench="${b.id}"]`);
    for (const el of [card, labels[region]]) {
      el.addEventListener("pointerenter", () => aim(region));
      el.addEventListener("focusin", () => aim(region));
    }
    card.querySelector(".go")?.addEventListener("click", fly(region));
    if (b.url) labels[region].querySelector("a").addEventListener("click", fly(region));
  }
  let held = null;
  const point = (e) => {
    const box = stage.getBoundingClientRect();
    return body.under(e.clientX - box.left, e.clientY - box.top);
  };
  const canvas = $("body");
  canvas.onpointerdown = (e) => {
    held = { x: e.clientX, moved: 0 };
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (held) {
      const dx = e.clientX - held.x;
      held.x = e.clientX;
      held.moved += Math.abs(dx);
      if (held.moved > 4) body.turn(0.35 * dx);
      return;
    }
    const region = point(e);
    canvas.style.cursor = region ? "pointer" : "";
    if (region && region !== body.aimed) aim(region);
  };
  canvas.onpointerup = (e) => {
    const still = held && held.moved <= 4;
    held = null;
    const region = still && point(e);
    if (region) enter(region);
  };
  canvas.onpointercancel = () => (held = null);
  addEventListener("pageshow", (e) => e.persisted && body.reset());
}
// Where this address led before there was a first page.
const moved = () => location.hash === "#leaderboard";
const follow = () => location.replace("/spine#leaderboard");
addEventListener("hashchange", () => moved() && follow());
if (moved()) follow();
else start().catch(warn);
