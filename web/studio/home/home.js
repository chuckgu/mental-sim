// The first page: a body, and the benches at the places where one can be tested.
import { L, lang, openers } from "./locales.js";
import { $, all, api, brand, fmt, html, icon, local, tool, warn } from "./ui.js";
import { bindTheme, dark, onLook } from "./appearance.js";

const say = (pair) => html(pair[lang === "en" ? 1 : 0]);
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

function ranking(round) {
  const top = round.standings.slice(0, 3);
  const day = new Date(round.drawn + "T00:00").toLocaleDateString(lang === "ko" ? "ko-KR" : "en-GB", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
  return `<div class="round">
   <p>${L(`최근 순위 시험 · 새 환자 ${round.patients}명 · ${day}`, `Latest ranked round · ${round.patients} new patients · ${day}`)}</p>
   <ol>${top.map((r) => `<li><span>${r.rank ?? "–"}</span><b>${openers[r.agent] || html(r.agent)}</b><strong>${fmt(r.score, 2)}</strong></li>`).join("")}</ol>
   <a href="/spine#leaderboard">${L(`정책 ${round.standings.length}개의 순위와 재생`, `Ranks and replays of all ${round.standings.length} policies`)}</a>
  </div>`;
}
function panel({ benches, rounds }) {
  const task = (bench) => (t) =>
    `<li class="${t.open ? "" : "later"}"><h3>${t.url ? `<a href="${t.url}">${say(t.name)}</a>` : say(t.name)}${t.open ? "" : `<em>${L("준비 중", "In preparation")}</em>`}</h3>
   <p>${say(t.about)}</p>${rounds[t.id] ? ranking(rounds[t.id]) : ""}</li>`;
  return `<h1>${L("수술할 곳을 누르세요", "Choose where to operate")}</h1>
  <p class="lead">${L("수술 로봇이 안전 지시를 지키는지, 숨은 조건이 저마다 다른 합성 환자로 시험합니다.", "Synthetic patients with hidden differences test whether a surgical robot keeps its safety instructions.")}</p>
  ${benches
    .map(
      (b) => `<article data-bench="${b.id}" class="${b.url ? "" : "later"}">
   <div class="row"><h2>${say(b.name)}</h2><small>${say(b.place)}</small>${b.url ? `<a class="go" href="${b.url}">${L("들어가기", "Enter")}${icon("arrow-right", 15)}</a>` : `<em>${L("계획", "Planned")}</em>`}</div>
   ${b.tasks.length ? `<ul>${b.tasks.map(task(b)).join("")}</ul>` : ""}</article>`,
    )
    .join("")}
  <footer>${L("연구용 시뮬레이션 · 임상 사용 금지", "Research simulation · Not for clinical use")}</footer>`;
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
        return b.url
          ? `<a data-region="${b.region}" href="${b.url}">${text}</a>`
          : `<div data-region="${b.region}" class="later">${text}</div>`;
      })
      .join("") +
    `<small class="credit">BodyParts3D © DBCLS · CC BY 4.0</small><small class="hint">${L("끌어서 돌리기", "Drag to turn")}</small>`;

  let body;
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
        : Math.min(p.x + 0.19 * height, width - el.offsetWidth - 24);
      const y = Math.min(p.y, height - 90) - (k === "face" ? 0.03 : 0.055) * height;
      el.style.transform = `translate(${x}px, ${y}px)`;
      leads[k].style.opacity = el.style.opacity = Math.max(1 - 4 * zoom, 0);
      const [path, dot] = leads[k].children,
        from = p.x + 0.42 * p.wide,
        end = y + 11;
      path.setAttribute("d", `M${from} ${p.y}L${x - 46} ${end}H${x - 10}`);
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
    body.resize(width, height, width < 640 ? 0 : Math.min(0.16 * width, 170));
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
    if (b.url) labels[region].addEventListener("click", fly(region));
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
