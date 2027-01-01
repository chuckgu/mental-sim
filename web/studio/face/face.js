// The face: take its layers away, and see what lies how deep under a place.
import { L, lang } from "./locales.js";
import { $, all, brand, fmt, html, icon, local, tool, warn } from "./ui.js";
import { bindTheme } from "./appearance.js";

const pair = (x) => html(lang === "ko" ? x[0] : x[1]);
$("top").outerHTML = `<header id="nav" class="row">
  ${brand(L("얼굴", "Face"), "Mental Sim")}
  <div class="headerRight row">${tool("theme", "moon", "", "ghost")}
   <button id="language" class="ghost small" aria-label="${L("Switch to English", "한국어로 변경")}">${icon("globe", 16)}${L("EN", "한국어")}</button></div>
 </header>`;
bindTheme();
document.title = L("Mental Sim · 얼굴", "Mental Sim · Face");
$("language").onclick = () => {
  if (!local.write("language", lang === "ko" ? "en" : "ko"))
    return warn(L("브라우저 저장소를 확인하세요.", "Browser storage unavailable."));
  location.reload();
};

const LAYER = {
  skin: [L("피부", "Skin"), L("표피와 진피", "Epidermis and dermis")],
  fat: [L("얕은 지방", "Superficial fat"), L("피부 바로 아래", "Right under the skin")],
  smas: [
    L("얕은근막", "Superficial fascia"),
    L("표정근을 감싸는 막 (SMAS)", "The sheet around the muscles of expression (SMAS)"),
  ],
  muscle: [L("근육", "Muscles"), L("혈관·신경·침샘과 함께", "With vessels, nerves and glands")],
  vessel: [L("혈관과 신경", "Vessels and nerves"), L("동맥, 정맥, 신경", "Arteries, veins, nerves")],
  bone: [L("뼈", "Bone"), L("두개골, 코연골, 눈", "Skull, nasal cartilage, eyes")],
};
const KIND = {
  epidermis: L("표피", "Epidermis"),
  dermis: L("진피", "Dermis"),
  fat: L("얕은 지방", "Superficial fat"),
  smas: L("얕은근막 (SMAS)", "Superficial fascia (SMAS)"),
  loose: L("깊은 지방과 사이 조직", "Deep fat and loose tissue"),
  bone: L("뼈", "Bone"),
  cartilage: L("코연골", "Nasal cartilage"),
  tooth: L("치아", "Tooth"),
  eye: L("안구", "Eyeball"),
  none: L("빈 곳 (입안·눈확)", "Open space (mouth, orbit)"),
};
const title = (s) => (s.body ? (lang === "ko" ? s.body.ko : s.body.name) : KIND[s.kind]);
const cap = (x) => x.charAt(0).toUpperCase() + x.slice(1);

let face, colour, chosen;

function controls({ people, places }) {
  $("choose").innerHTML = `<h1>${L("얼굴 아래를 보세요", "Look beneath the face")}</h1>
  <p class="lead">${L("얼굴을 누르면 그 자리 아래에 무엇이 몇 mm 깊이에 있는지 나옵니다.", "Press a place on the face to see what lies beneath it, and how deep.")}</p>
  <label for="who">${L("사람", "Person")}</label>
  <select id="who">${people.map((p, i) => `<option value="${i}">${pair(p.name)}</option>`).join("")}</select>
  <label for="where">${L("자리", "Place")}</label>
  <select id="where"><option value="" hidden>${L("얼굴에서 고른 자리", "Chosen on the face")}</option>${places.map((p) => `<option value="${p.id}">${pair(p.name)}</option>`).join("")}</select>
  <fieldset><legend>${L("어디까지 걷어낼까요", "Take away down to")}</legend>
  ${Object.entries(LAYER)
    .map(
      ([k, [name, about]]) =>
        `<label class="layer"><input type="radio" name="layer" value="${k}" ${k === "muscle" ? "checked" : ""}><span><b>${name}</b><small>${about}</small></span></label>`,
    )
    .join("")}</fieldset>
  <label class="whole"><input type="checkbox" id="whole"><span>${L("얼굴 양쪽 모두 걷어내기", "Open both sides of the face")}</span></label>
  <p class="note">${L("정해진 한 사람이 아니라 만들어 낸 얼굴입니다. 층 두께는 성인 평균이고, 잰 값이 없는 곳은 가정입니다. 연구용이며 임상에 쓸 수 없습니다.", "These faces are made up and nobody's. Layers have the mean thickness of adults, assumed where nobody measured it. For research, not for clinical use.")}</p>`;
  $("choose").removeAttribute("aria-busy");
}

// The depth in scale, with the names pushed apart where the layers are thin.
function column(stack) {
  const end = stack[stack.length - 1],
    deep = end.from,
    bottom = Math.max(deep * 1.12, deep + 1.2);
  const high = 430,
    left = 46,
    wide = 72,
    gap = 33;
  const y = (mm) => 8 + (mm / bottom) * (high - 16);
  const thin = (s) => s.from === s.to;
  // Loose tissue fills whatever the bodies leave. Its name goes to the widest gap.
  const bodies = stack.filter((s) => s.body).sort((a, b) => a.from - b.from);
  const loose = stack.find((s) => s.kind === "loose");
  let from = loose.from,
    room = [from, from];
  for (const s of [...bodies, { from: loose.to, to: loose.to }]) {
    if (s.from - from > room[1] - room[0]) room = [from, s.from];
    from = Math.max(from, s.to);
  }
  const rows = stack
    .filter((s) => s !== loose || room[1] - room[0] > 0.3)
    .map((s) => ({ s, mid: y(s === loose ? (room[0] + room[1]) / 2 : (s.from + s.to) / 2) }));
  rows[rows.length - 1].mid = y((deep + bottom) / 2);
  rows.sort((a, b) => a.mid - b.mid);
  // No name covers the one above it, and the last one stays in the picture.
  let last = 12 - gap;
  for (const r of rows) last = r.at = Math.max(r.mid, last + gap);
  let next = high - 14 + gap;
  for (const r of [...rows].reverse()) next = r.at = Math.min(r.at, next - gap);
  const tall = Math.max(high, 0);
  const step = bottom > 24 ? 10 : bottom > 11 ? 5 : bottom > 5 ? 2 : 1;
  const ticks = [];
  for (let mm = 0; mm < bottom - step / 4; mm += step)
    ticks.push(
      `<line x1="${left - 6}" x2="${left}" y1="${y(mm)}" y2="${y(mm)}"/><text x="${left - 10}" y="${y(mm) + 4}" text-anchor="end">${mm}${mm ? "" : " mm"}</text>`,
    );
  const box = (s) => {
    const inset = s.body ? 9 : 0,
      tone = colour(s.kind === "none" ? "loose" : s.kind);
    return thin(s) && s !== end
      ? `<rect x="${left}" y="${y(s.from) - 1.5}" width="${wide}" height="3" fill="${tone}" stroke="#0005" stroke-width="0.6"/>`
      : `<rect x="${left + inset}" y="${y(s.from)}" width="${wide - 2 * inset}" height="${Math.max((s === end ? y(bottom) : y(s.to)) - y(s.from), 1.5)}" fill="${tone}"/>`;
  };
  const size = (s) =>
    s.kind === "epidermis"
      ? L(`두께 ${fmt(s.to, 2)} mm`, `${fmt(s.to, 2)} mm thick`)
      : thin(s)
        ? L(`${fmt(s.from, 1)} mm 깊이`, `${fmt(s.from, 1)} mm deep`)
        : `${fmt(s.from, 1)}–${fmt(s.to, 1)} mm`;
  const order = [...stack.filter((s) => !s.body), ...bodies];
  const name = left + wide;
  return `<svg viewBox="0 0 320 ${tall}" role="img" aria-label="${L("깊이에 따라 놓인 층", "Layers by depth")}: ${html(
    rows.map(({ s }) => `${title(s)} ${size(s)}`).join(", "),
  )}">
  ${order.map(box).join("")}
  <g class="ticks">${ticks.join("")}</g>
  ${rows
    .map(
      ({ s, mid, at }) => `<path class="lead" d="M${name + 2} ${mid}L${name + 13} ${at}H${name + 19}"/>
    <text x="${name + 24}" y="${at - 1}">${html(cap(title(s)))}</text><text class="mm" x="${name + 24}" y="${at + 13}">${size(s)}</text>`,
    )
    .join("")}</svg>`;
}

function tell(place) {
  chosen = place;
  const stack = face.stack(place),
    near = face.beside(place),
    deep = stack[stack.length - 1].from;
  face.mark(place, deep);
  const named = $("where").value && face.data.places.find((p) => p.id === $("where").value);
  $("under").innerHTML = `<h2>${named ? pair(named.name) : L("고른 자리", "The chosen place")}</h2>
  <p class="sum">${L(`뼈나 다른 단단한 곳까지 ${fmt(deep, 1)} mm`, `${fmt(deep, 1)} mm to bone or another hard part`)}</p>
  ${column(stack)}
  <h3>${L("12 mm 안의 혈관과 신경", "Vessels and nerves within 12 mm")}</h3>
  ${
    near.length
      ? `<table><thead><tr><th scope="col">${L("이름", "Name")}</th><th scope="col">${L("옆으로", "Aside")}</th><th scope="col">${L("깊이", "Depth")}</th></tr></thead><tbody>${near
          .slice(0, 6)
          .map(
            (n) =>
              `<tr><th scope="row"><i style="background:${colour(n.body.group)}"></i>${html(cap(title(n)))}</th><td>${fmt(n.aside, 1)} mm</td><td>${fmt(Math.max(n.deep, 0), 1)} mm</td></tr>`,
          )
          .join("")}</tbody></table>`
      : `<p>${L("없습니다.", "None.")}</p>`
  }`;
}

function bind() {
  const canvas = $("face");
  const size = () => face.resize(canvas.clientWidth, canvas.clientHeight);
  new ResizeObserver(size).observe($("stage"));
  size();
  $("who").onchange = () => {
    face.person(+$("who").value);
    tell(face.at(chosen.corners, chosen.share));
  };
  const named = () => {
    const p = face.data.places.find((x) => x.id === $("where").value);
    const place = face.at(p.corners, p.share);
    face.face(place);
    tell(place);
  };
  $("where").onchange = named;
  const open = () => face.show(document.querySelector("[name=layer]:checked").value, $("whole").checked);
  all("[name=layer]").forEach((el) => (el.onchange = open));
  $("whole").onchange = open;
  canvas.setAttribute(
    "aria-label",
    L(
      "얼굴 모형. 화살표 키로 돌리고 + 와 - 로 가까이 봅니다.",
      "Model of a face. Arrow keys turn it, + and - zoom.",
    ),
  );
  document.querySelector(".hint").textContent = L(
    "끌어서 돌리기 · 눌러서 깊이 보기",
    "Drag to turn · Press to see the depth",
  );
  let from = null,
    far = 0;
  const fingers = new Map();
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    from = [e.clientX, e.clientY];
    far = 0;
  };
  canvas.onpointermove = (e) => {
    const was = fingers.get(e.pointerId);
    if (!was) return;
    const now = [e.clientX, e.clientY];
    if (fingers.size === 2) {
      const other = [...fingers].find(([k]) => k !== e.pointerId)[1];
      const gap = (p) => Math.hypot(p[0] - other[0], p[1] - other[1]);
      face.closer(gap(was) / Math.max(gap(now), 1));
      far = 99;
    } else {
      face.turn((was[0] - now[0]) * 0.32, (now[1] - was[1]) * 0.24);
      far = Math.max(far, Math.hypot(now[0] - from[0], now[1] - from[1]));
    }
    fingers.set(e.pointerId, now);
  };
  canvas.onpointercancel = (e) => fingers.delete(e.pointerId);
  canvas.onpointerup = (e) => {
    fingers.delete(e.pointerId);
    if (far > 5) return;
    const box = canvas.getBoundingClientRect();
    const place = face.pick(e.clientX - box.left, e.clientY - box.top);
    if (!place) return;
    $("where").value = "";
    tell(place);
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      face.closer(Math.exp(e.deltaY * 0.0011));
    },
    { passive: false },
  );
  canvas.onkeydown = (e) => {
    const turn = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 6], ArrowDown: [0, -6] }[e.key];
    const zoom = { "+": 0.85, "=": 0.85, "-": 1.18 }[e.key];
    if (turn) face.turn(...turn);
    else if (zoom) face.closer(zoom);
    else return;
    e.preventDefault();
  };
  $("where").value = "cheek";
  const p = face.data.places[0];
  tell(face.at(p.corners, p.share));
  $("stage").classList.add("ready");
}

try {
  const view = await import("./view3d.js");
  colour = view.colour;
  face = await view.Face.load($("face"), "/face.bin");
  controls(face.data);
  bind();
} catch (e) {
  console.error(e);
  $("choose").removeAttribute("aria-busy");
  warn(
    L(
      "얼굴을 그릴 수 없습니다. WebGL을 쓸 수 있는 브라우저에서 여세요.",
      "The face cannot be drawn. Open it in a browser with WebGL.",
    ),
  );
}
