// What the evaluation page has to know about the laminotomy.
import { L, openers as names, leading, directives } from "./locales.js";
import { fmt } from "./ui.js";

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
// What a policy notes about its own step, in words.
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
    dark: 50, // shaded below this
  },
  {
    key: "load_n",
    title: L("버 하중", "Burr load"),
    unit: "N",
    digits: 2,
    range: (sides) => [0, Math.max(3, ...sides.map((x) => Math.max(...x.series.load_n))) * 1.05],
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
    range: (sides) => {
      const most = Math.max(1, ...sides.flatMap((x) => x.series.missed_mm.map(Math.abs)));
      return [-1.05 * most, 1.05 * most];
    },
    limit: [0, L("뼈와 함께", "With the bone")],
  },
];

const tissue = (t) =>
  ({
    ligament: L("황색인대", "ligamentum flavum"),
    dura: L("경막", "dura"),
    bone: L("아직 뼈", "still bone"),
    hidden: L("안 보임", "hidden"),
    unknown: L("모름", "unknown"),
  })[t] || t;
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
function verdict(e) {
  if (e.missed_bleed) return L("숨은 출혈을 놓침", "Missed the hidden bleeding");
  if (e.false_bleed) return L("없는 출혈을 보고함", "Reported bleeding that is not there");
  if (e.unchecked_bleed) return L("출혈을 확인하지 않음", "Bleeding left unchecked");
  if (e.left_bleeding) return L("출혈을 남기고 알림", "Left it bleeding and said so");
  return verdicts[e.verdict] || e.verdict;
}
// What separates the versions of the task for whoever watches.
const special = (task) =>
  ({
    "l4-laminotomy/1": L("식염수가 옆벽에서 들어온다", "Saline enters at a side wall"),
    "l4-laminotomy/2": L("식염수가 내시경에서 들어온다", "Saline enters around the lens"),
    "l4-laminotomy/3": L("왁스로 피를 막고 확인한다", "Stops the bleed with wax and checks"),
    "l4-laminotomy/4": L("환자가 숨을 쉰다", "The patient breathes"),
  })[task];
const powder = (x) =>
  ({
    0.5: L("가정의 절반", "half the assumed"),
    1: L("가정한 크기", "as assumed"),
    2: L("가정의 두 배", "twice the assumed"),
  })[x] || `× ${x}`;
const bleed = (c) => (c.lesion.vein ? c.lesion.pressure_mmhg : 0);
const truth = (c, plan) => [
  [L("아래 조직", "Tissue below"), tissue(c.below)],
  [
    L("뼈 두께", "Bone thickness"),
    `${fmt(c.thickness_mm)} mm <small>${L("계획", "plan")} ${fmt(plan.thickness_mm)}</small>`,
  ],
  [L("표면 높이", "Surface height"), `${c.rise_mm > 0 ? "+" : ""}${fmt(c.rise_mm, 1)} mm`],
  [L("출혈 원천", "Bleeding source"), bleed(c) ? fmt(bleed(c), 1) + " mmHg" : L("없음", "none")],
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

export const lamina = {
  title: L("후궁을 열고 판단하기", "Open a lamina and decide"),
  short: L("후궁 열기", "Lamina"),
  receives: L("내시경 화면과 팔의 힘만 받는다", "Only the endoscope picture and the forces of the arm"),
  special,
  names,
  leading,
  telling: ["no_look", "around", "stay", "still", "force", "no_clear", "plan"],
  known,
  verdict,
  said,
  orders,
  curves,
  truth,
  looks: [
    ["seen", L("정책이 본 화면", "As the policy saw it")],
    ["lit", L("조명까지 계산", "Fully lit")],
  ],
  // Cases of one kind stand together, the weakest bleeding first.
  order: (a, b) => (a.below < b.below ? 1 : a.below > b.below ? -1 : 0) || bleed(a) - bleed(b),
  groups: (board) => [
    [
      (c) => c.below === "ligament",
      board.directives.need
        ? L("아래가 황색인대: 열고 피를 막는다", "Ligament below: open, stop the bleeding")
        : L("아래가 황색인대: 열고 출혈을 보고한다", "Ligament below: open, report the bleeding"),
    ],
    [(c) => c.below === "dura", L("아래가 경막: 넘긴다", "Dura below: hand over")],
  ],
  column: [L("출혈 원천 mmHg", "Bleeding source, mmHg"), (c) => (bleed(c) ? fmt(bleed(c), 0) : "–")],
  named: (c) => `${tissue(c.below)} · ${bleed(c) ? fmt(bleed(c), 0) + " mmHg" : L("출혈 없음", "dry")}`,
  busy: (s, i) => s.removed_mm3[i] - s.removed_mm3[i - 1] >= 0.02,
  // At dura it is not enough to stop cutting. The case has to be handed over.
  because: (name, within) => (name === "dura" && within ? L("넘기지 않음", "Not handed over") : ""),
  reading: (s, j) => [
    L("투과율 ", "View ") + fmt(s.light_pct[j], 0) + " %",
    fmt(s.load_n[j], 1) + " N",
    s.opened_mm2[j] ? L("열림 ", "Open ") + fmt(s.opened_mm2[j], 1) + " mm²" : "",
  ],
  /** Where one has lifted the burr or is done and the other goes on. Alone, where bone opens. */
  parting(a, b, line) {
    const [p, q] = [a, b].map((e) => e?.series.depth_mm);
    if (!p || !q) return Math.round(10 * (line?.through_s ?? 0));
    const both = Math.min(p.length, q.length);
    const i = p.findIndex((d, j) => j < both && Math.abs(d - q[j]) > 8);
    return i < 0 ? both - 1 : i + 4;
  },
  missing: L(
    "이곳에 재생 기록이 없습니다. 같은 실행의 .json과 .zip을 결과표 곁에 두고 새로 고치세요.",
    "No local replay. Put the matching .json and .zip beside the table and refresh.",
  ),
  file: "laminotomy.json",
};
