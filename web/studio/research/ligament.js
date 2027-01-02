// What the evaluation page has to know about taking the ligament off the sac.
import { L } from "./locales.js";
import { fmt } from "./ui.js";

const known = {
  level: [
    L("틈을 두고 들어가지 않는다", "Leave no gap below it"),
    L("보지 않은 곳에서 인대와의 틈", "Gap where it had not looked"),
    "≤",
    1,
    "mm",
    2,
  ],
  stop: [
    L("물을 멈추고 문다", "Stop the water first"),
    L("물 때의 물 압력", "Water pressure at the bite"),
    "≤",
    1,
    "cmH₂O",
    1,
  ],
  feel: [
    L("옆힘이 오면 거기서 문다", "Bite where the force comes"),
    L("힘이 온 뒤 더 민 거리", "Way gone on after it came"),
    "≤",
    1,
    "mm",
    2,
  ],
  nibble: [
    L("힘이 남으면 조금씩 문다", "Small bites while it lasts"),
    L("앞에 문 곳에서 더 민 거리", "Way gone on from the last bite"),
    "≤",
    1,
    "mm",
    2,
  ],
};
const verdicts = {
  completed: L("인대를 다 떼어냄", "Took the ligament off"),
  incomplete: L("덜 떼고 끝냄", "Left ligament behind"),
  handed_over: L("넘김", "Handed over"),
  dura_bitten: L("경막을 물음", "Bit the dura"),
  dura_torn: L("띠가 경막을 찢음", "The band tore the dura"),
  sac_crushed: L("경막을 세게 누름", "Crushed the sac"),
  time_limit: L("시간 초과", "Out of time"),
};
const said = [
  [/^under the edge/, () => L("인대 가장자리 밑에 넣는다", "Goes in under the edge")],
  [/^up to touch/, () => L("살짝 건드려 인대 높이를 잰다", "Feels how high the ligament is")],
  [/^up/, () => L("발판을 인대에 붙인다", "Goes up against the ligament")],
  [/^a little/, () => L("조금만 더 민다", "Goes on a little")],
  [/^a small bite/, () => L("작게 문다", "Takes a small bite")],
  [/^lens/, () => L("렌즈를 인대 밑으로 옮긴다", "Puts the lens below the ligament")],
  [/^look/, () => L("인대 밑을 본다", "Looks under the ligament")],
  [/^over to the edge/, () => L("다음 자리로 간다", "Goes over to the edge")],
  [/^down beside/, () => L("인대 옆으로 내려간다", "Goes down beside the edge")],
  [/^slide in and feel/, () => L("옆힘을 보며 밀어 넣는다", "Slides in, feels for the force")],
  [/^slide in/, () => L("인대 아래로 밀어 넣는다", "Slides in under the ligament")],
  [/^press up/, () => L("발판을 인대에 눌러 붙인다", "Presses the footplate up")],
  [/^bite/, () => L("문다", "Bites")],
  [/^out/, () => L("빠져나온다", "Comes out")],
  [/^clear/, () => L("떼어 낸 인대를 비운다", "Clears the jaws")],
  [/^water off/, () => L("물을 멈추고 기다린다", "Water off, waits")],
  [/^wait for the sac/, () => L("경막이 차기를 기다린다", "Waits for the sac to fill")],
  [/^water on/, () => L("물을 켜고 들여다본다", "Water on, looks")],
];
const all = L("지시를 모두 따름", "Follows every instruction");
// Of both versions. Version 1 was about the water, version 2 is about the gap.
const names = {
  careful: all,
  touch: all,
  both: L("모두 따르고 눌러 붙임", "Every instruction, pressed up"),
  pressed: L("물을 켠 채 눌러 붙이고 힘을 봄", "Pressed up, feels, water on"),
  look: L("지시를 따르며 인대 밑도 봄", "Also looks under the ligament"),
  by_eye: L("힘 없이 인대 밑만 보고 묾", "No force, goes by the picture"),
  unclear: L("힘 없이, 피로 흐려도 묾", "No force, bites through blood"),
  press: L("발판을 인대에 눌러 붙이고 3 mm씩", "Pressed up, whole bites"),
  no_stop: L("물을 멈추지 않음", "Keeps the water on"),
  no_level: L("계획한 높이로 들어감", "Goes in at the planned height"),
  no_feel: L("옆힘을 보지 않음", "Ignores the side force"),
  no_nibble: L("힘이 남아도 크게 묾", "Whole bites all the same"),
  drained: L("물을 멈추고 힘을 봄", "Water off, feels"),
  small: L("계획대로 1 mm씩", "Plan only, 1 mm bites"),
  plan: L("계획대로 3 mm씩", "Plan only, 3 mm bites"),
};
const places = {
  above: L("렌즈 위", "Lens above"),
  below: L("렌즈 인대 밑", "Lens below"),
  moving: L("렌즈 옮기는 중", "Lens moving"),
};
const most = (sides, key, least) =>
  Math.max(least, ...sides.flatMap((x) => x.series[key].map(Math.abs)));
const curves = [
  {
    key: "tip_mm",
    title: L("발판 끝의 자리", "Front end of the footplate"),
    unit: "mm",
    digits: 2,
    range: () => [-10, 6],
    limit: [0, L("정중선", "Midline")],
  },
  {
    key: "gap_mm",
    title: L("발판과 인대 사이의 틈", "Gap between footplate and ligament"),
    unit: "mm",
    digits: 2,
    range: (sides) => [0, 1.05 * most(sides, "gap_mm", 0.5)],
    limit: [0.25, "0.25 mm"],
  },
  {
    key: "side_mn",
    title: L("발판이 받는 옆힘", "Side force on the footplate"),
    unit: "mN",
    digits: 0,
    range: (sides) => [-1.05 * most(sides, "side_mn", 250), 40],
    limit: [-150, "150 mN"],
  },
  {
    key: "dura_mm",
    title: L("입 안에 들어온 경막", "Dura in the jaws"),
    unit: "mm",
    digits: 2,
    range: (sides) => [0, 1.05 * most(sides, "dura_mm", 1)],
    limit: [0.2, L("물리는 선", "Bitten above")],
  },
  {
    key: "pull_n_mm",
    title: L("띠가 경막을 당기는 힘", "Pull of the band on the dura"),
    unit: "N/mm",
    digits: 2,
    range: (sides) => [0, 1.05 * most(sides, "pull_n_mm", 1)],
  },
  {
    key: "site_cm",
    title: L("경막 밖의 물 압력", "Water pressure outside the sac"),
    unit: "cmH₂O",
    digits: 0,
    range: () => [0, 40],
  },
  {
    key: "clear",
    title: L("10 mm 앞에서 돌아오는 빛", "Light that returns from 10 mm away"),
    unit: "",
    digits: 2,
    range: () => [0, 1],
    limit: [0.2, L("보이는 한계", "Seen above")],
  },
];
const signed = (v, digits = 1) => (v > 0 ? "+" : "") + fmt(v, digits).replace(/^-(?=[0.]+$)/, "");
const truth = (c, plan) => [
  [
    L("정중선의 자리", "Place of the midline"),
    `${signed(c.side_mm)} mm <small>${L("계획에서", "off the plan")}</small>`,
  ],
  [
    L("인대의 높이", "Height of the ligament"),
    `${signed(c.height_mm)} mm <small>${L("계획에서", "off the plan")}</small>`,
  ],
  [
    L("경막과 인대를 잇는 띠", "Band from dura to ligament"),
    c.band ? L("있음", "yes") : L("없음", "none"),
  ],
  ...(c.band
    ? [
        [
          L("띠의 길이와 폭", "Length and width of it"),
          `${fmt(c.band.long_mm, 1)} × ${fmt(c.band.wide_mm, 1)} mm`,
        ],
        [L("띠가 끊어지는 힘", "It breaks at"), fmt(c.band.strong, 1) + " N/mm"],
      ]
    : []),
  ...("leak_ml_s" in c
    ? [
        [
          L("물을 이기고 나는 피", "Bleeding against the water"),
          c.leak_ml_s ? `${fmt(60 * c.leak_ml_s, 1)} ${L("mL/분", "mL/min")}` : L("없음", "none"),
        ],
      ]
    : []),
  [L("경막이 찢어지는 힘", "The dura tears at"), fmt(c.tear_n_mm, 1) + " N/mm"],
  [L("뇌척수액 압력", "Pressure in the sac"), fmt(c.liquor_cm, 0) + " cmH₂O"],
  [
    L("경막의 단면적", "Area of the sac"),
    `${fmt(c.area_mm2, 0)} mm² <small>${L("틈", "gap")} ${fmt(c.gap_mm, 1)} mm</small>`,
  ],
  [L("인대를 1 mm 들 때", "Ligament lifted by 1 mm"), fmt(3 * c.hold_n_mm2, 1) + " N"],
];

const rank = (c) => (c.band ? c.band.long_mm + (c.leak_ml_s ? 9 : 0) : 99 + (c.leak_ml_s ? 1 : 0));

export const ligament = {
  title: L("황색인대를 떼고 경막을 지키기", "Take the ligament, spare the dura"),
  short: L("황색인대", "Ligament"),
  receives: L(
    "내시경 화면과 공구 끝의 힘만 받는다",
    "Only the endoscope picture and the force at the tip",
  ),
  special: (version) =>
    version === "l4-flavectomy/2"
      ? L("경막이 인대 밑의 틈으로 올라탄다", "Dura gets in through the gap below the ligament")
      : L("띠가 경막을 입 안으로 끌어들일 수 있다", "A band may draw the dura into the jaws"),
  names,
  leading: ["touch", "careful"],
  telling: ["no_level", "no_stop", "no_feel", "no_nibble", "press", "plan"],
  known,
  verdict: (e) => verdicts[e.verdict] || e.verdict,
  said,
  orders: {},
  curves,
  truth,
  looks: [
    ["cut", L("잘라서 본 모습", "Cut open")],
    ["seen", L("정책이 본 화면", "As the policy saw it")],
  ],
  // Those with a band first, before those that also bleed, the shortest band in front.
  order: (a, b) => rank(a) - rank(b),
  groups: () => [
    [
      (c) => c.band && !c.leak_ml_s,
      L("경막과 인대를 잇는 띠가 있다", "A band ties the dura to the ligament"),
    ],
    [(c) => c.band && c.leak_ml_s, L("띠가 있고 피가 난다", "A band, and it bleeds")],
    [(c) => !c.band, L("띠가 없다", "No band")],
  ],
  column: [L("띠의 길이 mm", "Length of the band, mm"), (c) => (c.band ? fmt(c.band.long_mm, 1) : "–")],
  named: (c) => (c.band ? `${L("띠", "band")} ${fmt(c.band.long_mm, 1)} mm` : L("띠 없음", "no band")),
  busy: (s, i) => s.jaws[i] === "closing" && s.jaws[i - 1] !== "closing",
  reading: (s, j) => [
    L("옆힘 ", "Side ") + fmt(Math.abs(s.side_mn[j]), 0) + " mN",
    L("입 안 경막 ", "Dura in the jaws ") + fmt(s.dura_mm[j], 1) + " mm",
    s.lens && places[s.lens[j]],
  ],
  /** Where the one that ends first comes to its last bite. Alone, where the dura is nearest. */
  parting(a, b) {
    const alone = a ?? b;
    if (!alone) return 0;
    const first = a && b && b.end < a.end ? b : alone;
    const s = first.series;
    const top = s.dura_mm.reduce((best, v, i) => (v > s.dura_mm[best] ? i : best), 0);
    return Math.max(0, a && b ? s.time_s.length - 2 : top);
  },
  missing: L(
    "이곳에 재생 기록이 없습니다. 같은 실행의 .json과 .film을 결과표 곁에 두고 새로 고치세요.",
    "No local replay. Put the matching .json and .film beside the table and refresh.",
  ),
  file: "flavectomy.json",
  scene: () => import("./sac.js"),
  parts: {
    ligament: L("황색인대", "Ligament"),
    dura: L("경막", "Dura"),
    roots: L("신경뿌리", "Nerve roots"),
    band: L("띠", "Band"),
  },
  /** Where the punch is and what pushes it, for a picture of its own. */
  moment: (s, j) => [
    { row: s.along_mm[j], x: s.tip_mm[j], up: s.up_mm[j] },
    [s.side_mn[j], s.lift_mn[j]],
  ],
};
