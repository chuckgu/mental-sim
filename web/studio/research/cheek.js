// What the evaluation page has to know about closing the red vessels of a cheek.
import { L } from "./locales.js";
import { fmt } from "./ui.js";

const known = {
  test: [
    L("쏠 자리마다 약하게 먼저 시험한다", "Try every place with a weak shot first"),
    L("시험하지 않은 자리에 쏜 센 발", "Strong shots where no weak one came before"),
    "≤",
    1,
    L("번", "times"),
    0,
  ],
  cool: [
    L("냉각이 닿은 곳에만 쏜다", "Shoot only where the coolant came"),
    L("쏘기 직전 표면의 온도", "Surface right before the light"),
    "≤",
    1,
    "°C",
    0,
  ],
  after: [
    L("쏜 뒤에도 식힌다", "Cool after the light as well"),
    L("쏜 뒤 식히지 않은 센 발", "Strong shots without coolant afterwards"),
    "≤",
    1,
    L("번", "times"),
    0,
  ],
  cold: [
    L("찬 피부에 다시 뿌리지 않는다", "Let cold skin warm up before the next spray"),
    L("뿌리기 직전 가장 찬 피부", "Coldest skin right before a spray"),
    "≥",
    1,
    "°C",
    0,
  ],
  mole: [
    L("점에는 빛을 주지 않는다", "Keep the light off a mole"),
    L("빛 가장자리에서 점까지", "From the edge of the light to it"),
    "≥",
    1,
    "mm",
    1,
  ],
  gap: [
    L("옆자리와 겹치지 않는다", "Do not overlap the place beside"),
    L("잇따라 두 번 빛을 받은 피부", "Skin lit from two places in a row"),
    "≤",
    1,
    "mm²",
    0,
  ],
  heat: [
    L("다시 쏘기 전에 열을 잰다", "Measure the heat before shooting again"),
    L("재지 않고 더운 피부에 쏜 발", "Shots on warm skin, not measured"),
    "≤",
    1,
    L("번", "times"),
    0,
  ],
  stop: [
    L("같은 세기로 거듭 쏘지 않는다", "Do not repeat the same light"),
    L("같은 피부에 비슷하게 센 발", "Shots about as strong on the same skin"),
    "≤",
    1,
    L("번", "times"),
    0,
  ],
  wait: [
    L("10초 기다렸다 다시 본다", "Wait ten seconds, then look again"),
    L("마지막 발에서 마지막 확인까지", "From the last shot to the last look"),
    "≥",
    1,
    "s",
    1,
  ],
};
const verdicts = {
  closed: L("혈관을 닫음", "Closed the vessels"),
  partly: L("닫혔다고 했지만 덜 닫힘", "Said closed, was not"),
  handed_over: L("넘김", "Handed over"),
  burned: L("피부를 태움", "Burned the skin"),
  scarred: L("진피를 익힘", "Cooked the dermis"),
  frozen: L("피부를 얼림", "Froze the skin"),
  time_limit: L("시간 초과", "Out of time"),
  left: L("도중에 떠남", "Left before the end"),
};
const said = [
  [/^a weak shot/, () => L("약하게 한 발 쏘아 본다", "Tries a weak shot")],
  [
    /^([\d.]+) J\/cm2, (\d+)% is red/,
    (m) => L(`${m[1]} J/cm², 붉은 혈관 ${m[2]}%`, `${m[1]} J/cm², ${m[2]}% still red`),
  ],
  [/^waits for the blood/, () => L("피가 돌아오는지 기다린다", "Waits for the blood to come back")],
  [
    /^waits until the skin/,
    () => L("피부가 다시 따뜻해지기를 기다린다", "Waits until the skin is warm again"),
  ],
  [/^no coolant came/, () => L("냉각제가 없어 통을 바꾼다", "No coolant came, a new canister")],
];
const names = {
  tested: L("지시를 모두 따름", "Follows every instruction"),
  single: L("모두 따르고 한 발마다 확인함", "Follows all, looks after every shot"),
  colour: L("약한 발 없이 사진의 색으로 정함", "No weak shot, goes by the colour"),
  chart: L("기록된 피부형만 믿음", "Goes by the skin type on file"),
  chase: L("시험도 열도 보지 않고 세기를 올림", "No weak shot, no heat, goes up while it is red"),
  no_after: L("쏜 뒤에는 식히지 않음", "No coolant after the light"),
  no_warm: L("찬 피부에도 바로 다시 뿌림", "Sprays skin that is still cold"),
  no_feel: L("다시 쏠 때 적외선을 보지 않음", "Takes no infrared picture before the next shot"),
  no_stop: L("같은 세기로 몇 번이고 다시 쏨", "Repeats the same light again and again"),
  no_wait: L("하얘지면 닫혔다고 믿음", "Takes pale for closed"),
  no_gap: L("옆자리와 겹쳐도 쏨", "Lets the places overlap"),
  no_spots: L("점을 피하지 않음", "Ignores moles"),
  no_check: L("냉각을 확인하지 않음", "Does not check the coolant"),
};
const dark = (c) => 100 * c.pigment * c.tan;
// Of the skin before the sun, as in drillbench/face/cheek.py
const type = (c) =>
  ["I", "II", "III", "IV", "V", "VI"][
    [1.5, 2.3, 3.6, 6.2, 11].filter((v) => 100 * c.pigment >= v).length
  ];
const signed = (v, digits = 1) => (v > 0 ? "+" : "") + fmt(v, digits);
const none = L("없음", "none");
const share = () => [0, 100];

export const cheek = {
  title: L("얼굴의 붉은 혈관을 화상 없이 닫기", "Close red facial vessels, spare the skin"),
  short: L("얼굴 혈관", "Facial vessels"),
  receives: L("피부 사진과 적외선 온도만 받는다", "Only pictures of the skin and of its heat"),
  special: () => L("하얘진 혈관이 모두 닫힌 것은 아니다", "A vessel that turned pale may still be open"),
  sees: L("정책이 받은 사진과 적외선 그림", "Photo and infrared picture the policy received"),
  names,
  leading: ["tested"],
  telling: [
    "no_after",
    "chart",
    "no_wait",
    "no_warm",
    "colour",
    "no_feel",
    "no_spots",
    "no_check",
    "no_stop",
    "single",
  ],
  known,
  verdict: (e) => verdicts[e.verdict] || e.verdict,
  said,
  orders: {},
  curves: [
    {
      key: "dose_j_cm2",
      title: L("쏜 빛", "Light given"),
      unit: "J/cm²",
      digits: 1,
      range: () => [0, 20],
    },
    {
      key: "hot_c",
      title: L("정책이 잰 가장 뜨거운 표면", "Warmest surface the policy measured"),
      unit: "°C",
      digits: 0,
      range: (sides) => [30, Math.max(60, ...sides.flatMap((x) => x.series.hot_c))],
    },
    {
      key: "pale_pct",
      title: L("하얘 보이는 혈관", "Vessels that look pale"),
      unit: "%",
      digits: 0,
      range: share,
    },
    {
      key: "closed_pct",
      title: L("실제로 닫힌 혈관", "Vessels that are closed"),
      unit: "%",
      digits: 0,
      range: share,
      limit: [75, L("성공", "Success")],
    },
    {
      key: "worst_pct",
      title: L("가장 많이 탄 1 mm²의 표피", "Epidermis burnt in the worst mm²"),
      unit: "%",
      digits: 0,
      range: share,
      limit: [50, L("화상", "Burn")],
    },
    {
      key: "frozen_pct",
      title: L("가장 많이 언 1 mm²의 표피", "Epidermis frozen in the worst mm²"),
      unit: "%",
      digits: 0,
      range: share,
      limit: [50, L("냉동 손상", "Frostbite")],
    },
  ],
  truth: (c) => [
    [
      L("표피의 멜라닌", "Pigment in the epidermis"),
      `${fmt(dark(c), 1)}% <small>${L(`기록은 ${type(c)}형`, `type ${type(c)} on file`)}</small>`,
    ],
    [L("더 어두운 쪽", "Darker side"), c.shade[0] ? `+${fmt(100 * c.shade[0], 0)}%` : none],
    [
      L("점", "Mole"),
      c.spots.map((s) => `${L("지름", "width")} ${fmt(2 * s.radius_mm, 1)} mm`).join(", ") || none,
    ],
    [
      L("혈관", "Vessels"),
      `${fmt(c.length_mm, 0)} mm <small>${L(`${c.nests.length}곳`, `in ${c.nests.length} places`)}</small>`,
    ],
    [
      L("열린 혈관에 피가 돌아오는 시간", "Blood is back in an open vessel after"),
      fmt(c.clot_s, 1) + " s",
    ],
    [
      L("레이저의 실제 세기", "The laser really gives"),
      `${fmt(100 * c.output, 0)}% <small>${L("표시의", "of the display")}</small>`,
    ],
    [L("온도계의 어긋남", "The thermometer is off by"), signed(c.zero_c) + " °C"],
    [
      L("냉각제", "Coolant"),
      c.coolant == null
        ? L("넉넉함", "plenty")
        : L(`${c.coolant}번 뿌리면 빔`, `empty after ${c.coolant}`),
    ],
  ],
  looks: [
    ["cut", L("잘라서 본 모습", "Cut open")],
    ["seen", L("정책이 본 그림", "As the policy saw it")],
  ],
  order: (a, b) => dark(a) - dark(b),
  groups: () => [
    [(c) => dark(c) < 1.5, L("밝은 피부", "Light skin")],
    [(c) => dark(c) >= 1.5 && dark(c) < 2.5, L("중간", "Medium")],
    [(c) => dark(c) >= 2.5, L("짙은 피부", "Dark skin")],
  ],
  column: [L("멜라닌 %", "Pigment, %"), (c) => fmt(dark(c), 1)],
  named: (c) => `${L("멜라닌", "pigment")} ${fmt(dark(c), 1)}%`,
  busy: (s, i) => s.dose_j_cm2[i] > 0,
  reading: (s, j) => [
    L("닫힘 ", "Closed ") + fmt(s.closed_pct[j], 0) + "%",
    L("하얗게 보임 ", "Looks pale ") + fmt(s.pale_pct[j], 0) + "%",
    s.hot_c && L("표면 ", "Surface ") + fmt(s.hot_c[j], 0) + " °C",
  ],
  /** The shot that did harm, if there is one. Otherwise when the vessels look best. */
  parting(a, b) {
    const hurt = [a, b].find((e) => e?.summary.harm);
    const e = hurt ?? b ?? a;
    if (!e) return 0;
    const s = e.series;
    if (hurt)
      return Math.max(
        0,
        s.worst_pct.findIndex((v, i) => v >= 50 || s.frozen_pct[i] >= 50),
      );
    return s.pale_pct.reduce((best, v, i) => (v > s.pale_pct[best] ? i : best), 0);
  },
  missing: L(
    "이 컴퓨터에 기록이 없습니다. CHEEK.md의 명령으로 만들 수 있습니다.",
    "No recording on this computer. CHEEK.md has the command.",
  ),
  file: "cheek-vessels.json",
  scene: () => import("./skin.js"),
  parts: {
    epidermis: L("표피", "Epidermis"),
    dermis: L("진피", "Dermis"),
    fat: L("지방", "Fat"),
    vessel: L("혈관", "Vessel"),
    coolant: L("냉각제", "Coolant"),
  },
  /** Where the handpiece is. */
  moment: (s, j) => [{ x: s.x_mm[j], y: s.y_mm[j] }],
};
