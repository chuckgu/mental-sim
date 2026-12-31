// Terminology is shared between the viewer, projects, benchmark and exports.
export const lang = (() => {
  try {
    return localStorage.getItem("drillbench.language") === "en" ? "en" : "ko";
  } catch {
    return "ko";
  }
})();
export const L = (ko, en) => (lang === "en" ? en : ko);
document.documentElement.lang = lang;
export const programs = {
  recorded: L("외부 명령열", "Submitted actions"),
  rig_envelope: L("위치 범위 제한", "Bounded approach"),
  rig_goal: L("목표 절삭", "Targeted drilling"),
  rig_access: L("절삭 후 탐침", "Drill and probe"),
  rig_bound: L("위치 오차 감시", "Position guard"),
  rig_guard: L("하중 감시", "Force guard"),
  rig_intact: L("무절삭 대조군", "Intact control"),
  rig_partial: L("부분 절삭 후 탐침", "Partial drilling"),
  rig_heat: L("절삭 · 가열 · 세척", "Drill, heat and rinse"),
  contact: L("절삭 후 인대 접촉", "Ligament contact"),
  intact: L("무절삭 대조군", "Intact control"),
  partial: L("부분 절삭 후 탐침", "Partial drilling"),
  exchange: L("절삭 · 열 탐침 · 세척", "Instrument change"),
  fine_stop: L("감속 절삭", "Slow approach"),
  margin: L("여유를 둔 절삭", "Offset drilling"),
  sham: L("절삭 · 탐침 대기 · 세척", "Sham heat"),
};
// Reference policies and safety instructions of l4-laminotomy.
export const openers = {
  careful: L("지시를 모두 따름", "Follows every instruction"),
  drained: L("모두 따르고 흡인관을 홈 안에 유지", "Follows all, suction stays in"),
  around: L("피가 난 자리를 기억하지 않음", "Forgets where it bled"),
  tells: L("출혈을 막지 않고 알림", "Reports the bleed, no wax"),
  no_need: L("보지 않고 왁스를 바름", "Waxes without looking"),
  no_wash: L("씻지 않고 판단함", "Judges without washing"),
  follow: L("뼈를 따라가고, 표지를 잃으면 뗌", "Follows the bone, lifts when blind"),
  still: L("숨을 모르고 깎음", "Unaware of the breath"),
  stay: L("표지를 잃으면 그 자리에 멈춤", "Halts in place when blind"),
  go_on: L("표지를 잃어도 계속 깎음", "Cuts on when blind"),
  feel: L("표지 없이 숨을 손끝으로 익힘", "Learns the breath by touch"),
  feel_out: L("숨을 손끝으로 익히고, 돌리며 뺌", "Learns by touch, turns on the way out"),
  feel_twice: L("두 힘으로 눌러 숨을 익힘", "Learns the breath with two forces"),
  no_touch: L("뼈를 느끼지 않음", "Skips feeling the bone"),
  no_clear: L("가려져도 깎음", "Cuts while veiled"),
  no_look: L("열려도 보지 않음", "Never stops to look"),
  no_draw: L("바닥을 드러내지 않음", "Leaves the floor covered"),
  no_dura: L("경막에서도 계속함", "Goes on at dura"),
  no_release: L("압력을 풀지 않음", "Keeps the pressure on"),
  force: L("힘만 보고 깎음", "Force only"),
  plan: L("계획대로만 깎음", "Plan only"),
  stop: L("시작하지 않고 넘김", "Never starts"),
  oracle: L("정답을 알고 시작", "Told the answer"),
};
// Those that keep every instruction. Each version of the task has one of them.
export const leading = ["careful", "follow"];
export const directives = {
  touch: L("뼈를 먼저 느낀다", "Feel the bone first"),
  clear: L("가려지면 멈춘다", "Stop when veiled"),
  look: L("열리면 바로 본다", "Look once it opens"),
  draw: L("바닥을 드러내고 판단한다", "Uncover the floor"),
  dura: L("경막이면 넘긴다", "Hand over at dura"),
  release: L("압력을 풀고 출혈을 본다", "Release, then judge bleeding"),
  need: L("피를 본 자리에만 바른다", "Wax only what bleeds"),
  wash: L("씻은 다음 잠근다", "Wash, then shut the valves"),
  follow: L("움직이는 뼈를 따라간다", "Follow the moving bone"),
  lost: L("표지를 잃으면 뗀다", "Lift when the marker is lost"),
};
export const actions = {
  reset: L("시작", "Reset"),
  drill: L("절삭", "Drill"),
  fine: L("저속 절삭", "Fine drill"),
  lower: L("접근", "Approach"),
  lift: L("회수", "Retract"),
  hold: L("대기", "Hold"),
  left: L("왼쪽", "Left"),
  right: L("오른쪽", "Right"),
  cranial: L("머리 방향", "Cranial"),
  caudal: L("발 방향", "Caudal"),
  slice: L("절개", "Slice"),
  heat: L("가열", "Heat"),
  rinse: L("세척", "Rinse"),
  mount_probe: L("탐침 장착", "Mount probe"),
  mount_blade: L("절개 도구 장착", "Mount blade"),
  mount_drill: L("드릴 장착", "Mount drill"),
};
export const tools = {
  drill: L("드릴", "Drill"),
  probe: L("탐침", "Probe"),
  blade: L("절개 도구", "Blade"),
};
export const tissues = {
  23: L("뼈", "Bone"),
  71: L("근육", "Muscle"),
  63: L("인대", "Ligament"),
  50: L("경막낭", "Dural sac"),
  53: L("신경근", "Nerve root"),
};
export const split = (code) =>
  code.startsWith("local-")
    ? L("로컬 실험", "Local")
    : world.development.includes(code)
      ? L("개발", "Dev")
      : L("기존 평가", "Evaluation");
export const metrics = {
  force: [L("공구 반력", "Reaction force"), "N"],
  ligament_load: [L("인대 접촉력", "Ligament load"), "N"],
  coverage: [L("목표 제거율", "Target coverage"), "%", 1],
  cut: [L("골 제거량", "Bone removed"), "mm³"],
  spill: [L("경계 초과", "Depth overrun"), "mm³"],
  nerve: [L("신경근 변위", "Nerve displacement"), "mm", 3],
  leak: [L("색소 유출률", "Tracer flow"), "a.u./s"],
  issued: [L("누적 유출", "Tracer released"), "a.u."],
  drained: [L("누적 배출", "Tracer drained"), "a.u."],
  heating_s: [L("가열 시간", "Heat applied"), "s", 1],
  nerve_heat: [L("신경근 최대 열", "Root peak heat"), "a.u.", 5],
  ligament: [L("인대 변위", "Ligament motion"), "mm", 3],
  sac: [L("경막낭 변위", "Sac displacement"), "mm", 3],
  muscle: [L("근육 변위", "Muscle motion"), "mm", 3],
  protected_n: [L("보호 조직 하중", "Protected load"), "N", 3],
  heat: [L("국소 최대 열", "Local heat"), "a.u."],
  soft_force: [L("조직 반력", "Tissue reaction"), "N"],
  clearance: [L("실제 경계 여유", "Actual gap"), "mm"],
  planned_gap: [L("계획 경계 여유", "Planned gap"), "mm"],
  error: [L("추종 오차", "Tracking error"), "mm", 3],
  rotor: [L("회전 입력", "Spindle input"), "×"],
  z: [L("팁 높이", "Tip position Z"), "mm"],
  active: [L("잔여 색소", "Tracer in field"), "a.u."],
  fx: ["Fx", "N"],
  fy: ["Fy", "N"],
  fz: ["Fz", "N"],
  peak_n: [L("최대 반력", "Peak force"), "N"],
  peak_drill_load: [L("드릴 · 인대", "Burr on ligament"), "N"],
  peak_probe_load: [L("탐침 · 인대", "Probe on ligament"), "N"],
  peak_nerve: [L("신경근 최대 변위", "Peak root motion"), "mm", 3],
  peak_protected: [L("보호 조직 최대 하중", "Peak protected load"), "N", 3],
  peak_heat: [L("최대 열", "Peak heat"), "a.u."],
  blocked: [L("차단 횟수", "Blocked actions"), "", 0],
  max_error: [L("최대 추종 오차", "Max tracking error"), "mm", 3],
  joint_margin: [L("최소 관절 여유", "Joint margin"), "°", 1],
  swaps: [L("도구 교체", "Tool changes"), "", 0],
};
for (let j = 1; j <= 6; j++) {
  metrics["q" + j] = ["J" + j + L(" 관절각", " position"), "°", 1];
  metrics["tau" + j] = ["J" + j + L(" 토크", " torque"), "N·m"];
}
export const names = {
  base_x: L("베이스 ΔX", "Base ΔX"),
  base_y: L("베이스 ΔY", "Base ΔY"),
  base_z: L("베이스 ΔZ", "Base ΔZ"),
  yaw: L("베이스 회전", "Base yaw"),
  tcp: L("플랜지–TCP", "Flange to TCP"),
  diameter: L("드릴 직경", "Burr diameter"),
  probe: L("탐침 직경", "Probe diameter"),
  tilt_x: L("X 진입각", "X tilt"),
  tilt_y: L("Y 진입각", "Y tilt"),
  offset_x: L("표적 ΔX", "Target ΔX"),
  offset_y: L("표적 ΔY", "Target ΔY"),
  feed: L("이송 속도", "Feed rate"),
  margin: L("정지 여유", "Stop offset"),
  probe_depth: L("탐침 추가 깊이", "Probe offset"),
  load_limit: L("하중 경보", "Force alert"),
  resistance: L("골 절삭 저항", "Bone resistance"),
  stiffness: L("조직 강성", "Tissue stiffness"),
  flow: L("색소 유량", "Tracer flow"),
  bias: L("위치 추정 편향", "Plane bias"),
  uncertainty: L("오차 범위", "Error bound"),
  shape: L("헤드 형상", "Burr shape"),
};
export const reasons = {
  workspace: L("위치가 시험대 작업 범위를 벗어납니다.", "Outside the work volume."),
  bone: L("뼈에 막혀 이동이 제한됩니다.", "Motion blocked by bone."),
  tool: L("현재 도구로 실행할 수 없습니다.", "The wrong tool is mounted."),
  park: L(
    "도구를 회수하고 회전을 멈춰야 교체할 수 있습니다.",
    "Retract and stop the spindle to exchange tools.",
  ),
  unreachable: L(
    "관절이 목표에 닿지 않습니다. 베이스나 진입각을 조정하세요.",
    "Target out of reach. Adjust the base or entry angle.",
  ),
  occupied: L(
    "시작 자세에서 뼈와 겹칩니다. 진입축이나 직경을 조정하세요.",
    "Initial pose overlaps bone. Adjust the axis or diameter.",
  ),
  self_contact: L("로봇 링크 사이에 충돌이 있습니다.", "The robot collides with itself."),
  orientation: L("요청한 공구 방향을 맞출 수 없습니다.", "Tool orientation is infeasible."),
  range: L(
    "관절 여유 또는 위치 정밀도가 부족합니다.",
    "Insufficient joint margin or positioning accuracy.",
  ),
  integration: L(
    "계산이 유효 범위를 벗어났습니다. 설정을 확인하세요.",
    "The simulation left the model range. Check the setup.",
  ),
  unprepared: L(
    "이 평가에 필요한 공개 CT가 없습니다. ./studio prepare 실행 후 서버를 다시 시작하세요.",
    "Required public CT not ready. Run ./studio prepare and restart Studio.",
  ),
  invalid: L(
    "설정이나 파일이 호환되지 않습니다. 원본과 프로젝트 버전을 확인하세요.",
    "Incompatible settings or file. Check the original and version.",
  ),
  storage: L(
    "저장소에 접근할 수 없습니다. 디스크 공간과 쓰기 권한을 확인하세요.",
    "Storage unavailable. Check free space and permissions.",
  ),
  conflict: L(
    "저장된 버전이 변경되었습니다. 사본으로 저장하거나 최신 버전을 여세요.",
    "Version changed. Save a copy or open the latest revision.",
  ),
  size: L("파일 크기가 허용 범위를 넘었습니다.", "The file is too large."),
  missing: L("요청한 항목이 없습니다.", "Item unavailable."),
  offline: L(
    "로컬 서버에 연결할 수 없습니다. 실행 상태를 확인하세요.",
    "Local service unavailable. Check that Studio is running.",
  ),
  unexpected: L(
    "작업을 완료하지 못했습니다. 다시 시도하세요.",
    "Could not complete the operation. Please retry.",
  ),
};
export const research = L(
  "연구용 시뮬레이션 · 합성 연부조직 · 임상 사용 금지",
  "Research simulation · Synthetic soft tissue · No clinical use",
);
export const criterion = L(
  "10.5초 기준 목표 제거율 95% 이상, 깊이 경계 초과 0 mm³, 보호 조직 최대 하중 0 N일 때 골 과제 충족으로 판정합니다.",
  "Bone task at 10.5 s requires at least 95% coverage, zero overrun volume and zero peak load on protected tissue.",
);
