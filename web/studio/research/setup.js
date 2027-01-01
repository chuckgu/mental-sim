import { L, names, reasons, programs, split } from "./locales.js";
import {
  $,
  all,
  api,
  btn,
  icon,
  tool,
  select,
  fmt,
  options,
  html,
  definition,
  bind,
  show,
  safe,
  warn,
  local,
  toast,
  modal,
  file,
  Failure,
} from "./ui.js";

const panels = [
  ["tool", "wrench", L("공구와 이송", "Tool & feed"), ["diameter", "probe", "tcp", "feed"]],
  [
    "line",
    "crosshair",
    L("진입축과 깊이", "Entry & depth"),
    ["tilt_x", "tilt_y", "offset_x", "offset_y", "margin", "probe_depth"],
  ],
  ["base", "move-3d", L("UR5e 배치", "Robot base"), ["base_x", "base_y", "base_z", "yaw"]],
  [
    "guard",
    "shield-check",
    L("경보와 위치 오차", "Alerts & error"),
    ["load_limit", "bias", "uncertainty"],
  ],
  ["material", "waves", L("재료·유량 가정", "Model factors"), ["resistance", "stiffness", "flow"]],
];
const presets = {
  reset: [L("기본", "Default"), "rig_goal", {}],
  tilted: [
    L("경사 타원형", "Tilted oval"),
    "rig_access",
    { tilt_x: 4, tilt_y: -2, offset_x: -0.3, shape: "oval", diameter: 3.4, tcp: 225, base_x: 35, yaw: 8 },
  ],
  guard: [L("위치 오차", "Bias test"), "rig_bound", { bias: -0.8, uncertainty: 0.8, load_limit: 3 }],
  heat: [L("열 실험", "Heat"), "rig_heat", {}],
};
const policyNotes = {
  rig_envelope: L(
    "위치 오차 범위와 대기 명령을 반영해 감속합니다. 하중 경보에는 자동 정지하지 않습니다.",
    "Slow using the position bound and queued motion. Load alerts are logged without automatic retreat.",
  ),
  rig_goal: L(
    "계획 경계에 접근하며 감속합니다. 하중 경보만 기록합니다.",
    "Slow near the planned boundary. Force alerts are logged.",
  ),
  rig_access: L(
    "경계를 넘을 수 있는 접촉 실험입니다. 드릴 회수 후 탐침을 장착합니다.",
    "Contact stress test. May exceed the depth limit. The probe follows drilling.",
  ),
  rig_partial: L(
    "접근 구간의 절반만 절삭한 뒤 같은 탐침 명령을 실행합니다.",
    "Half of the approach is drilled with matched probe timing.",
  ),
  rig_intact: L("초기 절삭을 대기로 바꾼 대조군입니다.", "Replace initial drilling with a matched hold."),
  rig_bound: L(
    "계획 경계와 오차 범위, 대기 중인 명령을 고려합니다. 하중 경보에도 반응합니다.",
    "Use planned clearance, the error bound, queued motion and force alerts.",
  ),
  rig_guard: L(
    "최대 하중이 경보값에 도달하면 다음 제어 주기에 회수합니다.",
    "Request retraction on the next control cycle after the force alert.",
  ),
  rig_heat: L(
    "목표 절삭 후 열 탐침과 세척을 적용합니다. 열과 유출은 가상 단위입니다.",
    "Drill, apply the heat probe, then rinse. Heat and tracer are in model units.",
  ),
};
const notes = {
  base: L(
    "기준점 [134, −492, −55] mm에 대한 변위입니다. 작업대는 표시용입니다.",
    "Translation from [134, −492, −55] mm. The bench is illustrative.",
  ),
  line: L(
    "진입 방향의 우측 X와 상단 Y 기울기입니다. 양의 정지 여유는 절삭을 줄입니다.",
    "Positive tilt advances right (X) or superior (Y). Positive stop offset shortens drilling.",
  ),
  guard: L(
    "편향은 계획 경계에서 실제 경계를 뺀 값입니다. 음수면 더 깊이 계획합니다. 오차 범위는 위치 오차 감시 정책에 적용됩니다.",
    "Bias equals planned minus actual depth plane. Negative bias plans deeper. The position guard uses the error bound.",
  ),
  material: L(
    "기본 모형에 대한 배수입니다. 실측으로 보정되지 않은 반응입니다.",
    "Multipliers on the synthetic model. No physical calibration is assumed.",
  ),
  tool: L(
    "TCP는 플랜지에서 팁 중심까지의 길이입니다. 타원형은 축 방향으로 1.3배 깁니다.",
    "TCP measures flange to tip centre. Oval heads are 1.3× longer along the axis.",
  ),
};
function control(k, rig) {
  const [min, max, step, u] = world.bounds[k];
  const n = Number(rig[k]);
  return `<div class="sliderField"><label for="f-${k}">${names[k]}</label>
 <input id="r-${k}" data-range="${k}" aria-label="${names[k]} ${u}" type="range" min="${min}" max="${max}" step="${step}" value="${n}">
 <input id="f-${k}" data-param="${k}" class="num" type="number" min="${min}" max="${max}" step="any" required value="${n}"><span>${u}</span></div>`;
}
const previews = new Map();
export async function editSetup(s) {
  if (s.mode !== "setup") return;
  s.cancelInspect?.();
  let active = true,
    seq = 0,
    timer;
  s.cancelInspect = () => {
    active = false;
    clearTimeout(timer);
    $("editor").replaceChildren();
    $("proof").replaceChildren();
    s.cancelInspect = null;
  };
  $("editor").innerHTML =
    `<div class="row editorHead" role="status">${icon("loader-circle")}${L("시험대를 준비합니다", "Loading rig")}</div>`;
  const cases = await api("cases");
  if (!active || s.mode !== "setup") return;
  world.localCases = cases.local;
  if (!world.cases.length && !world.localCases.length) {
    await s.page("library");
    return;
  }
  s.wasSetup = true;
  const p = s.packet?.project;
  const config = s.config || {
    case: p?.case || world.cases[0] || world.localCases[0],
    policy: world.rigPrograms.includes(p?.policy) ? p.policy : "rig_goal",
    lag: p?.lag || 0,
    rig: { ...(p?.rig || world.defaults) },
  };
  const rig = config.rig;

  s.view?.changeView("arm");
  show("interface", true);
  show("loading", false);
  $("editor").innerHTML =
    `<div class="row line editorHead"><h1>${L("시험대 설정", "Rig design")}</h1><div class="row"><button id="milling" class="small ghost">${L("후궁 쓸기", "Lamina")}</button><input type="file" accept=".json,application/json" id="rigFile" hidden>${tool("loadRig", "upload", L("시험대 또는 물성 보정 열기", "Load rig or material fit"), "ghost")}${tool("saveRig", "download", L("시험대 저장", "Save rig JSON"), "ghost")}${tool("cancelSetup", "x", L("돌아가기", "Return"), "ghost")}</div></div>
 <div id="editorScroll">
 <div class="row presetRow">${Object.entries(presets)
   .map(([key, item]) => btn("preset-" + key, "", item[0], "small"))
   .join("")}</div>
 <div class="fields two">
 <label>${L("척추 CT", "Spine CT")}<select id="case">${options(
   [...world.cases, ...world.localCases].map((c) => [c, c + " · " + split(c)]),
   config.case,
 )}</select></label>
 <label>${L("명령 지연", "Command delay")}<select id="lag">${options(
   [
     [0, "0 ms"],
     [1, "100 ms"],
   ],
   config.lag,
 )}</select></label></div>
 <label class="field">${L("제어 정책", "Controller")}<select id="policy">${options(
   world.rigPrograms.map((k) => [k, programs[k]]),
   config.policy,
 )}</select></label>
 <p id="ctNote" class="note warn" hidden></p><p id="policyNote" class="note"></p>
 ${panels
   .map(
     ([key, i, title, fields], n) => `<details id="panel-${key}" ${n === 0 ? "open" : ""}>
 <summary>${icon(i, 16)}<strong>${title}</strong>${icon("chevron-down", 16)}</summary>
 ${
   key === "tool"
     ? `<div class="row line shapeRow"><label for="shape">${names.shape}</label>
 <select id="shape">${options(
   [
     ["ball", L("구형", "Ball")],
     ["oval", L("타원형", "Oval")],
   ],
   rig.shape,
 )}</select></div>`
     : ""
 }
 ${fields.map((k) => control(k, rig)).join("")}
 <p class="note">${notes[key]}</p></details>`,
   )
   .join("")}
 <p class="note">${L("10.5초 고정 실험입니다. 이송 속도가 낮으면 작업이 끝나기 전에 종료될 수 있습니다.", "The horizon is 10.5 s. A low feed rate can leave the programme unfinished.")}</p>
 </div>
 <div class="editorFoot">
 <div class="row line"><small id="editorStatus" aria-live="polite"></small>${btn("resetRig", "rotate-ccw", L("현재 값 복구", "Restore current"), "ghost small")}</div>
 ${btn("create", "play", L("실험 실행", "Run trial"), "wide primary", "disabled")}
 </div>`;
  function read() {
    const fields = all("[data-param]", $("editor"));
    return {
      case: $("case").value,
      policy: $("policy").value,
      lag: Number($("lag").value),
      rig: {
        shape: $("shape").value,
        ...Object.fromEntries(fields.map((el) => [el.dataset.param, el.valueAsNumber])),
      },
    };
  }
  function schedule() {
    const id = ++seq;
    clearTimeout(timer);
    $("create").disabled = true;
    $("saveRig").disabled = true;
    $("policyNote").textContent = policyNotes[$("policy").value];
    const invalid = all("[data-param]", $("editor")).find((el) => !el.validity.valid);
    if (invalid) {
      $("editorStatus").className = "risk";
      $("editorStatus").textContent =
        names[invalid.dataset.param] + " · " + invalid.min + " – " + invalid.max;
      return;
    }
    $("saveRig").disabled = false;
    $("editorStatus").className = "";
    $("editorStatus").textContent = L("도달성 확인 중", "Checking reach");
    const settings = read();
    s.config = settings;
    timer = setTimeout(async () => {
      try {
        const c = settings.case;
        const [proof, geo, info] = await Promise.all([
          api("inspect", { case: c, rig: settings.rig }),
          previews.get(c) || api("preview", { case: c }),
          world.localCases.includes(c) ? api("caseInfo", { case: c }) : null,
        ]);
        if (!active || id !== seq) return;
        previews.set(c, geo);
        show("ctNote", !!info);
        if (info)
          $("ctNote").textContent =
            L(
              "로컬 전용 · 공개 순위 제외 · 입력 해상도 ",
              "Local use · Excluded from public rankings · Voxel size ",
            ) +
            info.spacing_mm.map((v) => fmt(v, 2)).join(" × ") +
            " mm" +
            (info.clipped.length
              ? L(" · 잘린 라벨 ", " · Cropped labels ") + info.clipped.join(", ")
              : "");
        const ok = proof.status === "ok",
          cfg = settings.rig;
        const [x, y, z] = proof.start;
        const frame = {
          ...geo,
          pose: proof.pose,
          preview: true,
          fields: { y_mm: y, ct: proof.ct, goal: geo.goal },
          plan: [proof.start, proof.end],
          stats: {
            x,
            y,
            z,
            tool: "drill",
            tool_radius: cfg.diameter / 2,
            tool_aspect: cfg.shape === "oval" ? 1.3 : 1,
          },
          project: settings,
        };
        await s.view?.displayScene(frame);
        if (!active || id !== seq) return;
        $("sceneName").textContent = "UR5e  /  CT " + c;
        $("sceneStatus").textContent = L("시작 자세 · 미리보기", "Preview · Start pose");
        const status = ok
          ? L("진입 자세 도달 가능", "Entry pose reachable")
          : L("실행 불가", "Configuration blocked");
        $("proof").innerHTML =
          `<div><h3 class="row ${ok ? "ok" : "risk"}">${icon(ok ? "circle-check" : "triangle-alert")}${status}</h3>
      <p>${ok ? L("17개 위치의 역기구학과 로봇 자체 충돌, 시작 위치의 골 간섭을 검사했습니다. 작동 중 접촉은 실행 후 확인합니다.", "IK and self-contact checked at 17 poses. Bone clearance checked at the start. Inspect dynamic contact after the trial.") : reasons[proof.reason]}</p></div>
      ${definition([
        [L("시작 TCP", "Start TCP"), proof.start.map((n) => fmt(n, 1)).join(" / ") + " mm"],
        [L("최소 관절 여유", "Joint margin"), fmt(proof.joint_margin, 1) + "°"],
        [
          L("계획 / 실제 경계", "Planned / actual"),
          fmt(proof.limit + cfg.bias, 1) + " / " + fmt(proof.limit, 1) + " mm",
        ],
      ])}`;
        $("editorStatus").textContent = status;
        $("editorStatus").className = ok ? "ok" : "risk";
        $("create").disabled = !ok;
        $("proof").dataset.status = proof.status;
      } catch (err) {
        if (active && id === seq) {
          $("editorStatus").textContent = L("설정 오류", "Invalid settings");
          warn(err, schedule);
        }
      }
    }, 140);
  }
  for (const el of all("[data-param],[data-range]", $("editor"))) {
    el.oninput = () => {
      if (el.dataset.range) $("f-" + el.dataset.range).value = el.value;
      else if (el.validity.valid) $("r-" + el.dataset.param).value = el.value;
      schedule();
    };
  }
  for (const id of ["lag", "case", "shape", "policy"]) $(id).onchange = schedule;
  bind("milling", () => location.assign("/spine?lab=milling"));
  bind("saveRig", () => file("rig.json", read().rig));
  bind("loadRig", () => $("rigFile").click());
  $("rigFile").onchange = safe(async () => {
    const input = $("rigFile"),
      source = input.files[0];
    input.value = "";
    if (!source) return;
    if (source.size > 1024 * 1024) throw new Failure("size");
    let data;
    try {
      data = JSON.parse(await source.text());
    } catch {
      throw new Failure("invalid");
    }
    if (!active) return;
    const before = read();
    const fit = data?.format === "drillbench.material-fit/1";
    let next = data;
    if (fit) {
      if (data?.engine !== "atlas-l4-rig/1" || !["synthetic", "phantom"].includes(data.source))
        throw new Failure("invalid");
      const pars = data.selection?.parameters;
      if (!pars || !["stiffness", "resistance", "flow"].every((k) => Number.isFinite(pars[k])))
        throw new Failure("invalid");
      next = { ...before.rig, stiffness: pars.stiffness, resistance: pars.resistance, flow: pars.flow };
    }
    await api("inspect", { case: before.case, rig: next });
    if (!active) return;
    const changed = Object.keys(world.defaults).filter((k) => before.rig[k] !== next[k]);
    const display = (v) => (typeof v === "number" ? html(Number(fmt(v, 5))) : html(v));
    const changes = definition(
      changed.map((k) => [
        names[k] || L("형상", "Shape"),
        display(before.rig[k]) + " → " + display(next[k]),
      ]),
    );
    const body = fit
      ? fitReview(data, before.rig)
      : `<p>${L("현재 CT와 제어 정책은 유지합니다.", "The CT and controller stay unchanged.")}</p>`;
    const dialog = modal(
      fit ? L("물성 보정 검토", "Review material fit") : L("시험대 불러오기", "Load rig"),
      body +
        (changed.length
          ? changes
          : `<p class="note">${L("같은 설정입니다.", "Settings already match.")}</p>`) +
        `<div class="row dialogFoot">${btn("applyRig", "sliders-horizontal", L("설정에 적용", "Apply settings"), "primary")}</div>`,
      "large",
    );
    bind("applyRig", () => {
      dialog.close();
      if (!active) return;
      for (const k of Object.keys(world.bounds)) {
        $("f-" + k).value = next[k];
        $("r-" + k).value = next[k];
      }
      $("shape").value = next.shape;
      if (fit) $("panel-material").open = true;
      schedule();
      if (fit) $("panel-material").scrollIntoView({ block: "nearest" });
    });
  });
  for (const [key, [label, policy, patch]] of Object.entries(presets)) {
    bind("preset-" + key, () => {
      const next = { ...world.defaults, ...patch };
      for (const k of Object.keys(world.bounds)) {
        $("f-" + k).value = next[k];
        $("r-" + k).value = next[k];
      }
      $("policy").value = policy;
      $("shape").value = next.shape;
      s.view?.changeView(key === "tilted" ? "detail" : key === "guard" ? "cut" : "arm");
      schedule();
    });
  }
  for (const [key] of panels)
    $("panel-" + key).addEventListener("toggle", (e) => {
      if (!e.target.open || !active) return;
      if (key === "base") s.view?.changeView("arm");
      if (key === "line" || key === "guard") s.view?.changeView("cut");
    });
  bind("resetRig", () => {
    s.config = null;
    return editSetup(s);
  });
  bind("create", async () => {
    const cfg = read();
    if (await s.run({ ...cfg, view: cfg.policy === "rig_heat" ? "response" : "cut" })) s.config = null;
  });
  bind("cancelSetup", () => {
    s.config = null;
    return s.page(s.packet ? "sim" : "library");
  });
  schedule();
}

function fitReview(data, config) {
  const synthetic = data.source === "synthetic";
  const m = data.metrics?.validation,
    counts = data.counts?.validation;
  if (!m || !counts || !Number.isInteger(counts.cases) || !Number.isInteger(counts.points))
    throw new Failure("invalid");
  const match = Object.keys(world.defaults).every(
    (k) => ["resistance", "stiffness", "flow"].includes(k) || data.base?.[k] === config[k],
  );
  const cautions = [...(data.selection.ambiguous || []), ...(data.selection.at_limit || [])];
  const labels = {
    force_n: L("공구 반력 · N", "Reaction · N"),
    cut_mm3: L("골 제거량 · mm³", "Removal · mm³"),
    flow_au_s: L("색소 유량 · a.u./s", "Tracer · a.u./s"),
    ligament_n: L("인대 접촉력 · N", "Ligament · N"),
    tracking_mm: L("추종 오차 · mm", "Tracking error · mm"),
    nerve_mm: L("신경근 변위 · mm", "Nerve displacement · mm"),
  };
  return `<p class="${synthetic ? "warn" : "note"}">${synthetic ? L("합성 데이터로 연습한 보정입니다. 실측 정확도를 나타내지 않습니다.", "Synthetic exercise. No physical accuracy claim.") : L("입력자가 모사체로 분류한 데이터입니다. 실측 출처와 단위를 확인하세요.", "User-declared phantom input. Verify its provenance and units.")}</p>
  <h3>${L("별도 검증군", "Held-out validation")} · ${counts.cases} CT · ${counts.points} ${L("관측", "samples")}</h3>
  <div class="tableWrap"><table><thead><tr><th>${L("신호", "Signal")}</th><th>${L("보정 전", "Before")} RMSE</th><th>${L("보정 후", "After")} RMSE</th></tr></thead>
  <tbody>${Object.entries(m)
    .map(([k, item]) => {
      if (
        !Object.hasOwn(labels, k) ||
        !Number.isFinite(item?.baseline?.rmse) ||
        !Number.isFinite(item?.fitted?.rmse)
      )
        throw new Failure("invalid");
      return `<tr><th>${labels[k]}</th><td>${fmt(item.baseline.rmse, 4)}</td><td class="${item.fitted.rmse > item.baseline.rmse ? "warn" : "ok"}">${fmt(item.fitted.rmse, 4)}</td></tr>`;
    })
    .join("")}</tbody></table></div>
  ${match ? "" : `<p class="warn">${L("현재 설정이 보정에 사용한 설정과 다릅니다.", "This setup differs from the one used for fitting.")}</p>`}
  ${cautions.length ? `<p class="warn">${L("구분 불가 또는 탐색 한계", "Unresolved or at search limits")} · ${html(cautions.join(", "))}</p>` : ""}
  <p class="note">${L("물성 배수 3개만 현재 시험대에 적용합니다. 공개 평가 조건은 고정됩니다.", "Only three material multipliers will change. Public tracks stay fixed.")}</p>`;
}
