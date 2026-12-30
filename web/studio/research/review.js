import { L, lang, research, criterion } from "./locales.js";
import {
  $,
  all,
  btn,
  api,
  bind,
  modal,
  icon,
  time,
  fmt,
  show,
  png,
  file,
  definition,
  html,
  select,
  safe,
  busyButton,
} from "./ui.js";
export async function observe(s, first) {
  const f = s.packet,
    doc = s.doc();
  const labels = {
    rgb: L("가상 내시경", "Endoscope"),
    section: L("CT 축상 단면", "Axial CT"),
    depth: L("깊이", "Depth"),
    tags: L("조직 분류", "Labels"),
  };
  const d = modal(
    "CT " + f.case + " · " + time(f.tick),
    `
 <div class="row line sensorNav"><div class="chips">${Object.keys(labels)
   .map((k) => `<button data-channel="${k}">${labels[k]}</button>`)
   .join("")}</div>
 ${btn("imageFile", "download", "PNG", "small")}</div>
 <div class="sensorView"><img id="largeImage" alt="${labels[first]}" src="data:image/jpeg;base64,${first === "rgb" ? f.scope : f.section}"></div>
 <div id="imageCaption" class="note">${L("원본 채널 계산 중", "Rendering raw channels")}</div>
 <div class="row line"><small>${L("가상 관측 · 연구용", "Synthetic observation")}</small>${btn("calibrationJSON", "file-json", L("카메라 정보", "Calibration"), "small ghost")}</div>`,
    "large",
  );
  const controls = all("button", d).filter((b) => b.id !== "closeModal");
  select(d, "data-channel", first);
  controls.forEach((el) => (el.disabled = true));
  const result = await api("sensor", doc);
  if (!d.open || !$("largeImage")) return;
  controls.forEach((el) => (el.disabled = false));
  const notes = {
    rgb: L(
      "합성 RGB · 조직 표면, 부유물과 색소, 광학 효과 포함",
      "Synthetic RGB with surfaces, particulates, tracer and optics.",
    ),
    section: L(
      "팁을 지나는 단면입니다. 점선은 실제 경계와 편향된 계획 경계입니다. 공구와 혈관은 투영해 표시합니다.",
      "Section at tool Y. Dashes show the actual plane and any planning bias. Instrument and vessels are projected.",
    ),
    depth: L(
      "첫 표면의 축방향 깊이입니다. 표시는 10~60 mm 색상표, 저장은 16비트 PNG입니다. 픽셀값에 0.005 mm를 곱하며 0은 미검출입니다.",
      "Axial first-hit depth. Display uses a 10–60 mm colour scale. Download is 16-bit PNG at 0.005 mm per unit. Zero means no hit.",
    ),
    tags: L(
      "색소와 광학 효과를 적용하기 전 첫 표면입니다. PNG 원본에는 조직별 ID가 저장됩니다.",
      "The first mesh hit before fluid and optics. The raw PNG stores label IDs.",
    ),
  };
  function choose(k) {
    select(d, "data-channel", k);
    const img = $("largeImage");
    img.alt = labels[k];
    img.src = "data:image/png;base64," + (result[k + "Preview"] || result[k]);
    $("imageCaption").innerHTML =
      notes[k] +
      (k === "tags"
        ? `<div class="legend">${Object.entries(result.info.labels)
            .map(
              ([id, name]) =>
                `<span><i style="background:rgb(${result.info.colors[id]})"></i>${id} ${name}</span>`,
            )
            .join("")}</div>`
        : "");
    bind("imageFile", () => png("ct-" + f.case + "-t" + f.tick + "-" + k, result[k]));
  }
  all("[data-channel]", d).forEach((b) => (b.onclick = () => choose(b.dataset.channel)));
  bind("calibrationJSON", () => file("camera-" + f.case + "-" + f.tick + ".json", result.info));
  choose(first);
}
export function help() {
  const steps = [
    [
      L("시험대 설정", "Rig design"),
      L(
        "CT와 정책, 공구 규격, 진입축을 선택합니다. 진입 검사 결과를 확인하고 실험을 실행하세요. 처음 열리는 예제는 접촉을 유발하는 스트레스 시험입니다.",
        "Choose a CT, policy, tool and axis. Inspect reachability and run the trial. The opening example intentionally stresses tool contact.",
      ),
    ],
    [
      L("같은 시점의 관측", "Aligned views"),
      L(
        "3D를 드래그해 회전하고 휠로 확대합니다. Shift를 누른 채 드래그해 이동합니다. 내시경을 눌러 깊이·조직 분류 영상을 확인하세요. 점선은 경계와 이동 경로입니다.",
        "Drag to orbit, scroll to zoom and Shift-drag to pan. Open the endoscope for depth and label maps. Toggle the route to see boundary and path overlays.",
      ),
    ],
    [
      L("실패 시점과 분기", "Inspect and branch"),
      L(
        "이벤트나 그래프를 선택해 시점을 이동합니다. 경로 분기에서 적용할 명령과 시간을 고릅니다. 비교 경로는 주황색입니다. 100 ms 지연에서는 직전 요청이 적용됩니다.",
        "Choose an event or a point on the chart. Branch to replace requests for a chosen interval. Orange denotes the comparison path. At 100 ms lag the previous request executes.",
      ),
    ],
    [
      L("결과 해석", "Read results"),
      criterion +
        " " +
        L(
          "표시된 힘은 모형값이며 열과 색소는 가상 단위입니다. 실제 안전성이나 지혈 성능은 검증하지 않았습니다.",
          "Forces are model estimates. Heat and flow use model units. Clinical safety and haemostasis have not been validated.",
        ),
    ],
    [
      L("정책 평가", "Submit a policy"),
      L(
        "저장하면 이름으로 버전이 관리됩니다. 내보내기는 실험 단위입니다. 벤치마크에서는 조건을 조합하고, 리더보드에서는 같은 규격의 정책만 재실행합니다.",
        "Save named revisions or export experiment files. Benchmark supports custom conditions. Leaderboard evaluates fixed tracks only.",
      ),
    ],
  ];
  modal(
    L("Studio 사용 안내", "Studio guide"),
    steps.map(([t, p], i) => `<section><h3>${i + 1}. ${t}</h3><p>${p}</p></section>`).join("") +
      `<section>${definition([
        ["Space", L("재생 / 정지", "Play or pause")],
        ["← / →", L("0.1초 이동 · Shift로 1초 이동", "Step 0.1 s · Shift for 1 s")],
        ["Ctrl / ⌘ S", L("프로젝트 저장", "Save project")],
        [
          L("3D에 초점이 있을 때", "3D focus"),
          L("방향키 회전 · +/− 확대 · Home 초기화", "Arrows rotate · +/− zoom · Home resets"),
        ],
      ])}</section>`,
    "large",
  );
}
export async function about() {
  const env = await api("status");
  const d = modal(
    "DrillBench Studio · Research Edition",
    `<p>${research}</p>
 ${definition([
   [L("버전", "Version"), env.version],
   ["Engine", env.engine],
   ["Runtime", env.os + " " + env.arch + " · Python " + env.python],
   ["MuJoCo / NumPy", env.mujoco + " / " + env.numpy],
   ["Warp", env.device || "—"],
   ["VerSe", env.ct + " CT"],
   [L("로컬 CT", "Local CT"), env.local_ct],
   [L("시뮬레이션 / 명령", "Simulation / commands"), "500 Hz / 10 Hz"],
   [L("남은 디스크", "Free disk"), fmt(env.free / 2 ** 30, 1) + " GiB"],
   ["Cosmos-H Transfer", L("향후 검증 예정 · 미연결", "Planned · disconnected")],
 ])}
 <section><h3>${L("출처", "Attribution")}</h3>
 <p>VerSe 2020 · <a href="https://github.com/anjany/verse#license" rel="noopener noreferrer" target="_blank">CC BY-SA 4.0</a> · ${L("좌표 변환, 자르기, 표면화, 절삭과 재료 모사", "Resampled and cropped, surfaced, modified and simulated")}.</p>
 <p>${["UR5e", "THREE", "LUCIDE"].map((v) => `<a href="/${v}-LICENSE" target="_blank" rel="noopener">${v}</a>`).join(" · ")} · <a href="/classic" target="_blank" rel="noopener">Studio 0.15</a></p></section>
 <div class="dialogFoot row">${btn("diagnostic", "download", L("환경 진단 JSON", "Diagnostics JSON"))}</div>`,
  );
  bind("diagnostic", () => file("drillbench-system.json", env));
}
