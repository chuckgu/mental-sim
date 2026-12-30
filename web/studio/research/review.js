import { L, lang, research, criterion, actions, tools } from "./locales.js";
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
   ["VerSe", env.ct + " / " + env.total_ct + " CT"],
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

export async function mechanics(s) {
  const doc = s.doc(),
    f = s.packet;
  const d = modal(
    L("기계 반응 · 500 Hz", "Mechanics · 500 Hz"),
    `<p id="waveWait" class="row" role="status">${icon("loader-circle", 18)} ${L("5,251개 시점의 역학 상태를 다시 계산합니다", "Replaying 5,251 mechanical samples")}</p>`,
    "large",
  );
  const root = $("waveWait").parentElement;
  const { summary: m, series: a, contact } = await api("mechanics", { document: doc });
  if (!d.open || !root.isConnected) return;
  const signals = {
    force_n: [L("공구 반력", "Reaction"), "N"],
    bone_n: [L("골 반력", "Bone reaction"), "N"],
    tissue_n: [L("연부조직 반력", "Soft tissue reaction"), "N"],
    ligament_n: [L("인대 접촉", "Ligament load"), "N"],
    protected_n: [L("보호 조직", "Protected load"), "N"],
    tracking_mm: [L("위치 오차", "Position error"), "mm"],
    guard_overlap: [L("기구 간섭", "Tool overlap"), ""],
    clearance_mm: [L("기준면 간격", "Clearance"), "mm"],
    cut_mm3: [L("골 제거량", "Bone removed"), "mm³"],
    overrun_mm3: [L("경계 초과", "Overrun"), "mm³"],
  };
  const peak = Math.round(m.peak_time_s * 500);
  let index = peak,
    start = 0,
    end = 5250,
    key = "force_n",
    zoom = false;
  root.innerHTML = `<div id="waveTrace"><div class="waveStats">
    <div><span>${L("최대 반력", "Peak load")} · 500 Hz</span><strong class="ok">${fmt(m.peak_n, 3)} N</strong></div>
    <div><span>${L("명령 시점 최대", "Sampled peak")} · 10 Hz</span><strong>${fmt(m.observed_10hz_peak_n, 3)} N</strong></div>
    <div><span>${L("두 최대값 차이", "Peak difference")}</span><strong class="warn">${fmt(m.peak_missed_n, 3)} N</strong></div>
  </div>
  <div class="row line waveBar"><select id="waveMetric" aria-label="${L("파형 지표", "Signal")}">
  ${Object.entries(signals)
    .map(([k, [v]]) => `<option value="${k}">${v}</option>`)
    .join("")}</select>
  <div class="row quickWaves">${m.guard_overlap_samples ? btn("toOverlap", "triangle-alert", L("첫 간섭", "First overlap"), "small ghost risk") : ""}${btn("toPlane", "crosshair", L("최소 간격", "Min gap") + " " + fmt(m.min_tool_clearance_mm, 3) + " mm", "small ghost " + (m.min_tool_clearance_mm < 0 ? "risk" : "ok"))} ${btn("toPeak", "activity", L("최대 반력", "Peak"), "small ghost")} ${btn("waveZoom", "zoom-in", L("0.6초 확대", "Zoom 0.6 s"), "small")}</div></div>
  <div class="wavePanel">
    <div class="row line waveHead"><span id="waveRead"></span><span id="waveTime"></span></div>
    <svg id="wavePlot" role="img" aria-label="${L("500 Hz 파형과 10 Hz 표본", "500 Hz trace and 10 Hz samples")}" viewBox="0 0 640 182" preserveAspectRatio="none"></svg>
    <input type="range" id="waveIndex" min="0" max="5250" step="1" aria-label="${L("2 ms 단위로 이동", "Move in 2 ms steps")}">
    <div class="row line waveLegend"><span id="waveMin"></span><span><i>━</i> 500 Hz　<b>●</b> 10 Hz</span><span id="waveMax"></span></div>
  </div><div id="waveValues"></div>
  <p class="note">${L("조직 반력은 4 ms마다 갱신합니다. 힘은 벡터의 크기입니다. 선택 시점 직후의 100 ms 단위 영상으로 이동할 수 있습니다.", "Tissue reactions update every 4 ms. Force channels show vector magnitudes. Frame review uses the next available 100 ms sample.")}</p>
  <div class="row dialogFoot waveActions">${btn("waveCSV", "download", "CSV", "ghost")}
${contact ? btn("waveContact", "activity", L("축·탐침 반력 비교", "Stock reaction")) : ""}
${btn("waveJump", "arrow-up-right", L("100 ms 화면", "100 ms frame"))}
${btn("waveInspect", "scan-line", L("선택 시점 보기 · 2 ms", "Inspect at 2 ms"), "primary")}</div></div>
<div id="instantView" hidden></div><div id="contactView" hidden></div>`;
  const plot = $("wavePlot"),
    cursor = $("waveIndex");
  const t = (i) => fmt(i / 500, 3) + " s";
  function selectIndex(i) {
    index = Math.max(start, Math.min(end, Math.round(i)));
    cursor.value = index;
    $("waveTime").textContent = t(index);
    $("waveRead").textContent =
      key === "guard_overlap"
        ? a[key][index]
          ? L("간섭 감지", "Overlap detected")
          : L("간섭 없음", "No overlap")
        : fmt(a[key][index], 3) + " " + signals[key][1];
    const x = ((index - start) / (end - start)) * 640;
    $("waveMark").setAttribute("transform", "translate(" + x + " 0)");
    $("waveValues").innerHTML = definition([
      [
        L("골 반력 / 연부조직", "Bone / tissue"),
        fmt(a.bone_n[index], 3) + " / " + fmt(a.tissue_n[index], 3) + " N",
      ],
      [L("추종 오차", "Tracking error"), fmt(a.tracking_mm[index], 3) + " mm"],
      [L("이동할 영상", "Review frame"), time(Math.ceil(index / 50))],
    ]);
  }
  function draw() {
    start = zoom ? Math.max(0, Math.min(index - 150, 4950)) : 0;
    end = zoom ? start + 300 : 5250;
    cursor.min = start;
    cursor.max = end;
    const v = a[key],
      visible = v.slice(start, end + 1);
    const hi = Math.max(1e-7, ...visible),
      lo = Math.min(0, ...visible);
    const x = (i) => (640 * (i - start)) / (end - start),
      y = (value) => 170 - (159 * (value - lo)) / (hi - lo);
    let points = [],
      dots = [];
    for (let i = start; i <= end; i++) {
      const px = fmt(x(i), 3),
        py = fmt(y(v[i]), 2);
      points.push(px + "," + py);
      if (i % 50 === 0) dots.push(`<circle cx="${px}" cy="${py}" r="${zoom ? 4 : 1.9}"/>`);
    }
    plot.innerHTML = `${[11, 50, 90, 130, 170].map((v) => `<path class="gridLine" d="M0 ${v}H640"/>`).join("")}
      <line x1="0" x2="640" y1="${y(0)}" y2="${y(0)}" stroke="var(--tick)"/>
      <polyline class="signalLine" points="${points.join(" ")}"/>
      <g fill="var(--amber)">${dots.join("")}</g>
      <g id="waveMark"><path d="M0 0V182" stroke="var(--text)"/><path d="M-4 0H4L0 7z" fill="var(--text)"/></g>`;
    $("waveMin").textContent = t(start);
    $("waveMax").textContent = t(end);
    selectIndex(index);
  }
  cursor.oninput = () => selectIndex(Number(cursor.value));
  plot.onpointerdown = (e) => {
    plot.setPointerCapture(e.pointerId);
    move(e);
  };
  plot.onpointermove = (e) => {
    if (plot.hasPointerCapture(e.pointerId)) move(e);
  };
  function move(e) {
    const box = plot.getBoundingClientRect();
    selectIndex(start + ((end - start) * (e.clientX - box.left)) / box.width);
  }
  $("waveMetric").onchange = () => {
    key = $("waveMetric").value;
    draw();
  };
  if (m.guard_overlap_samples)
    bind("toOverlap", () => {
      key = "guard_overlap";
      index = a.guard_overlap.indexOf(true);
      $("waveMetric").value = key;
      zoom = true;
      draw();
      $("waveZoom").textContent = L("전체 구간", "Full trace");
    });
  bind("toPlane", () => {
    key = "clearance_mm";
    index = a.clearance_mm.indexOf(m.min_tool_clearance_mm);
    $("waveMetric").value = key;
    draw();
  });
  bind("toPeak", () => {
    index = peak;
    key = "force_n";
    $("waveMetric").value = key;
    draw();
  });
  bind("waveZoom", () => {
    zoom = !zoom;
    $("waveZoom").textContent = zoom ? L("전체 구간", "Full trace") : L("0.6초 확대", "Zoom 0.6 s");
    draw();
  });
  const inspect = async (sample, fromPlot = false) => {
    const viewAtStart = $("instantView");
    const snap = await api("instant", { document: doc, sample });
    if (!d.open || !root.isConnected || (fromPlot ? index !== sample : viewAtStart.hidden)) return;
    index = sample;
    const c = snap.meta,
      overlap = c.witnesses[0],
      view = $("instantView");
    const yes = L("감지", "Detected"),
      no = L("없음", "None");
    const oname = tools[c.tool],
      coords = (v) => v.map((x) => fmt(x, 3)).join("  ");
    const witness = overlap
      ? [
          overlap.component === "shaft" ? L("기구 축", "Shaft") : L("기구 끝", "Head"),
          overlap.source === "stock"
            ? L("절삭 영역 잔여골", "Remaining stock")
            : L("고정 골", "Fixed bone"),
          L(
            c.witness_count + "개 표본",
            c.witness_count + " centre" + (c.witness_count === 1 ? "" : "s"),
          ),
        ].join(" · ")
      : "";
    const n = c.section_size;
    const within = overlap?.section_px.every((x) => x >= 0 && x < n);
    const marker = within
      ? `<svg viewBox="0 0 ${n} ${n}" aria-hidden="true">
      <g transform="translate(${overlap.section_px[0] + 0.5} ${overlap.section_px[1] + 0.5})">
        <circle r="15" fill="none" stroke="#310814" stroke-width="8"/><circle r="15" fill="none" stroke="#ff6263" stroke-width="5"/>
        <circle r="3.8" fill="#ffe0de" stroke="#71141d" stroke-width="2"/>
      </g></svg>`
      : "";
    const name = "ct-" + f.case + "-s" + sample;
    show("waveTrace", false);
    show("instantView", true);
    view.innerHTML = `<div class="row line instantTop">
      ${btn("instantBack", "arrow-left", L("파형", "Trace"), "small ghost")}
      <div class="row">
      ${btn("instantPrev", "chevron-left", "2 ms", "small", sample === 0 ? "disabled" : "")}
      <strong id="instantTime">${t(sample)}</strong>
      ${btn("instantNext", "chevron-right", "2 ms", "small", sample === 5250 ? "disabled" : "")}
      </div></div>
      <div id="instantImages">${[
        ["rgb", L("가상 내시경", "Endoscope")],
        ["section", L("CT 축상 단면", "Axial CT")],
      ]
        .map(
          ([channel, label]) => `
      <figure><div class="instantChannel"><img src="data:image/png;base64,${snap[channel]}" alt="${label} · ${t(sample)}">${channel === "section" ? marker : ""}</div>
      <figcaption class="row line"><span>${label}</span>${btn("save-" + channel, "download", "PNG", "small ghost", 'aria-label="' + label + ' PNG"')}</figcaption></figure>`,
        )
        .join("")}
      </div>
      ${
        c.guard_overlap
          ? `<div class="instantAlert" role="status">
      <strong>${icon("triangle-alert")} ${L("기구 간섭", "Tool overlap")}　${html(witness)}</strong>
      <span>${overlap ? L("첫 표본 좌표", "First centre") + "　" + coords(overlap.xyz_mm) + " mm" + (within ? L("　·　단면 투영 ΔY ", "　·　Projection ΔY ") + fmt(overlap.offset_y_mm, 3) + " mm" : L(" · 화면 밖", " · Outside frame")) : L("축 각도 범위 초과", "Axis outside guard domain")}</span></div>`
          : ""
      }
      ${definition([
        [
          L("기구 · 요청 → 적용", "Tool · Requested → applied"),
          oname + " · " + actions[c.request] + " → " + actions[c.applied],
        ],
        [
          L("목표 / 실제 자세의 간섭", "Target / actual overlap"),
          (c.commanded_overlap ? yes : no) + " / " + (c.guard_overlap ? yes : no),
        ],
        [L("끝 위치 XYZ", "Tip XYZ"), coords(c.tip_mm) + " mm"],
        [
          L("추종 오차 / 기준면 간격", "Tracking error / gap"),
          fmt(c.tracking_mm, 3) + " / " + fmt(c.clearance_mm, 3) + " mm",
        ],
        [
          L("반력 / 보호 조직 하중", "Reaction / protected load"),
          fmt(Math.hypot(...c.force_n), 3) + " / " + fmt(c.protected_n, 3) + " N",
        ],
        [
          L("조직 / 유체 갱신 시각", "Tissue / flow update"),
          t(c.tissue_sample) + " / " + fmt(c.flow_time_s, 3) + " s",
        ],
      ])}
      <p class="note">${L("실제 자세는 시뮬레이터에서 측정한 값입니다. 간섭은 골 표본과 기구의 겹침을 뜻합니다.", "Actual pose is measured in simulation. Overlap tests discrete bone centres against tool geometry.")}</p>
      <div class="row dialogFoot">${btn("instantData", "file-json", "JSON")} ${btn("instantJump", "arrow-up-right", L("연결 화면", "Review frame") + " · " + time(c.step), "primary")}</div>`;
    d.scrollTop = 0;
    $("instantBack").focus({ preventScroll: true });
    bind("instantBack", () => {
      show("instantView", false);
      view.replaceChildren();
      show("waveTrace", true);
      draw();
      $("waveInspect").focus();
    });
    for (const [id, change] of [
      ["instantPrev", -1],
      ["instantNext", 1],
    ]) {
      const button = $(id);
      button.setAttribute(
        "aria-label",
        L(change < 0 ? "2 ms 이전" : "2 ms 다음", change < 0 ? "Back 2 ms" : "Forward 2 ms"),
      );
      button.onclick = busyButton(button, async () => {
        const other = $(change < 0 ? "instantNext" : "instantPrev"),
          was = other.disabled;
        other.disabled = true;
        try {
          await inspect(sample + change);
        } finally {
          other.disabled = was;
        }
      });
    }
    bind("instantData", () => file(name + ".json", c));
    for (const channel of ["rgb", "section"])
      bind("save-" + channel, () => png(name + "-" + channel, snap[channel]));
    bind("instantJump", async () => {
      d.close();
      await s.seek(c.step);
    });
  };
  $("waveInspect").onclick = busyButton($("waveInspect"), () => inspect(index, true));
  if (contact)
    bind("waveContact", async () => {
      const { explore } = await import("./contact.js");
      if (d.open && root.isConnected) await explore(doc, d);
    });
  bind("waveCSV", async () => {
    const rows = a.time_s.map((_, i) => Object.fromEntries(Object.keys(a).map((k) => [k, a[k][i]])));
    (await import("./export.js")).csv(
      "mechanics-" + f.case + "-" + doc.project.paths[doc.index].digest.slice(0, 8),
      rows,
      false,
    );
  });
  bind("waveJump", async () => {
    d.close();
    await s.seek(Math.ceil(index / 50));
  });
  draw();
}
