// Paired 500 Hz diagnostic. The alternative is never inserted into a project.
import { L } from "./locales.js";
import { $, bind, api, file, busyButton, fmt, show, btn } from "./ui.js";

function render(response) {
  const { report: r, series: a } = response,
    b = r.alternative;
  const mm = (x) => fmt(x, 4);
  const units = [
    [L("기구 간섭 · 표본 수", "Overlap samples"), "guard_samples", 0],
    [L("최대 반력 · N", "Peak load · N"), "peak_n", 4],
    [L("보호 조직 하중 · N", "Protected load · N"), "peak_protected_n", 4],
    [L("골 제거량 · mm³", "Bone removed · mm³"), "cut_mm3", 4],
    [L("경계 초과 · mm³", "Overrun · mm³"), "spill_mm3", 4],
    [L("최대 추종 오차 · mm", "Tracking error · mm"), "tracking_mm", 4],
  ];
  const table = `<table class="retractTable contactTable">
    <thead><tr><th scope="col">${L("측정값", "Measurement")}</th>
    <th scope="col">${L("원본", "Reference")}</th><th scope="col">${L("반력 적용", "With contact")}</th><th scope="col">Δ</th></tr></thead>
    <tbody>${units
      .map(([label, k, d]) => {
        const delta = b[k] - r.reference[k];
        const change = Number(fmt(delta, d));
        return `<tr><th scope="row">${label}</th><td>${fmt(r.reference[k], d)}</td><td>${fmt(b[k], d)}</td><td class="${change ? "warn" : ""}">${change > 0 ? "+" : ""}${fmt(change, d)}</td></tr>`;
      })
      .join("")}</tbody></table>`;
  const metrics = [
    [L("최대 추가 반력", "Peak extra force"), mm(r.peak_contact_n) + " N"],
    [L("추가 모멘트", "Peak moment"), fmt(r.peak_contact_moment_nm * 1000, 3) + " N·mm"],
    [L("최대 끝 위치 차이", "Max tip shift"), mm(r.peak_tip_delta_mm * 1000) + " µm"],
  ];
  const name = "contact-" + r.case + "-" + r.density_n_mm4;
  $("contactOutput").innerHTML =
    `<div id="contactSummary" data-density="${r.density_n_mm4}" class="waveStats">${metrics.map(([k, v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("")}</div>
    <div class="wavePanel retractPlot">
    <div class="row contactRead"><strong class="ok" id="loadRead"></strong><strong class="warn" id="deltaRead"></strong><small id="contactTime"></small></div>
    <svg id="contactPlot" viewBox="0 0 640 162" preserveAspectRatio="none" role="img" aria-label="${L("추가 반력과 공구 끝 변위 차이", "Additional reaction and tip shift")}"></svg>
    <input id="contactIndex" type="range" aria-label="${L("접촉 시각", "Contact time")}">
    <div class="row line waveLegend"><span id="contactMin"></span>
      ${btn("contactSpan", "zoom-in", L("전체 구간", "Full trace"), "small ghost")}<span id="contactMax"></span></div>
    </div>
    ${table}
    <p class="note">${L("같은 105개 요청에서 잔여골과 기구 축·탐침의 반력과 모멘트를 다음 2 ms에 적용합니다. 수치 실험용이며 순위에서 제외됩니다.", "Identical 105 requests. The extra shaft or probe wrench on mutable stock acts on the next 2 ms step. Experimental and excluded from standings.")}</p>
    <div class="row dialogFoot">${btn("contactCsv", "download", "CSV", "ghost")}${btn("contactData", "file-json", "JSON")}</div>`;
  const plot = $("contactPlot"),
    slider = $("contactIndex"),
    sec = (i) => fmt(a.time_s[i], 3) + " s";
  const first = r.first_contact_sample;
  let cursor = r.peak_contact_sample ?? first,
    full = false,
    lo,
    hi;
  const x = (i) => (640 * (i - lo)) / (hi - lo);
  function readout(t) {
    cursor = Math.max(lo, Math.min(hi, Math.round(t)));
    slider.value = cursor;
    $("loadRead").textContent = L("추가 반력 ", "Force ") + mm(a.contact_n[cursor]) + " N";
    $("deltaRead").textContent =
      L("끝 위치 차이 ", "Tip shift ") + mm(1000 * a.tip_delta_mm[cursor]) + " µm";
    $("contactTime").textContent = sec(cursor);
    $("contactMark").setAttribute("transform", "translate(" + x(cursor) + " 0)");
  }
  function draw() {
    lo = full ? 0 : Math.max(0, first - 40);
    hi = full
      ? 5250
      : Math.min(
          5250,
          Math.max(
            first + 100,
            a.b_guard.lastIndexOf(true) + 55,
            (r.peak_tip_delta_sample ?? first) + 40,
          ),
        );
    slider.min = lo;
    slider.max = hi;
    $("contactMin").textContent = sec(lo);
    $("contactMax").textContent = sec(hi);
    const panels = (v, base, max, color) => {
      const y = (u) => base - (max ? u / max : 0) * 62;
      const path = v
        .slice(lo, hi + 1)
        .map((u, i) => fmt(x(i + lo)) + "," + fmt(y(u)))
        .join(" ");
      return `<path d="M0,${base}H640 M0,${base - 62}H640" class="gridLine"/><polyline points="${path}" stroke="${color}" fill="none" stroke-width="2"/>`;
    };
    plot.innerHTML =
      panels(a.contact_n, 74, r.peak_contact_n, "var(--trace)") +
      panels(a.tip_delta_mm, 154, r.peak_tip_delta_mm, "var(--amber)") +
      `<path d="M${x(first)},0v160" stroke="var(--quiet)" stroke-dasharray="4 4"/><path id="contactMark" d="M0 0V162" stroke="var(--text)"/>`;
    readout(cursor);
  }
  slider.oninput = () => readout(Number(slider.value));
  const move = (e) => {
    const rect = plot.getBoundingClientRect();
    readout(lo + ((hi - lo) * (e.clientX - rect.left)) / rect.width);
  };
  plot.onpointerdown = (e) => {
    plot.setPointerCapture(e.pointerId);
    move(e);
  };
  plot.onpointermove = (e) => {
    if (plot.hasPointerCapture(e.pointerId)) move(e);
  };
  bind("contactSpan", () => {
    full = !full;
    $("contactSpan").textContent = full
      ? L("접촉 확대", "Zoom to contact")
      : L("전체 구간", "Full trace");
    draw();
  });
  bind("contactCsv", async () => {
    const rows = a.time_s.map((_, i) => Object.fromEntries(Object.keys(a).map((k) => [k, a[k][i]])));
    (await import("./export.js")).csv(name, rows, false);
  });
  bind("contactData", () => file(name + ".json", r));
  draw();
}

export async function explore(doc, dialog) {
  const view = $("contactView");
  show("waveTrace", false);
  show("contactView", true);
  view.innerHTML = `<div class="row line contactToolbar">
    ${btn("contactBack", "arrow-left", L("파형", "Trace"), "small ghost")}
    <label for="contactDensity">${L("가정 강성 밀도", "Trial stiffness density")} · N/mm⁴</label>
    <select id="contactDensity">${[0, 2.7, 27, 81].map((x) => `<option ${x === 27 ? "selected" : ""} value="${x}">${x}</option>`).join("")}</select>
    ${btn("runContact", "play", L("비교 실행", "Compare"), "small primary")}</div>
    <div id="contactOutput" aria-live="polite"></div>`;
  const density = $("contactDensity"),
    output = $("contactOutput");
  const idle = L("설정을 선택하고 비교를 실행하세요.", "Choose a setting and run the comparison.");
  density.onchange = () => {
    output.textContent = idle;
  };
  const back = $("contactBack");
  bind("contactBack", () => {
    show("contactView", false);
    view.replaceChildren();
    show("waveTrace", true);
    $("waveContact").focus();
  });
  const compare = busyButton($("runContact"), async () => {
    density.disabled = true;
    output.textContent = L(
      "같은 명령으로 두 경로를 재생합니다…",
      "Replaying the same requests on both paths…",
    );
    try {
      const result = await api("contact", { document: doc, density: Number(density.value) });
      if (dialog.open && output.isConnected) render(result);
    } catch (error) {
      output.textContent = idle;
      throw error;
    } finally {
      density.disabled = false;
    }
  });
  $("runContact").onclick = compare;
  dialog.scrollTop = 0;
  back.focus({ preventScroll: true });
  await compare();
}
