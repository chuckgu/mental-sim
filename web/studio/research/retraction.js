import { L, actions } from "./locales.js";
import { $, bind, api, file, busyButton, fmt, time, modal, btn, options, letter } from "./ui.js";

const outcomes = {
  prevented: L("원본에서 발생한 위반이 사라졌습니다", "The retraction avoided the original violation"),
  persisted: L("후퇴 경로에서도 위반이 발생했습니다", "A violation remains on the retraction path"),
  missed: L("감시 조건이 위반을 놓쳤습니다", "The rule missed a violation"),
  introduced: L("후퇴 경로에서 새 위반이 발생했습니다", "A new violation occurred after retraction"),
  unchanged: L("후퇴 지시와 위반 모두 없었습니다", "No trigger and no violation"),
  unnecessary: L("원본에 위반이 없었지만 후퇴했습니다", "The original path had no violation"),
};
const events = {
  crossing: L("기준면 통과", "Plane crossing"),
  guard: L("공구 간섭", "Guard overlap"),
  ligament: L("드릴·인대 접촉", "Burr contact"),
  spill: L("골 경계 초과", "Overrun"),
  protected: L("보호 조직 하중", "Protected load"),
};
const reasons = {
  manual: L("직접 지정", "Manual"),
  clearance: L("진입 여유 부족", "Clearance budget"),
  load: L("하중 경보", "Load alert"),
};
const sec = (x) => (x == null ? "—" : fmt(x, 3) + " s");

function curve({ original: a, alternative: b }, r) {
  const pivot = Math.round((r.response?.issued_s ?? r.before.first_event_s ?? 5.25) * 500);
  // A 1.4 s inspection window keeps the lag interval and the zero line visible.
  const start = Math.max(0, Math.min(a.length - 701, pivot - 300)),
    end = start + 700;
  const both = a.slice(start, end + 1).concat(b.slice(start, end + 1));
  const low = Math.min(-0.1, ...both),
    high = Math.max(0.1, ...both);
  const x = (i) => 52 + ((i - start) * 595) / (end - start),
    y = (v) => 146 - (128 * (v - low)) / (high - low);
  const line = (arr, color, dash) =>
    `<polyline points="${arr
      .slice(start, end + 1)
      .map((v, i) => fmt(x(start + i)) + "," + fmt(y(v)))
      .join(" ")}" stroke="${color}" stroke-dasharray="${dash}" fill="none" stroke-width="2.6"/>`;
  const mark = r.response
    ? `<rect x="${x(pivot)}" y="10" width="${x(Math.min(end, pivot + r.lag_ms / 2)) - x(pivot)}" height="142" fill="var(--amber)" opacity=".11"/><path d="M${x(pivot)},9v144" stroke="var(--amber)" stroke-width="1.3" stroke-dasharray="4 3"/>`
    : "";
  const title = L("공구와 기준면 사이의 거리", "Tool clearance from the reference plane");
  return `<div class="wavePanel retractPlot"><div class="row">
    <strong>${title} · mm</strong><small>500 Hz</small></div>
    <svg viewBox="-45 0 708 190" role="img" aria-label="${title}" fill="var(--muted)">
    ${[high, (low + high) / 2, low].map((v) => `<text x="42" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text><path d="M52,${y(v)}h595" stroke="var(--line)"/>`).join("")}
    ${[start, start + 175, start + 350, start + 525, end].map((i) => `<text x="${x(i)}" y="178" text-anchor="${i === start ? "start" : i === end ? "end" : "middle"}">${fmt(i / 500)} s</text>`).join("")}
    <path d="M52,${y(0)}h595" stroke="var(--red)" stroke-width="1.6" stroke-dasharray="7 4"/>
    ${mark}
    ${line(a, "var(--quiet)", "none")}
    ${r.decision ? line(b, "var(--trace)", "6 3") : ""}
    </svg><div class="row retractKey"><span>━ ${L("원본", "Original")}</span>
    ${r.decision ? `<span>┅ ${L("후퇴 경로", "Retraction")}</span><span>┊ ${L("후퇴 요청", "Requested")}</span>` : ""}
    <span>┄ ${L("기준면 0 mm", "Plane 0 mm")}</span></div></div>`;
}

function render(result) {
  const r = result.report,
    t = r.response,
    d = r.decision;
  const alert = r.after.violation ? "risk" : r.outcome === "unnecessary" ? "warn" : "ok";
  const head = t ? d.reasons.map((k) => reasons[k]).join(" + ") : L("후퇴 지시 없음", "No retraction");
  const notes = [];
  if (!r.bound_contains_bias)
    notes.push(
      L(
        "설정한 오차 범위가 시험대의 위치 오차보다 작습니다.",
        "The configured bound excludes the simulated registration error.",
      ),
    );
  if (r.qualification_lost)
    notes.push(
      L(
        "원본이 통과한 정밀 기준을 후퇴 경로에서 충족하지 못했습니다.",
        "The retraction lost a precision pass.",
      ),
    );
  if (t?.occurred_before_request)
    notes.push(
      L("지시 이전에 이미 위반이 기록됐습니다.", "A violation was recorded by the time of the request."),
    );
  if (t?.occurred_in_queue)
    notes.push(
      L(
        "대기 중이던 명령이 실행되는 동안 위반이 발생했습니다.",
        "A violation occurred during the queued request.",
      ),
    );
  if (t && t.applies_s == null)
    notes.push(
      L(
        "실험 종료 전에 후퇴가 적용되지 않았습니다.",
        "The request did not reach the tool within this run.",
      ),
    );
  const rows = [
    [L("최소 간격", "Minimum clearance"), (v) => fmt(v.clearance_mm, 3) + " mm"],
    [
      L("최초 위반", "First violation"),
      (v) =>
        v.first_event_s == null
          ? "—"
          : events[Object.keys(v.first_events_s).find((k) => v.first_events_s[k] === v.first_event_s)] +
            " " +
            sec(v.first_event_s),
    ],
    [L("목표 제거율 ≥95%", "Coverage ≥95%"), (v) => fmt(v.coverage_pct, 1) + "%"],
    [L("경계 초과", "Overrun"), (v) => fmt(v.spill_mm3, 3) + " mm³"],
    [L("최대 반력", "Peak load"), (v) => fmt(v.peak_n, 3) + " N"],
    [
      L("정밀 기준", "Precision criteria"),
      (v) => (v.qualified ? L("통과", "Pass") : L("미충족", "Fail")),
    ],
  ];
  return `<div class="retractSummary"><strong class="${alert}">${outcomes[r.outcome]}</strong>
    <div>${head}${d ? " · " + L("대체 명령", "Override") + " " + actions[d.proposal] + " → " + actions.lift : ""}${d?.queued ? " · " + L("대기", "Queued") + " " + actions[d.queued] : ""}</div>
    ${notes.length ? `<div class="warn">${notes.join(" ")}</div>` : ""}</div>
    ${
      t
        ? `<div class="waveStats retractStats">
    <div><span>${L("후퇴 요청", "Request")}</span><strong>${sec(t.issued_s)}</strong></div>
    <div><span>${L("후퇴 적용", "Application")}</span><strong>${sec(t.applies_s)}</strong></div>
    <div><span>${L("요청 후 추가 진입", "Further descent")}</span><strong>${fmt(t.further_advance_mm, 3)} mm</strong></div>
    <div><span>${L("요청 후 추가 절삭", "Further removal")}</span><strong>${fmt(t.extra_cut_mm3, 3)} mm³</strong></div>
    </div>`
        : ""
    }
    <div class="retractDetails">${curve(result.clearance, r)}
    <table class="retractTable"><thead><tr><th scope="col">${L("전체 10.5초", "Full 10.5 s")}</th><th scope="col">${L("원본", "Original")}</th><th scope="col">${t ? L("후퇴", "Retracted") : L("동일 경로", "Unchanged")}</th></tr></thead>
    <tbody>${rows.map(([name, fn]) => `<tr><th scope="row">${name}</th><td>${fn(r.before)}</td><td>${fn(r.after)}</td></tr>`).join("")}</tbody></table></div>
    <div class="dialogFoot row">
    ${btn("saveRetraction", "download", L("검산 결과 JSON", "Evidence JSON"), "flat")}
    ${t ? btn("openRetraction", "git-branch", L("두 경로 비교", "Compare paths"), "primary") : ""}
    </div>`;
}

export function reviewRetraction(s) {
  const doc = s.doc(),
    p = doc.project;
  if (!p.rig) return;
  const rules = [
    ["clearance", L("위치 오차 범위", "Clearance bound")],
    ["load", L("하중 경보", "Load alert")],
    ["either", L("두 조건 중 하나", "Either condition")],
    ["manual", L("지정한 시점", "Chosen time")],
  ];
  const full = p.paths.length >= world.maxPaths;
  const d = modal(
    L("후퇴 검산", "Retraction test") + " · CT " + p.case + " / " + letter(doc.index),
    `<p class="note">${L("원본과 후퇴 경로를 끝까지 재계산합니다. 후퇴 지시는 이후 명령을 모두 바꾸며 대기 중인 명령은 그대로 적용됩니다.", "Both paths run to the end. Retraction replaces future requests and preserves the pending action.")}</p>
    <div class="row retractForm">
    <label>${L("후퇴 조건", "Trigger")}<select id="retractRule">${options(rules, "clearance")}</select></label>
    <label id="pickRetraction" hidden>${L("요청 시점", "Request at")}<select id="atRetraction">${options(
      Array.from({ length: world.steps }, (_, i) => [i, time(i)]),
      Math.min(doc.tick, world.steps - 1),
    )}</select></label>
    ${btn("checkRetraction", "activity", L("검산 실행", "Run test"), "primary")}
    </div>
    <p class="note" id="triggerHelp"></p>
    <div id="retractResult" aria-live="polite"></div>`,
    "xl retractDialog",
  );
  const submit = $("checkRetraction"),
    mode = $("retractRule"),
    at = $("atRetraction"),
    result = $("retractResult");
  function reset() {
    result.replaceChildren();
    $("pickRetraction").hidden = mode.value !== "manual";
    const lines = [L("명령 지연 ", "Lag ") + p.lag * 100 + " ms"];
    if (["clearance", "either"].includes(mode.value))
      lines.push(L("위치 오차 범위 ±", "Error bound ±") + fmt(p.rig.uncertainty, 1) + " mm");
    if (["load", "either"].includes(mode.value))
      lines.push(L("누적 최대 반력 ≥ ", "Peak load ≥ ") + fmt(p.rig.load_limit, 1) + " N");
    if (mode.value !== "manual")
      lines.push(L("전체 경로의 진입 명령 직전마다 검사", "Check before each descent request"));
    $("triggerHelp").textContent = full
      ? L(
          "경로 수 한도에 도달했습니다. 이전 버전을 열어 주세요.",
          "Branch limit reached. Open an earlier revision.",
        )
      : lines.join("  ·  ");
    submit.disabled = full;
  }
  reset();
  mode.onchange = at.onchange = reset;
  submit.onclick = busyButton(submit, async () => {
    mode.disabled = at.disabled = true;
    result.innerHTML = `<p role="status">${L("두 경로의 물리 상태를 검산하고 있습니다.", "Recomputing and checking the paired motion.")}</p>`;
    let res;
    try {
      const args = mode.value === "manual" ? { at: Number(at.value) } : { rule: mode.value };
      res = await api("intervene", { document: doc, ...args });
    } finally {
      mode.disabled = at.disabled = false;
      result.replaceChildren();
    }
    if (!d.open || !result.isConnected) return;
    result.innerHTML = render(res);
    bind("saveRetraction", () =>
      file("retraction-" + p.case + ".json", { document: res.document, report: res.report }),
    );
    if (res.report.decision)
      bind("openRetraction", async () => {
        d.close();
        s.metric = "clearance";
        s.panel = "signals";
        await s.load("seek", res.document, { project: s.project, dirty: true, view: "cut" });
      });
  });
}
