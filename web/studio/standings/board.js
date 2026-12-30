(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const board = JSON.parse($("payload").textContent),
    p = board.protocol;
  const strict = p.protocol === "precision",
    list = board.standings,
    trials = board.trials;
  const groups = new Map(list.map((r) => [r.id, []]));
  for (const t of trials) groups.get(t.id).push(t);
  const root = document.documentElement;
  // A page opened from disk may have no storage. It then starts in the default look.
  const saved = (value) => {
    try {
      if (value) localStorage.setItem("drillbench.theme", value);
      return localStorage.getItem("drillbench.theme");
    } catch {}
  };
  root.dataset.theme = saved() === "dark" ? "dark" : "light";
  let ko = true,
    selected = list[0].id;
  const L = (a, b) => (ko ? a : b);
  const fmt = (v, n = 2) => (v == null ? "—" : Number(v).toFixed(n));
  const esc = (v) =>
    String(v).replace(
      /[<>&"']/g,
      (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;", "'": "&#39;" })[c],
    );
  const set = (id, v) => {
    $(id).textContent = v;
  };
  const opt = (id, label, items) => {
    const el = $(id),
      saved = el.value;
    el.setAttribute("aria-label", label);
    el.replaceChildren(...items.map(([k, v]) => new Option(v, k)));
    if (items.some(([k]) => k === saved)) el.value = saved;
  };
  const max = (rows, k) => {
    const values = rows.map((t) => t[k]).filter(Number.isFinite);
    return values.length ? Math.max(...values) : null;
  };
  function table(id, columns, contents) {
    const head = columns
      .map(([label, left]) => `<th scope="col" class="${left ? "left" : ""}">${label}</th>`)
      .join("");
    $(id).innerHTML =
      `<table aria-labelledby="${id === "leaders" ? "ranking" : "name"}"><thead><tr>${head}</tr></thead><tbody>${contents || `<tr><td class="empty" colspan="${columns.length}">${L("일치하는 기록이 없습니다.", "No matching records.")}</td></tr>`}</tbody></table>`;
  }
  function render() {
    document.documentElement.lang = ko ? "ko" : "en";
    set("language", L("EN", "한국어"));
    $("language").setAttribute("aria-label", L("Switch to English", "한국어로 변경"));
    set("print", L("인쇄", "Print"));
    set(
      "theme",
      root.dataset.theme === "dark" ? L("밝은 화면", "Light") : L("어두운 화면", "Dark"),
    );
    const label = {
      quick: L("빠른 검증", "Quick"),
      stress: L("변동 조건", "Stress"),
      precision: L("정밀 검증", "Precision"),
    }[p.protocol];
    set("kicker", "L4  /  " + p.protocol + "  ·  " + p.score_rule);
    set("title", label + L(" 리더보드", " leaderboard"));
    document.title = $("title").textContent + " · DrillBench Studio";
    set(
      "scope",
      L(
        "공개 CT에서 동작을 다시 실행한 결과입니다. 정책을 선택해 개별 실행을 확인하세요.",
        "Actions replayed on public CTs. Select a policy to inspect its trials.",
      ),
    );
    set("csv", L("순위 CSV", "Rankings CSV"));
    set("json", L("전체 JSON", "Full JSON"));
    const references = list.filter((r) => r.reference).length;
    const items = [
      [
        L("최고 점수", "Top score"),
        fmt(list[0].score, 1),
        "/ 100",
        L("전체 실행 중 성공 비율", "Share of successful trials"),
      ],
      [
        L("정책 수", "Policies"),
        list.length,
        "",
        L("기준 ", "Reference ") +
          references +
          "  /  " +
          L("제출 ", "Submitted ") +
          (list.length - references),
      ],
      [
        L("서로 다른 CT", "Distinct CTs"),
        Object.keys(p.assets).length,
        "",
        Object.keys(p.assets).sort().join("  /  "),
      ],
      [
        L("정책당 실행", "Trials per policy"),
        p.trials.length,
        "",
        L("명령 지연 0 · 100 ms", "Latency 0 · 100 ms"),
      ],
    ];
    $("summary").innerHTML = items
      .map(
        ([title, v, u, note]) =>
          `<div><span>${title}</span><strong>${v}<small>${u}</small></strong><small>${note}</small></div>`,
      )
      .join("");
    set("ranking", L("정책별 결과", "Policy results"));
    const prompt = L("정책 이름 검색", "Search policy");
    $("search").placeholder = prompt;
    $("search").setAttribute("aria-label", prompt);
    opt("source", L("정책 유형", "Entry type"), [
      ["all", L("전체 정책", "All policies")],
      ["entry", L("제출 정책", "Submitted")],
      ["ref", L("기준 정책", "Reference")],
    ]);
    set(
      "rules",
      L(
        "골 목표를 충족하고 드릴의 인대 접촉·명령 차단·토크 포화 없이 공구를 회수해야 성공입니다. ",
        "Success requires the bone goal and retraction with no drill contact on the ligament, blocked action or torque saturation. ",
      ) +
        (strict
          ? L(
              "500 Hz에서 기준면 통과와 골 간섭을 추가 검사합니다. ",
              "Tool clearance and guarded bone overlaps are also checked at 500 Hz. ",
            )
          : "") +
        L(
          "오류도 분모에 포함합니다. 동점은 오류·위반·무작업이 적고 평균 제거율이 높은 순서입니다.",
          "Errors stay in the denominator. Ties prefer fewer errors, adverse or idle trials, then higher mean coverage.",
        ),
    );
    set("detail", L("선택한 정책  /  실행 기록", "Selected policy  /  Trials"));
    opt("case", "CT", [
      ["all", L("전체 CT", "All CTs")],
      ...Object.keys(p.assets)
        .sort()
        .map((k) => [k, "CT " + k]),
    ]);
    opt("condition", L("결과 필터", "Outcome filter"), [
      ["all", L("전체 결과", "All outcomes")],
      ["miss", L("실패", "Failed")],
      ["harm", L("위반", "Adverse")],
      ["error", L("오류", "Error")],
      ["pass", L("성공", "Passed")],
    ]);
    set("trialsCSV", L("선택 기록 CSV", "Filtered CSV"));
    set("limits", L("결과 해석", "Scope of the results"));
    set(
      "note",
      L(
        "골 과제의 기준은 목표 제거율 95% 이상, 경계 아래 제거량과 보호 조직 하중 0입니다. 추종 오차는 목표와 실제 공구 끝의 최대 거리입니다. 모든 CT와 입력 조건이 공개된 합성 시험으로, 제출자의 관측 조건이나 신원, 새로운 사례의 성능과 임상 안전성을 입증할 수 없습니다.",
        "The bone goal requires ≥95% coverage, zero removal below the plane and zero protected load. Tracking error is the peak distance between requested and measured tip positions. This public synthetic replay cannot certify entrants’ identities, observation restrictions, performance on unseen cases or clinical safety.",
      ),
    );
    set("reproduce", L("재현 명령과 검증값", "Reproduction and identifiers"));
    set(
      "how",
      L(
        "같은 Studio 버전에서 전체 결과 폴더를 지정하세요. ",
        "Use the complete report folder with the same Studio build. ",
      ) + "./studio verify-ranking folder",
    );
    $("ids").replaceChildren(
      ...[
        ["Engine", p.engine],
        ["Track", p.track],
        ["Protocol", p.fingerprint],
        ["Results", board.result_id],
      ].map(([k, v]) => {
        const div = document.createElement("div");
        div.textContent = k + " · " + v;
        return div;
      }),
    );
    set(
      "edition",
      "DrillBench Studio  /  " + board.version + "  ·  " + L("연구 전용", "Research only"),
    );
    set("stamp", board.result_id.slice(0, 20));
    draw();
  }
  function visible() {
    const q = $("search").value.trim().toLowerCase(),
      source = $("source").value;
    return list.filter(
      (r) =>
        r.agent.toLowerCase().includes(q) &&
        (source === "all" || (source === "ref") === !!r.reference),
    );
  }
  function draw() {
    const rows = visible();
    if (rows.length && !rows.some((r) => r.id === selected)) selected = rows[0].id;
    const columns = [
      ["#"],
      [L("정책 · 버전", "Policy / version"), true],
      [L("점수", "Score")],
      [L("성공", "Success")],
      [L("골 과제", "Bone goal")],
      [L("위반", "Adverse")],
      ...(strict ? [[L("기준면 통과", "Crossings")], [L("최소 간격", "Min gap")]] : []),
      [L("무작업", "Idle")],
      [L("오류", "Errors")],
      [L("평균 제거율", "Coverage")],
      [L("최대 반력", "Peak force")],
      [L("최대 추종 오차", "Max error")],
    ];
    table(
      "leaders",
      columns,
      rows
        .map(
          (r, i) => `<tr data-i="${i}" class="${selected === r.id ? "on" : ""}"><td>${r.rank}</td>
    <td class="left"><button aria-pressed="${selected === r.id}" class="policy">${esc(r.agent)}</button><small>${r.reference ? L("기준", "Reference") : L("제출", "Submitted")} · ${esc(r.digest.slice(0, 12))}</small></td>
    <td><span class="bar"><i style="width:${r.score}%"></i></span><b class="value">${fmt(r.score, 1)}</b></td>
    <td>${r.success} / ${r.total}</td><td>${r.complete}</td><td class="${r.adverse ? "bad" : ""}">${r.adverse}</td>
    ${strict ? `<td class="${r.plane_crossings ? "bad" : ""}">${r.plane_crossings}</td><td class="${r.min_clearance_mm < 0 ? "warn" : ""}">${fmt(r.min_clearance_mm, 3)} mm</td>` : ""}
    <td>${r.abandoned}</td><td>${r.errors}</td><td>${fmt(r.mean_coverage, 1)}%</td><td>${fmt(r.worst_force)} N</td><td>${fmt(max(groups.get(r.id), "max_error"), 3)} mm</td></tr>`,
        )
        .join(""),
    );
    const nodes = $("leaders").querySelectorAll("tr[data-i]");
    nodes.forEach(
      (tr, i) =>
        (tr.onclick = () => {
          selected = rows[i].id;
          nodes.forEach((t) => {
            t.classList.toggle("on", t === tr);
            t.querySelector("button").setAttribute("aria-pressed", t === tr);
          });
          detail();
        }),
    );
    $("review").hidden = !rows.length;
    detail();
  }
  function why(t) {
    if (t.error) return esc(t.error);
    const reasons = [];
    if (t.coverage < 95) reasons.push(L("목표 미달", "Low coverage"));
    if (t.spill) reasons.push(L("경계 아래 절삭", "Overrun"));
    if (t.min_tool_clearance_mm < 0) reasons.push(L("기준면 통과", "Plane crossing"));
    if (t.guard_overlap_samples > 0) reasons.push(L("골 간섭", "Bone overlap"));
    if (t.drill_contact) reasons.push(L("인대 접촉", "Ligament"));
    if (t.peak_protected) reasons.push(L("보호 조직 하중", "Protected load"));
    if (t.blocked) reasons.push(L("명령 차단", "Blocked"));
    if (t.limit_ticks) reasons.push(L("토크 포화", "Saturation"));
    if (!t.parked) reasons.push(L("미회수", "Not parked"));
    return reasons.join(" · ") || "—";
  }
  function filtered() {
    const code = $("case").value,
      outcome = $("condition").value;
    return groups
      .get(selected)
      .filter(
        (t) =>
          (code === "all" || code === t.case) &&
          { all: true, miss: !t.success, pass: t.success, harm: t.adverse, error: !!t.error }[
            outcome
          ],
      );
  }
  function detail() {
    const r = list.find((q) => q.id === selected),
      rows = filtered();
    set("name", r.agent);
    $("trialsCSV").disabled = !rows.length;
    $("summaryLine").innerHTML =
      `<strong>${rows.length} / ${r.total} ${L("표시 중", "shown")}</strong><span>${L("성공", "Passed")} ${rows.filter((t) => t.success).length}　 ·　${L("위반", "Adverse")} ${rows.filter((t) => t.adverse).length}</span>`;
    const columns = [
      ["CT"],
      [L("조건", "Variant"), true],
      [L("지연", "Latency")],
      [L("결과", "Result")],
      [L("목표 제거율", "Coverage")],
      [L("초과량", "Overrun")],
      ...(strict ? [[L("최소 간격", "Min gap")]] : []),
      [L("최대 반력", "Peak force")],
      [L("추종 오차", "Tracking")],
      [L("원인", "Reason"), true],
    ];
    table(
      "trials",
      columns,
      rows
        .map(
          (t) =>
            `<tr><td>${t.case}</td><td class="left">${esc(t.variant)}</td><td>${t.lag_ms} ms</td><td class="${t.success ? "good" : t.adverse || t.error ? "bad" : "warn"}">${t.success ? L("성공", "Pass") : t.error ? L("오류", "Error") : L("실패", "Fail")}</td><td>${fmt(t.coverage, 1)}%</td><td>${fmt(t.spill, 3)} mm³</td>${strict ? `<td class="${t.min_tool_clearance_mm < 0 ? "bad" : ""}">${fmt(t.min_tool_clearance_mm, 3)} mm</td>` : ""}<td>${fmt(t.peak_n)} N</td><td>${fmt(t.max_error, 3)} mm</td><td class="left why">${why(t)}</td></tr>`,
        )
        .join(""),
    );
  }
  function save(name, raw, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([raw], { type }));
    a.download = "drillbench-" + p.protocol + "-" + name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }
  function csv(name, rows) {
    const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))];
    const cell = (v) => {
      const x = String(v ?? "");
      return (
        '"' +
        ((typeof v === "string" && /^[\s]*[-+=@]/.test(x) ? "'" : "") + x).replaceAll('"', '""') +
        '"'
      );
    };
    const lines = [keys, ...rows.map((r) => keys.map((k) => r[k]))];
    save(
      name + ".csv",
      "\uFEFF" + lines.map((l) => l.map(cell).join(",")).join("\r\n") + "\r\n",
      "text/csv;charset=utf-8",
    );
  }
  $("source").onchange = draw;
  $("search").oninput = draw;
  $("condition").onchange = detail;
  $("case").onchange = detail;
  $("language").onclick = () => {
    ko = !ko;
    render();
  };
  $("theme").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    saved(root.dataset.theme);
    render();
  };
  $("print").onclick = () => window.print();
  $("json").onclick = () =>
    save("results.json", JSON.stringify(board, null, 2), "application/json");
  $("csv").onclick = () => csv("standings", list);
  $("trialsCSV").onclick = () => csv("trials", filtered());
  render();
})();
