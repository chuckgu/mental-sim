import { L, programs } from "./locales.js";
import {
  $,
  api,
  all,
  select,
  bind,
  icon,
  btn,
  tool,
  html,
  fmt,
  file,
  modal,
  toast,
  options,
  safe,
  Failure,
  local,
  busyButton,
} from "./ui.js";

export async function challenge(s, submission) {
  const d = await api("challenge", { submission });
  $("dialog").close();
  s.study = d.id;
  local.write("track", submission.protocol);
  await s.page("studies");
}
async function openStudy(s, id) {
  s.study = id;
  await s.page("studies");
}
export async function board(
  s,
  key = world.tracks.includes(local.read("track")) ? local.read("track") : world.tracks[0],
) {
  const root = $("studies");
  const prepare = L(
    "공개 시험대를 더 사용하려면 설치 폴더에서 ./studio prepare 실행 후 서버를 다시 시작하세요.",
    "To add public fixtures, run ./studio prepare in the installation folder and restart Studio.",
  );
  if (!world.tracks.length) {
    root.innerHTML = `<div class="pageHead"><h1>${L("리더보드", "Leaderboard")}</h1></div><section class="panel empty"><h2>${L("공개 평가 조건 준비", "Prepare a public track")}</h2><pre>./studio prepare --track quick</pre><p>${prepare}</p></section>`;
    return;
  }
  const result = await api("leaders", { protocol: key });
  if (s.mode !== "board") return;
  const { items, protocol: p } = result;
  local.write("track", key);
  const strict = key === "precision";
  const title = strict
    ? L("정밀 검증", "Precision")
    : key === "quick"
      ? L("빠른 검증", "Quick")
      : L("변동 조건", "Stress");
  const optionsById = {
    quick: L("빠른 검증 · 4회", "Quick · 4"),
    stress: L("변동 조건 · 24회", "Stress · 24"),
    precision: L("정밀 검증 · 24회", "Precision · 24"),
  };
  const best = items[0];
  const refs = items.filter((i) => i.id.startsWith("ref-"));
  const count = p.trials.length;
  root.innerHTML = `<div class="pageHead row">
 <div><h1>${L("리더보드", "Leaderboard")}</h1>
 <p>${L("L4 골 과제 · 공개 조건에서 명령을 재실행한 연구용 순위", "L4 bone task · Replayed actions on a public protocol")} 　<code>${p.track}</code></p></div>
 <div class="row">${btn("rules", "book-open", L("도입 방법", "Get started"))}${btn("uploadEntry", "upload", L("명령열 제출", "Submit actions"), "primary")}</div></div>
 <div class="kpis">
 <div><span>${L("최고 점수", "Top score")}</span><strong class="ok">${best ? fmt(best.score, 1) : "—"} <small>/ 100</small></strong></div>
 <div><span>${L("독립 CT", "Distinct CTs")}</span><strong>${Object.keys(p.assets).length} <small>· ${Object.keys(p.assets).join(" / ")}</small></strong></div>
 <div><span>${L("제출당 실행", "Trials per entry")}</span><strong>${count} <small>· 0 / 100 ms</small></strong></div>
 <div><span>${L("등록 항목", "Entries")}</span><strong>${items.length} <small>· ${L("기준 ", "Reference ")}${refs.length} / ${L("로컬 ", "Local ")}${items.length - refs.length}</small></strong></div>
 </div>
 <section class="panel">
 <div class="toolbar row">
 <div class="chips">${Object.entries(optionsById)
   .map(
     ([k, t]) => `<button data-track="${k}" ${world.tracks.includes(k) ? "" : "disabled"}>${t}</button>`,
   )
   .join("")}</div>
 <div class="row">${btn("protocol", "file-json", L("규격", "Protocol"), "small ghost")}${btn("rankingCSV", "download", "CSV", "small ghost")}${btn("repeatBase", "refresh-cw", L("기준 재실행", "Replay baseline"), "small")}</div>
 </div>
 ${world.tracks.length < 3 ? `<p class="tableNote">${prepare}</p>` : ""}
 <div class="tableWrap"><table id="ranking">
 <thead><tr>${["#", L("정책 · 버전", "Policy / version"), L("점수", "Score"), L("성공", "Success"), L("골 과제", "Bone goal"), L("위반", "Adverse"), ...(strict ? [L("기준면 통과", "Crossings"), L("최소 간격", "Min gap")] : []), L("무작업", "Idle"), L("오류", "Errors"), L("평균 제거율", "Coverage"), L("최대 반력", "Peak load"), L("상세", "Review")].map((x, i) => `<th class="${i === 1 ? "title" : ""}">${x}</th>`).join("")}</tr></thead>
 <tbody>${items
   .map(
     (r, i) => `<tr>
 <td class="rankNumber">${r.rank}</td>
 <td class="title"><strong>${html(r.reference ? programs[r.agent] : r.agent)}</strong><div class="row entryDetail"><span class="badge ${r.reference ? "" : "ok"}">${r.id.startsWith("ref-") ? L("기준", "Reference") : L("로컬", "Local")}</span><small class="mono">${r.digest.slice(0, 10)}</small></div></td>
 <td class="scoreCell"><b>${fmt(r.score, 1)}</b><span><i style="width:${r.score}%"></i></span></td>
 <td>${r.success} / ${r.total}</td>
 <td>${r.complete}</td><td class="${r.adverse ? "risk" : ""}">${r.adverse}</td>
 ${strict ? `<td class="${r.plane_crossings ? "risk" : ""}">${r.plane_crossings}</td><td class="${r.min_clearance_mm < 0 ? "risk" : ""}">${fmt(r.min_clearance_mm, 3)} mm</td>` : ""}<td class="${r.abandoned ? "warn" : ""}">${r.abandoned}</td>
 <td>${r.errors}</td><td>${fmt(r.mean_coverage, 1)}%</td><td>${fmt(r.worst_force)} N</td>
 <td>${btn("review" + i, "arrow-up-right", L("보기", "View"), "small")}</td>
 </tr>`,
   )
   .join("")}</tbody></table></div>
 <p class="tableNote">${strict ? L("500 Hz 정밀 채점 · 공구가 기준면을 통과하거나 검사 대상 골 표본과 간섭하면 실패입니다. 변동 조건과 같은 24회입니다.", "500 Hz scoring · Crossing the plane or intersecting a guarded bone sample fails a trial. Inputs match Stress.") : L("격자 채점 · 경계 아래의 골 제거량과 공구의 기준면 통과는 서로 다른 지표입니다.", "Voxel scoring · Zero overrun does not imply positive tool clearance.")}</p>
 <p class="tableNote">${L("점수는 전체 실행 중 골 과제를 충족하고 드릴의 인대 접촉, 명령 차단, 토크 포화 없이 공구를 회수한 비율입니다. 오류도 분모에 포함합니다.", "Score is the percentage of all trials meeting the bone goal and retracting without drill contact on ligament, blocked actions or torque saturation. Errors count in the denominator.")}</p>
 </section>
 <details open><summary>${L("순위 해석과 검증 범위", "Ranking and limitations")}</summary>
 <p>${L("골 과제는 목표 제거율 95% 이상, 경계 초과량 0, 보호 조직 하중 0을 요구합니다. 위반은 경계 초과, 보호 조직 하중, 드릴과 인대 접촉 중 한 가지 이상이 발생한 실행 수입니다. 골 제거량 0은 무작업으로 집계합니다.", "The bone goal requires ≥95% target coverage, zero overrun volume and zero load on protected tissue. An adverse trial has overrun, protected load or drill contact on the ligament. Idle means zero material removed.")}</p>
 <p>${L("동점은 오류, 위반, 무작업이 적은 순으로, 이후 평균 목표 제거율이 높은 순으로 정렬합니다. 같으면 공동 순위입니다. 이미 알려진 CT와 명령을 재실행하므로 과적합·정답 참조를 배제할 수 없습니다. 반복 실행은 추가 환자 사례로 계산하지 않습니다.", "Ties prefer fewer errors, adverse and idle trials, then higher mean target coverage. Exact ties share a rank. Cases and inputs are public. Replaying actions cannot exclude privileged inputs or overfitting. Repeats do not count as new subjects.")}</p>
 <p class="mono">${p.score_rule} · ${p.engine} · ${p.fingerprint.slice(0, 20)}</p></details>`;
  select(root, "data-track", key);
  all("[data-track]", root).forEach((el) => (el.onclick = safe(() => board(s, el.dataset.track))));
  items.forEach((r, i) => bind("review" + i, () => openStudy(s, r.id)));
  bind("protocol", () => file("drillbench-" + key + "-protocol.json", p));
  bind("rankingCSV", async () => {
    (await import("./export.js")).csv("leaderboard-" + key, items);
  });
  bind("rules", () => guide(s, result));
  bind("uploadEntry", () => $("file").click());
  bind("repeatBase", () => {
    modal(
      title,
      `<p>${L("현재 장비에서 고정 조건 전체를 재계산하고 완료 후 순위에 추가합니다.", "Recompute every trial on this machine and add the finished entry to the leaderboard.")}</p>
  <div class="fields"><label>${L("기준 정책", "Baseline")}<select id="basePolicy">${options(refs.map((r) => r.reference).map((k) => [k, programs[k]]))}</select></label></div>
  <div class="row dialogFoot">${btn("enqueue", "play", L("평가 시작", "Evaluate"), "primary")}</div>`,
    );
    $("enqueue").onclick = busyButton($("enqueue"), async () => {
      const task = await api("challenge", { protocol: key, policy: $("basePolicy").value });
      $("dialog").close();
      await openStudy(s, task.id);
    });
  });
}
function guide(s, { protocol: p }) {
  modal(
    L("새 정책으로 참여하기", "Evaluate a policy"),
    `
 <section><h3>1. ${L("동작 예제 실행", "Run the example")}</h3>
 <p>${L("설치 폴더에서 다음 명령으로 예제 정책을 실행합니다. 자신의 정책은 examples/policy.py를 복사해 수정하세요.", "From the installation directory run the sample policy. Copy examples/policy.py to implement your own.")}</p>
 <pre>./studio challenge --track ${p.protocol} --out submission.json</pre></section>
 <section><h3>2. ${L("명령 파일 제출", "Submit the action file")}</h3><p>${L("실행별 105개 명령을 포함한 JSON 파일을 여세요. 입력 순서와 규격을 확인하고 로컬에서 다시 계산합니다. 원격 업로드는 없습니다.", "Open a JSON file with 105 actions per trial. Studio checks order and protocol, then recomputes locally. No remote upload.")}</p></section>
 <section><h3>3. ${L("순위와 원인 확인", "Review the results")}</h3>
 <p>${L("완료된 평가만 순위에 포함됩니다. ‘보기’에서 실패 조건과 시점을 열어 분기합니다.", "Only finished entries appear. Use View to open a failed trial at its event and branch from it.")}</p></section>
 <div class="dialogFoot row">${btn("blank", "download", L("빈 양식 · 전부 대기", "Template · hold all"))}${btn("pickEntry", "upload", L("파일 열기", "Open file"), "primary")}</div>`,
  );
  bind("blank", () =>
    file("submission-" + p.protocol + ".json", {
      format: "drillbench.submission/1",
      agent: "hold-example",
      protocol: p.protocol,
      fingerprint: p.fingerprint,
      rollouts: p.trials.map((t) => ({ trial: t.trial, actions: Array(105).fill("hold") })),
    }),
  );
  bind("pickEntry", () => $("file").click());
}
