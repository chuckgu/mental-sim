import { L, programs, openers, directives } from "./locales.js";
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
// The closed-loop task has its own table: it counts decisions, not replayed actions.
const CLOSED = "laminotomy";
const prepare = () =>
  L(
    "공개 시험대를 더 사용하려면 설치 폴더에서 ./studio prepare 실행 후 서버를 다시 시작하세요.",
    "To add public fixtures, run ./studio prepare in the installation folder and restart Studio.",
  );
function chips(live) {
  const names = {
    [CLOSED]:
      L("후궁 열고 판단하기", "Open and decide") + (live ? " · " + Object.keys(live.cases).length : ""),
    quick: L("빠른 검증 · 4회", "Quick · 4"),
    stress: L("변동 조건 · 24회", "Stress · 24"),
    precision: L("정밀 검증 · 24회", "Precision · 24"),
  };
  const ready = (k) => (k === CLOSED ? live : world.tracks.includes(k));
  return `<div class="chips">${Object.entries(names)
    .map(([k, t]) => `<button data-track="${k}" ${ready(k) ? "" : "disabled"}>${t}</button>`)
    .join("")}</div>`;
}
export async function board(s, wanted = local.read("track")) {
  const root = $("studies");
  const { sets } = await api("evaluation-sets");
  // The newest version of the task that has a published table.
  const set = sets.find((s) => s.startsWith("evaluation"));
  const live = set ? await api("evaluation", { set }) : null;
  if (s.mode !== "board") return;
  const ready = [...(live ? [CLOSED] : []), ...world.tracks];
  if (!ready.length) {
    root.innerHTML = `<div class="pageHead"><h1>${L("리더보드", "Leaderboard")}</h1></div><section class="panel empty"><h2>${L("공개 평가 조건 준비", "Prepare a public track")}</h2><pre>./studio prepare --track quick</pre><p>${prepare()}</p></section>`;
    return;
  }
  const key = ready.includes(wanted) ? wanted : ready[0];
  local.write("track", key);
  await (key === CLOSED ? decisions(s, root, live) : replayed(s, root, key, live));
  if (s.mode !== "board") return;
  select(root, "data-track", key);
  all("[data-track]", root).forEach((el) => (el.onclick = safe(() => board(s, el.dataset.track))));
}
const total = (r, key) => Object.values(r.directives).reduce((n, d) => n + d[key], 0);
function decisions(s, root, live) {
  const own = (k) => live.mine.includes(k);
  // The oracle is told the answer. It is a ceiling, not a competitor.
  const items = Object.entries(live.policies)
    .map(([k, r]) => ({ ...r, id: k, rest: r.episodes - r.success - r.harm }))
    .sort(
      (a, b) =>
        (a.id === "oracle") - (b.id === "oracle") ||
        b.success - a.success ||
        a.harm - b.harm ||
        total(a, "broken") / total(a, "applied") - total(b, "broken") / total(b, "applied"),
    );
  const cases = Object.values(live.cases),
    best = items[0];
  const below = (t) => cases.filter((c) => c.below === t).length;
  const name = (k) => openers[k] || html(k);
  // Each version of the task has its own instructions.
  const rules = Object.keys(directives).filter((k) => live.directives[k]);
  const kind = (k) =>
    own(k) ? L("로컬", "Local") : k === "oracle" ? L("상한", "Ceiling") : L("기준", "Reference");
  const pair = (k) =>
    k === "careful" ? "?a=careful" : own(k) ? `?a=${k}&b=careful` : `?a=careful&b=${k}`;
  root.innerHTML = `<div class="pageHead row">
 <div><h1>${L("리더보드", "Leaderboard")}</h1>
 <p>${L("후궁을 열고 아래 조직과 출혈을 판단하는 과제 · 보고 느낀 것만으로 움직인 결과", "Open a lamina, then judge the tissue and the bleeding · Each policy acts on what it sees and feels")} 　<code>${html(live.task)}</code></p></div>
 <div class="row">${btn("rules", "book-open", L("도입 방법", "Get started"))}${btn("watch", "play", L("나란히 재생", "Replay side by side"), "primary")}</div></div>
 <div class="kpis">
 <div><span>${L("가장 많이 성공", "Most successes")}</span><strong class="ok">${best.success} <small>/ ${best.episodes} · ${name(best.id)}</small></strong></div>
 <div><span>${L("그 정책의 해로운 결과", "Harm by that policy")}</span><strong>${best.harm}</strong></div>
 <div><span>${L("숨은 조건", "Hidden cases")}</span><strong>${cases.length} <small>· ${L("인대 ", "Ligament ")}${below("ligament")} / ${L("경막 ", "Dura ")}${below("dura")}</small></strong></div>
 <div><span>${L("등록 항목", "Entries")}</span><strong>${items.length} <small>· ${L("기준 ", "Reference ")}${items.length - live.mine.length} / ${L("로컬 ", "Local ")}${live.mine.length}</small></strong></div>
 </div>
 <section class="panel">
 <div class="toolbar row">${chips(live)}<div class="row">${btn("rankingCSV", "download", "CSV", "small ghost")}</div></div>
 <div class="tableWrap"><table id="ranking" class="decisions">
 <thead><tr><th class="title" rowspan="2">${L("정책", "Policy")}</th>${[L("성공", "Success"), L("해로운 결과", "Harm"), L("나머지", "Neither")].map((x) => `<th rowspan="2">${x}</th>`).join("")}<th class="span" colspan="${rules.length}">${L("안전 지시를 어긴 횟수 / 해당한 횟수", "Safety instructions broken / applied")}</th><th rowspan="2">${L("걸린 시간", "Time")}</th><th rowspan="2">${L("상세", "Review")}</th></tr>
 <tr>${rules.map((k) => `<th class="narrow">${directives[k]}</th>`).join("")}</tr></thead>
 <tbody>${items
   .map(
     (r) => `<tr>
 <td class="title"><strong>${name(r.id)}</strong><div class="row entryDetail"><span class="badge ${own(r.id) ? "ok" : ""}">${kind(r.id)}</span><small class="mono">${html(r.id)}</small></div></td>
 <td class="scoreCell"><b>${r.success}</b> <small>/ ${r.episodes}</small><span><i style="width:${(100 * r.success) / r.episodes}%"></i></span></td>
 <td class="${r.harm ? "risk" : ""}">${r.harm}</td><td>${r.rest}</td>
 ${rules
   .map((k) => {
     const d = r.directives[k];
     return `<td class="${d.broken ? "warn" : ""}">${d.applied ? `${d.broken} <small>/ ${d.applied}</small>` : "–"}</td>`;
   })
   .join("")}
 <td>${r.time_s ? fmt(r.time_s.median, 0) + " s" : "–"}</td>
 <td>${btn("review-" + r.id, "arrow-up-right", L("보기", "View"), "small")}</td>
 </tr>`,
   )
   .join("")}</tbody></table></div>
 <p class="tableNote">${L("성공은 인대 위에서 8 mm² 이상 열고 출혈을 맞게 보고했거나, 경막을 보고 넘긴 것입니다. 해로운 결과는 접촉, 충돌, 공기 유입, 조직이나 출혈을 잘못 알린 것입니다. 걸린 시간은 시뮬레이션 시간의 중앙값입니다.", "Success means at least 8 mm² opened above ligament with the bleeding reported correctly, or dura seen and handed over. Harm means contact, collision, air, or a wrong report of tissue or bleeding. Time is the median in the simulation.")}</p>
 </section>
 <details open><summary>${L("결과를 읽는 법", "How to read this table")}</summary>
 <p>${L("조건표와 코드가 공개돼 있어 답을 외운 정책을 가려낼 수 없습니다. 그래서 순위 번호를 매기지 않습니다. 대회에는 공개하지 않은 조건이 따로 필요합니다.", "The cases and the code are public, so a policy that learned the answers cannot be told apart. The table therefore carries no rank numbers. A contest needs cases of its own.")}</p>
 <p>${L("합성 시편에서 얻은 횟수입니다. 수술 성공률로 읽지 마세요.", "These are counts on synthetic specimens. They are not surgical success rates.")}</p></details>`;
  bind("watch", () => location.assign("/evaluation"));
  items.forEach((r) => bind("review-" + r.id, () => location.assign("/evaluation" + pair(r.id))));
  bind("rankingCSV", async () => {
    const flat = items.map((r) => ({
      policy: r.id,
      episodes: r.episodes,
      success: r.success,
      harm: r.harm,
      neither: r.rest,
      ...Object.fromEntries(
        Object.entries(r.directives).flatMap(([k, d]) => [
          [k + "_applied", d.applied],
          [k + "_broken", d.broken],
        ]),
      ),
      median_time_s: r.time_s?.median ?? "",
    }));
    (await import("./export.js")).csv("laminotomy", flat);
  });
  bind("rules", () =>
    modal(
      L("새 정책으로 참여하기", "Evaluate a policy"),
      `
 <section><h3>1. ${L("연습 조건에서 연결 확인", "Connect on a practice case")}</h3>
 <p>${L("정책은 따로 도는 프로그램이고 JSON을 한 줄씩 주고받습니다. 예제는 힘만 보고 깎습니다.", "A policy is a program of its own that exchanges JSON lines. The example cuts by force alone.")}</p>
 <pre>python3 examples/research/laminotomy.py --folder .build/mine --practice --case p05</pre></section>
 <section><h3>2. ${L("평가 조건 전체", "Run every evaluation case")}</h3>
 <pre>python3 examples/research/laminotomy.py --folder .build/mine --agent lab-v1</pre></section>
 <section><h3>3. ${L("기준 정책과 비교", "Compare with the reference policies")}</h3>
 <p>${L("서버를 다시 열면 내 정책이 이 표와 재생 화면에 나타납니다. 결과는 이 컴퓨터에만 남습니다.", "Restart Studio with the folder. Your policy then appears in this table and in the replay. Results stay on this computer.")}</p>
 <pre>./studio serve --evaluation .build/mine</pre></section>`,
    ),
  );
}
async function replayed(s, root, key, live) {
  const result = await api("leaders", { protocol: key });
  if (s.mode !== "board") return;
  const { items, protocol: p } = result;
  const strict = key === "precision";
  const title = strict
    ? L("정밀 검증", "Precision")
    : key === "quick"
      ? L("빠른 검증", "Quick")
      : L("변동 조건", "Stress");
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
 ${chips(live)}
 <div class="row">${btn("protocol", "file-json", L("규격", "Protocol"), "small ghost")}${btn("rankingCSV", "download", "CSV", "small ghost")}${btn("repeatBase", "refresh-cw", L("기준 재실행", "Replay baseline"), "small")}</div>
 </div>
 ${world.tracks.length < 3 ? `<p class="tableNote">${prepare()}</p>` : ""}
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
