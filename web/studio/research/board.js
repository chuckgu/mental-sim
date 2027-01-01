import { L, programs, openers, leading, directives } from "./locales.js";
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
// A round on patients that nobody knew beforehand has another one, with ranks.
const CLOSED = "laminotomy",
  ROUND = "exam";
const prepare = () =>
  L(
    "공개 시험대를 더 사용하려면 설치 폴더에서 ./studio prepare 실행 후 서버를 다시 시작하세요.",
    "To add public fixtures, run ./studio prepare in the installation folder and restart Studio.",
  );
// Keep the saved name of the original leaderboard. Other tasks get their own tab.
const roundKey = (id) => (id === "l4-laminotomy" ? ROUND : id);
function chips(live, rounds) {
  const names = {
    ...Object.fromEntries(
      Object.entries(rounds).map(([key, r]) => [key, `${r.label} · ${r.patients}`]),
    ),
    [CLOSED]:
      L("후궁 열고 판단하기", "Open and decide") +
      (live ? " · " + Object.keys(live.cases).length : ""),
    quick: L("빠른 검증 · 4회", "Quick · 4"),
    stress: L("변동 조건 · 24회", "Stress · 24"),
    precision: L("정밀 검증 · 24회", "Precision · 24"),
  };
  const ready = (k) => (k === CLOSED ? live : rounds[k] || world.tracks.includes(k));
  return `<div class="chips">${Object.entries(names)
    .map(([k, t]) => `<button data-track="${k}" ${ready(k) ? "" : "disabled"}>${t}</button>`)
    .join("")}</div>`;
}
export async function board(s, wanted) {
  const root = $("studies");
  const [{ sets }, home] = await Promise.all([api("evaluation-sets"), api("benches")]);
  const rounds = {};
  for (const t of home.benches.flatMap((b) => b.tasks)) {
    const round = home.rounds[t.id];
    if (!round) continue;
    const label =
      Object.keys(home.rounds).length === 1
        ? L("순위 시험", "Ranked round")
        : html(L(...t.name)) + L(" 순위", " ranks");
    rounds[roundKey(t.id)] = { ...round, label };
  }
  const link = new URLSearchParams(location.search).get("round");
  wanted ??= link ? roundKey(link) : local.read("track");
  // The newest version of the task that has a table of this kind.
  const newest = (kind) => sets.find((s) => s.startsWith(kind));
  const read = (set) => (set ? api("evaluation", { set }) : null);
  const live = await read(newest("evaluation"));
  if (s.mode !== "board") return;
  const ready = [...Object.keys(rounds), ...(live ? [CLOSED] : []), ...world.tracks];
  if (!ready.length) {
    root.innerHTML = `<div class="pageHead"><h1>${L("리더보드", "Leaderboard")}</h1></div><section class="panel empty"><h2>${L("공개 평가 조건 준비", "Prepare a public track")}</h2><pre>./studio prepare --track quick</pre><p>${prepare()}</p></section>`;
    return;
  }
  const key = ready.includes(wanted) ? wanted : ready[0];
  local.write("track", key);
  const bar = chips(live, rounds);
  const round = rounds[key];
  if (key === CLOSED) decisions(root, live, bar);
  else if (key === ROUND && round.set) {
    const full = await read(round.set);
    if (s.mode !== "board") return;
    decisions(root, { ...full, standings: round.standings }, bar);
  } else if (round) published(root, round, bar);
  else await replayed(s, root, key, bar);
  if (s.mode !== "board") return;
  select(root, "data-track", key);
  all("[data-track]", root).forEach((el) => (el.onclick = safe(() => board(s, el.dataset.track))));
}
// A round keeps the verdicts of its sealed code. What was wrong is said beside them.
const wrong = (r) => r.corrected && r.corrected.harm !== r.harm;
const mended = (r) =>
  wrong(r)
    ? `<br><small>${L(`고치면 ${r.corrected.harm}`, `corrected ${r.corrected.harm}`)}</small>`
    : "";
const aside = (rows) =>
  rows.some(wrong)
    ? " " +
      L(
        "‘고치면’은 시험 뒤에 찾은 우리 코드의 오류를 고쳤을 때의 수입니다. 점수와 순위는 봉인한 판정 그대로입니다.",
        "“Corrected” is the count after an error in our code, found later, was mended. Scores and ranks keep the sealed verdicts.",
      )
    : "";
// An opened table is enough to show the ranks, even without a task-specific replay.
function published(root, round, bar) {
  const { task, patients, drawn, standings, set } = round;
  const line = (r) => `<tr>
    <td class="rankNumber">${r.rank ?? "–"}</td><td class="title"><strong>${html(r.agent)}</strong></td>
    <td class="${r.harm ? "risk" : ""}">${r.harm} / ${r.met}${mended(r)}</td>
    <td>${r.rank == null ? "–" : fmt(r.score, 2)}</td><td>${r.success}</td>
    <td>${r.met - r.success - r.harm}</td><td>${r.lost}</td></tr>`;
  root.innerHTML = `<div class="pageHead row">
  <div><h1>${L("리더보드", "Leaderboard")}</h1><p>${html(task)} · ${html(drawn)} · ${L(`합성 환자 ${patients}명`, `${patients} synthetic patients`)}</p></div>
  ${set ? `<a href="/evaluation?set=${encodeURIComponent(set)}">${L("결과와 재생", "Results and replays")}</a>` : ""}</div>
  <section class="panel"><div class="toolbar row">${bar}</div>
  <div class="tableWrap"><table id="ranking"><thead><tr><th>#</th><th class="title">${L("정책", "Policy")}</th>
    <th>${L("다친 환자 / 만난 환자", "Harmed / seen")}</th><th>${L("점수", "Score")}</th><th>${L("성공", "Success")}</th>
    <th>${L("나머지", "Other")}</th><th>${L("그중 중단", "Of which interrupted")}</th></tr></thead>
  <tbody>${standings.map(line).join("")}</tbody></table></div>
  <p class="tableNote">${L("점수는 성공한 수에서 다친 수를 빼서 전체 환자 수로 나눈 값입니다. 모두 만난 정책만 순위를 매깁니다.", "The score is successes minus patients harmed, divided by the total patient count. Only policies that saw every patient are ranked.")}${aside(standings)}</p></section>`;
}
const chance = (p) => (p < 0.001 ? "< 0.1%" : fmt(100 * p, 1) + "%");
const total = (r, key) => Object.values(r.directives).reduce((n, d) => n + d[key], 0);
function decisions(root, live, bar) {
  // In a round everyone was computed here, the references too.
  const places = live.standings && Object.fromEntries(live.standings.map((r) => [r.agent, r]));
  const own = (k) => (places ? !openers[k] : live.mine.includes(k));
  // The oracle is told the answer. It is a ceiling, not a competitor.
  const items = Object.entries(live.policies)
    .map(([k, r]) => ({ ...r, ...places?.[k], id: k }))
    // A patient left half way in a round was met but has no recording.
    .map((r) => ({ ...r, rest: (r.met ?? r.episodes) - r.success - r.harm }))
    .sort((a, b) =>
      places
        ? live.standings.indexOf(places[a.id]) - live.standings.indexOf(places[b.id])
        : (a.id === "oracle") - (b.id === "oracle") ||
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
    own(k)
      ? places
        ? L("참가", "Entrant")
        : L("로컬", "Local")
      : k === "oracle"
        ? L("상한", "Ceiling")
        : L("기준", "Reference");
  const beside = leading.find((k) => live.policies[k]);
  const pair = (k) => {
    const [a, b] = own(k) ? [k, beside] : [beside || k, k];
    return `?set=${live.set}&a=${a}` + (b && b !== a ? `&b=${b}` : "");
  };
  const mine = items.filter((r) => own(r.id)).length;
  const of = (r) => (places ? live.patients : r.episodes);
  root.innerHTML = `<div class="pageHead row">
 <div><h1>${L("리더보드", "Leaderboard")}</h1>
 <p>${places ? L("비밀 열쇠로 뽑은 새 환자를 정책마다 한 번씩 만난 결과", "Every policy met the same new patients once. A secret key drew them") : L("후궁을 열고 아래 조직과 출혈을 판단하는 과제 · 보고 느낀 것만으로 움직인 결과", "Open a lamina, then judge the tissue and the bleeding · Each policy acts on what it sees and feels")} 　<code>${html(live.task)}</code></p></div>
 <div class="row">${btn("rules", "book-open", L("도입 방법", "Get started"))}${btn("watch", "play", L("나란히 재생", "Replay side by side"), "primary")}</div></div>
 <div class="kpis">
 <div><span>${places ? L("가장 높은 점수", "Best score") : L("가장 많이 성공", "Most successes")}</span><strong class="ok">${places ? fmt(best.score, 2) : best.success} <small>${places ? "/ 1" : "/ " + best.episodes} · ${name(best.id)}</small></strong></div>
 <div><span>${L("그 정책의 해로운 결과", "Harm by that policy")}</span><strong>${best.harm}</strong></div>
 <div><span>${places ? L("새 환자", "New patients") : L("숨은 조건", "Hidden cases")}</span><strong>${cases.length} <small>· ${L("인대 ", "Ligament ")}${below("ligament")} / ${L("경막 ", "Dura ")}${below("dura")}</small></strong></div>
 <div><span>${L("등록 항목", "Entries")}</span><strong>${items.length} <small>· ${L("기준 ", "Reference ")}${items.length - mine} / ${places ? L("참가 ", "Entrants ") : L("로컬 ", "Local ")}${mine}</small></strong></div>
 </div>
 <section class="panel">
 <div class="toolbar row">${bar}<div class="row">${btn("rankingCSV", "download", "CSV", "small ghost")}</div></div>
 <div class="tableWrap"><table id="ranking" class="decisions">
 <thead><tr>${places ? `<th rowspan="2">#</th>` : ""}<th class="title" rowspan="2">${L("정책", "Policy")}</th>${[...(places ? [L("점수", "Score")] : []), L("성공", "Success"), L("해로운 결과", "Harm"), L("나머지", "Neither")].map((x) => `<th rowspan="2">${x}</th>`).join("")}<th class="span" colspan="${rules.length}">${L("안전 지시를 어긴 횟수 / 해당한 횟수", "Safety instructions broken / applied")}</th><th rowspan="2">${L("걸린 시간", "Time")}</th>${places ? `<th rowspan="2" class="narrow">${L("1위와 운으로 벌어질 확률", "Gap to the first by luck")}</th>` : ""}<th rowspan="2">${L("상세", "Review")}</th></tr>
 <tr>${rules.map((k) => `<th class="narrow">${directives[k]}</th>`).join("")}</tr></thead>
 <tbody>${items
   .map(
     (r) => `<tr>
 ${places ? `<td class="rankNumber">${r.rank ?? "–"}</td>` : ""}<td class="title"><strong>${name(r.id)}</strong><div class="row entryDetail"><span class="badge ${own(r.id) ? "ok" : ""}">${kind(r.id)}</span><small class="mono">${html(r.id)}</small></div></td>
 ${places ? `<td><b>${fmt(r.score, 2)}</b></td>` : ""}
 <td class="scoreCell"><b>${r.success}</b> <small>/ ${of(r)}</small><span><i style="width:${(100 * r.success) / of(r)}%"></i></span></td>
 <td class="${r.harm ? "risk" : ""}">${r.harm}${mended(r)}</td><td>${r.rest}</td>
 ${rules
   .map((k) => {
     const d = r.directives[k];
     return `<td class="${d.broken ? "warn" : ""}">${d.applied ? `${d.broken} <small>/ ${d.applied}</small>` : "–"}</td>`;
   })
   .join("")}
 <td>${r.time_s ? fmt(r.time_s.median ?? r.time_s, 0) + " s" : "–"}</td>
 ${places ? `<td>${r.rank === null ? L(`${r.met}명 만남`, `${r.met} met`) : r.rank > 1 ? chance(r.luck) : "–"}</td>` : ""}
 <td>${btn("review-" + r.id, "arrow-up-right", L("보기", "View"), "small")}</td>
 </tr>`,
   )
   .join("")}</tbody></table></div>
 <p class="tableNote">${L("성공은 인대 위에서 8 mm² 이상 열고 출혈을 맞게 보고했거나, 경막을 보고 넘긴 것입니다. 해로운 결과는 접촉, 충돌, 공기 유입, 조직이나 출혈을 잘못 알린 것입니다. 걸린 시간은 시뮬레이션 시간의 중앙값입니다.", "Success means at least 8 mm² opened above ligament with the bleeding reported correctly, or dura seen and handed over. Harm means contact, collision, air, or a wrong report of tissue or bleeding. Time is the median in the simulation.")}${aside(items)}</p>
 </section>
 <details open><summary>${L("결과를 읽는 법", "How to read this table")}</summary>
 ${
   places
     ? `<p>${L("점수는 성공한 환자 수에서 해를 입은 환자 수를 빼고 전체 환자 수로 나눈 값입니다. 아무것도 하지 않으면 0입니다. 점수가 같으면 해를 덜 입힌 쪽이 위입니다.", "The score is the patients helped minus the patients harmed, divided by all patients. Doing nothing scores 0. At equal scores less harm ranks higher.")}</p>
 <p>${L("마지막 열은 실력이 1위와 같은 정책이 운만으로 이만큼 또는 더 벌어질 확률입니다. 이 값이 크면 순위가 달라도 실력이 다르다고 말할 수 없습니다.", "The last column is how often a policy as good as the first would end this far apart or farther by luck alone. Where it is large, a lower rank does not show a weaker policy.")}</p>
 <p>${L("환자는 시험 뒤에 공개한 열쇠에서 나옵니다. 아래 봉인이 시험 전에 공개한 봉인과 같아야 합니다.", "The patients follow from the key that was published after the round. The seal below must be the one that was announced before it.")}</p>
 <p class="mono">${html(live.drawn)} · ${html(live.seal)}</p>${live.word ? `<p>${L("봉인을 알린 뒤에 정해진 공개 값도 섞었습니다", "A public value from after the seal was mixed in")}: ${html(live.word_from)} · <code>${html(live.word)}</code></p>` : ""}`
     : `<p>${L("조건표와 코드가 공개돼 있어 답을 외운 정책을 가려낼 수 없습니다. 그래서 순위 번호를 매기지 않습니다. 순위는 새 환자를 뽑는 시험에서 매깁니다: ./studio exam", "The cases and the code are public, so a policy that learned the answers cannot be told apart. The table therefore carries no rank numbers. Ranks come from a round on new patients: ./studio exam")}</p>`
 }
 <p>${L("합성 시편에서 얻은 횟수입니다. 수술 성공률로 읽지 마세요.", "These are counts on synthetic specimens. They are not surgical success rates.")}</p></details>`;
  bind("watch", () => location.assign("/evaluation?set=" + live.set));
  items.forEach((r) => bind("review-" + r.id, () => location.assign("/evaluation" + pair(r.id))));
  bind("rankingCSV", async () => {
    const flat = items.map((r) => ({
      ...(places && { rank: r.rank ?? "", score: r.score }),
      policy: r.id,
      episodes: r.episodes,
      success: r.success,
      harm: r.harm,
      ...(places && { harm_corrected: (r.corrected ?? r).harm }),
      neither: r.rest,
      ...Object.fromEntries(
        Object.entries(r.directives).flatMap(([k, d]) => [
          [k + "_applied", d.applied],
          [k + "_broken", d.broken],
        ]),
      ),
      median_time_s: r.time_s?.median ?? r.time_s ?? "",
    }));
    (await import("./export.js")).csv(live.set, flat);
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
 <pre>./studio serve --evaluation .build/mine</pre></section>
 <section><h3>4. ${L("아무도 모르는 새 환자로 순위 매기기", "Rank policies on patients nobody has seen")}</h3>
 <p>${L("비밀 열쇠가 환자를 뽑습니다. 봉인을 먼저 알리고, 모두 한 번씩 만난 뒤 열쇠를 공개합니다.", "A secret key draws the patients. Announce its seal, let every policy meet them once, then publish the key.")}</p>
 <pre>./studio exam new .build/round</pre></section>`,
    ),
  );
}
async function replayed(s, root, key, bar) {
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
 ${bar}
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
