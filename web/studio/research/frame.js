// Header and footer of the pages that stand beside the main app.
import { L, lang } from "./locales.js";
import { $, all, brand, icon, tool, local, warn } from "./ui.js";
import { bindTheme } from "./appearance.js";

const nav = [
  ["sim", L("시뮬레이터", "Simulator"), L("시뮬레이터", "Sim")],
  ["setup", L("시험대 설정", "Rig design"), L("시험대", "Rig")],
  ["library", L("프로젝트", "Projects"), L("프로젝트", "Projects")],
  ["studies", L("벤치마크", "Benchmark"), L("벤치마크", "Tests")],
  ["board", L("리더보드", "Leaderboard"), L("리더보드", "Ranks")],
];
export const header = () => `<header id="nav" class="row">
  ${brand("DrillBench <em>Studio</em>", "Mental Sim")}
  <nav class="row" aria-label="${L("메인 메뉴", "Main menu")}">${nav.map(([key, t, short]) => `<button aria-label="${t}" data-page="${key}" class="${key === "studies" ? "on" : ""}"><span>${t}</span><span class="shortNav">${short}</span></button>`).join("")}</nav>
  <div class="headerRight row">${tool("theme", "moon", "", "ghost")}
   <button id="language" class="ghost small" aria-label="${L("Switch to English", "한국어로 변경")}">${icon("globe", 16)}${L("EN", "한국어")}</button></div>
 </header>`;
export const footer = () =>
  `<footer id="foot" class="row"><span>${L("연구용 시뮬레이션 · 합성 연부조직 · 임상 사용 금지", "Research simulation · Synthetic soft tissue · Not for clinical use")}</span><span id="build"></span></footer>`;
export function bindFrame() {
  bindTheme();
  all("[data-page]").forEach(
    (el) =>
      (el.onclick = () =>
        location.assign(
          { sim: "/spine", board: "/spine#leaderboard" }[el.dataset.page] ||
            "/spine?page=" + el.dataset.page,
        )),
  );
  $("language").onclick = () => {
    if (!local.write("language", lang === "ko" ? "en" : "ko"))
      return warn(L("브라우저 저장소를 확인하세요.", "Browser storage unavailable."));
    location.reload();
  };
}
