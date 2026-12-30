// Two looks, one layout. "light" is two-tone, the default. "dark" is theatre.
// research.css owns every interface colour. This file owns the ones WebGL needs.
import { L } from "./locales.js";
import { $, icon, local } from "./ui.js";

const root = document.documentElement;
const looks = {
  light: {
    sky: 0xffffff,
    ground: 0x7d828c,
    key: 0xfff8ee,
    fill: 0xf0f4ff,
    rim: 0xffeee0,
    steel: 0xc6cad1,
    housing: 0x14161a,
    grip: 0x50545c,
    collar: 0x7f97a8,
    deck: 0x2a2d34,
    apron: 0x1a1c21,
    leg: 0x1d2026,
    rail: 0x9aa0ab,
    post: 0x363a43,
    flange: 0xaab0bb,
    riser: 0x31353d,
    vise: 0x4a5160,
    jaw: 0x5a606c,
    path: 0x6f86ff,
    limit: 0xff5a2b,
    blocked: 0xff8a72,
  },
  dark: {
    sky: 0xffffff,
    ground: 0x6d6e70,
    key: 0xfff6ea,
    fill: 0xe9eef2,
    rim: 0xffe7d3,
    steel: 0xc9c6c0,
    housing: 0x141516,
    grip: 0x4e5052,
    collar: 0x8d9ba3,
    deck: 0x262627,
    apron: 0x171718,
    leg: 0x1a1a1b,
    rail: 0x8b8c8e,
    post: 0x323334,
    flange: 0x9a9c9e,
    riser: 0x2d2e2f,
    vise: 0x5e6062,
    jaw: 0x4d4f51,
    path: 0xeadfc9,
    limit: 0xff6a3d,
    blocked: 0xff8a72,
  },
};
const watchers = new Set();
const dark = () => root.dataset.theme === "dark";
export const look = () => looks[dark() ? "dark" : "light"];
export const onLook = (fn) => watchers.add(fn);

function label() {
  const text = dark() ? L("밝은 화면으로 전환", "Use light mode") : L("어두운 화면으로 전환", "Use dark mode");
  const button = $("theme");
  button.innerHTML = icon(dark() ? "sun" : "moon");
  button.title = text;
  button.setAttribute("aria-label", text);
  // The address bar on phones takes the header colour.
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root)
    .getPropertyValue("--bar")
    .trim();
}
export function bindTheme() {
  label();
  $("theme").onclick = () => {
    // All at once. A fade would show dark words on a dark page for a moment.
    root.classList.add("switching");
    root.dataset.theme = dark() ? "light" : "dark";
    void document.body.offsetHeight;
    root.classList.remove("switching");
    local.write("theme", root.dataset.theme);
    label();
    watchers.forEach((fn) => fn());
  };
}
