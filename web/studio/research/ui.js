import { L, lang, metrics, reasons } from "./locales.js";
import { paths } from "./icons.js";
export const $ = (id) => document.getElementById(id);
export const all = (sel, root = document) => [...root.querySelectorAll(sel)];
export const html = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
export const icon = (name, size = 17) =>
  `<svg aria-hidden="true" class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">${paths[name] || ""}</svg>`;
export const btn = (id, name, label, cls = "", extra = "") =>
  `<button type="button" id="${id}" class="${cls}" ${extra}>${name ? icon(name) : ""}<span>${html(label)}</span></button>`;
export const tool = (id, name, label, cls = "") =>
  `<button type="button" id="${id}" class="square ${cls}" aria-label="${html(label)}" title="${html(label)}">${icon(name)}</button>`;
// The platform around every bench. The mark leads back to the body on the first page.
export const brand = (name, of = "") =>
  `<a class="brand row" href="/" aria-label="${of ? "Mental Sim" : html(name)}"><svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path d="M1 5h10.5a9.4 9.4 0 1 0 17 0H31v26H1Z"/><circle cx="20" cy="9" r="6"/></svg><span>${of ? `<small>${html(of)}</small>` : ""}${name}</span></a>`;
export const fmt = (x, n = 2) => (x == null || !Number.isFinite(+x) ? "—" : Number(x).toFixed(n));
export const val = (r, key) => fmt(r[key], metrics[key]?.[2] ?? 2);
export const unit = (key) => metrics[key]?.[1] || "";
export const time = (t) => fmt(t / 10, 1) + " s";
export const date = (t) =>
  new Date(t).toLocaleString(lang === "ko" ? "ko-KR" : "en-GB", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
export const letter = (i) => String.fromCharCode(65 + Number(i));
export const options = (items, v) =>
  items
    .map(
      ([k, label]) =>
        `<option value="${html(k)}" ${String(k) === String(v) ? "selected" : ""}>${html(label)}</option>`,
    )
    .join("");
export const local = {
  read(k) {
    try {
      return localStorage.getItem("drillbench." + k);
    } catch {
      return null;
    }
  },
  write(k, v) {
    try {
      localStorage.setItem("drillbench." + k, v);
      return true;
    } catch {
      return false;
    }
  },
  remove(k) {
    try {
      localStorage.removeItem("drillbench." + k);
    } catch {}
  },
};
export function show(id, visible) {
  $(id).hidden = !visible;
}
export function select(container, attr, value) {
  all("[" + attr + "]", container).forEach((el) => {
    const on = el.getAttribute(attr) === value;
    el.classList.toggle("on", on);
    el.setAttribute("aria-pressed", on);
  });
}
export class Failure extends Error {
  constructor(code) {
    super(reasons[code] || reasons.unexpected);
    this.code = code;
  }
}
export async function api(op, data = {}, signal) {
  let r;
  try {
    r = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...data, op }),
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Failure("offline");
  }
  const result = await r.json().catch(() => {
    throw new Failure("unexpected");
  });
  if (!r.ok) throw new Failure(result.error);
  return result;
}
export function file(name, body, type = "application/json") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    body instanceof Blob
      ? body
      : new Blob([typeof body === "string" ? body : JSON.stringify(body, null, 2)], { type }),
  );
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
export function png(name, data) {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  file(name + ".png", new Blob([bytes], { type: "image/png" }));
}
let timer;
export function toast(message) {
  clearTimeout(timer);
  $("toast").innerHTML = icon("circle-check") + html(message);
  show("toast", true);
  timer = setTimeout(() => show("toast", false), 3500);
}
export function warn(error, retry = null) {
  if (error?.name === "AbortError") return;
  const node = $("dialog")?.open ? $("modalError") : $("problem"); // not every page has dialogs
  if (!node) return;
  node.hidden = false;
  node.innerHTML = `${icon("circle-alert")}<span>${html(error?.message || error)}</span>${retry ? btn("retry", "refresh-cw", L("재시도", "Retry"), "small") : ""}${tool("dismiss", "x", L("닫기", "Dismiss"))}`;
  node.querySelector("#dismiss").onclick = () => (node.hidden = true);
  if (retry)
    node.querySelector("#retry").onclick = () => {
      node.hidden = true;
      retry();
    };
}
export function safe(fn) {
  return async (...args) => {
    try {
      return await fn(...args);
    } catch (error) {
      warn(error);
    }
  };
}
export function modal(title, content, cls = "") {
  const d = $("dialog");
  d.className = cls;
  d.innerHTML = `<div class="dialogTop row"><h2 id="dialogTitle">${html(title)}</h2>${tool("closeModal", "x", L("닫기", "Close"), "ghost")}</div><div class="modalBody">${content}</div><div id="modalError" role="alert" hidden></div>`;
  $("closeModal").onclick = () => d.close();
  if (!d.open) d.showModal();
  return d;
}
export function confirmChoice(title, description, accept) {
  return new Promise((resolve) => {
    const d = $("confirm");
    d.innerHTML = `<div class="modalBody"><h2 id="confirmTitle">${html(title)}</h2><p>${html(description)}</p></div><form method="dialog" class="dialogFoot row"><button value="cancel">${L("취소", "Cancel")}</button><button class="primary" value="ok">${html(accept)}</button></form>`;
    d.returnValue = "cancel";
    d.onclose = () => resolve(d.returnValue === "ok");
    d.showModal();
  });
}
export function bind(id, fn) {
  $(id).onclick = safe(fn);
}
export function busyButton(el, fn) {
  return safe(async () => {
    if (el.disabled) return;
    const saved = el.innerHTML;
    el.disabled = true;
    el.innerHTML = icon("loader-circle") + L("처리 중", "Working");
    try {
      await fn();
    } finally {
      el.innerHTML = saved;
      el.disabled = false;
    }
  });
}
export function definition(items, cls = "") {
  return `<dl class="values ${cls}">${items.map(([label, value]) => `<div><dt>${html(label)}</dt><dd>${html(value)}</dd></div>`).join("")}</dl>`;
}
export function bindChoices(container, attribute, fn) {
  all("[" + attribute + "]", container).forEach(
    (el) => (el.onclick = safe(() => fn(el.getAttribute(attribute), el))),
  );
}
