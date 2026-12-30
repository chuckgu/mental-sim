// Runs before the first paint. The page policy blocks inline scripts, so this needs its own file.
(() => {
  let saved = null;
  try {
    saved = localStorage.getItem("drillbench.theme");
  } catch {}
  document.documentElement.dataset.theme = saved === "dark" ? "dark" : "light";
})();
