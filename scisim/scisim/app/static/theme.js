// Runs before the page is drawn, so that the chosen theme does not flash.
(() => {
  let saved = null;
  try { saved = localStorage.getItem("scisim-theme"); } catch { /* storage may be blocked */ }
  const dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();
