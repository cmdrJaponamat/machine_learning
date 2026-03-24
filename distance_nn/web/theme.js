const THEME_STORAGE_KEY = "distance-nn-theme";
const DEFAULT_THEME = "gruvbox";

function normalizeTheme(theme) {
  return theme === "fallout" ? "fallout" : DEFAULT_THEME;
}

function applyTheme(theme) {
  const normalized = normalizeTheme(theme);
  document.body.dataset.theme = normalized;
  const select = document.getElementById("theme-select");
  if (select) {
    select.value = normalized;
  }
  window.localStorage.setItem(THEME_STORAGE_KEY, normalized);
  document.dispatchEvent(new CustomEvent("themechange", { detail: { theme: normalized } }));
}

document.addEventListener("DOMContentLoaded", () => {
  const savedTheme = normalizeTheme(window.localStorage.getItem(THEME_STORAGE_KEY));
  applyTheme(savedTheme);

  const select = document.getElementById("theme-select");
  if (!select) return;
  select.addEventListener("change", (event) => {
    applyTheme(event.target.value);
  });
});
