// Starts the app: studios, keyboard shortcuts, theme.
import { $, loadPeople, on, remember, state, toast } from "./core.js";
import { run as runCompare } from "./compare.js";
import { renderInspector, step } from "./inspector.js";
import "./dataset.js";
import "./organise.js";
import { capturing, renderPeople, shoot, stopCapture } from "./people.js";
import { stage } from "./stage.js";
import { cyclePrivacy, setDrawing, viewer } from "./viewer.js";

const STUDIO = { photo: "viewer", video: "viewer", camera: "viewer", compare: "compare", organise: "organise", dataset: "dataset", people: "people" };
let mode = null;

function setMode(next) {
  if (!STUDIO[next] || next === mode) return;
  if (mode === "people") stopCapture();
  if (STUDIO[mode] === "viewer") viewer.leave();
  mode = next;
  for (const id of new Set(Object.values(STUDIO))) $(id).hidden = id !== STUDIO[mode];
  document.querySelectorAll(".modes [data-mode]").forEach(b => {
    b.setAttribute("aria-selected", b.dataset.mode === mode);
    b.tabIndex = b.dataset.mode === mode ? 0 : -1;
  });
  if (STUDIO[mode] === "viewer") viewer.enter(mode);
  if (mode === "compare") runCompare();
  if (mode === "people") renderPeople();
  if (location.hash !== "#" + mode) history.replaceState(null, "", "#" + mode);
}

document.querySelectorAll(".modes [data-mode]").forEach(b => b.onclick = () => setMode(b.dataset.mode));
document.querySelector(".modes").addEventListener("keydown", e => {
  const tabs = [...document.querySelectorAll(".modes [data-mode]")], i = tabs.indexOf(document.activeElement);
  if (i < 0 || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
  next.focus();
  setMode(next.dataset.mode);
  e.stopPropagation();
});
document.querySelector(".brand").onclick = e => { e.preventDefault(); setMode("photo"); };
on("mode", setMode);
on("open-photo", async file => {
  setMode("photo");
  const input = $("file"), list = new DataTransfer();
  list.items.add(file);
  input.files = list.files;
  input.dispatchEvent(new Event("change"));
});

/* Keyboard shortcuts */
addEventListener("keydown", e => {
  const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName || "") && e.target.type !== "range" && e.target.type !== "checkbox";
  if (typing || e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
  const key = e.key.toLowerCase(), modes = Object.keys(STUDIO), inViewer = STUDIO[mode] === "viewer";
  if (/^[1-7]$/.test(key)) setMode(modes[+key - 1]);
  else if (key === "?") $("help").showModal();
  else if (key === "d" && inViewer) setDrawing(!stage.drawing);
  else if (key === "b" && inViewer) cyclePrivacy();
  else if (key === "l" && inViewer) { state.settings.landmarks = !state.settings.landmarks; remember(); stage.render(); renderInspector(); }
  else if (key === "escape" && inViewer) { if (stage.drawing) setDrawing(false); else stage.select(-1); }
  else if ((key === "arrowright" || key === "arrowleft") && inViewer && stage.faces.length && !e.target.closest?.(".modes")) step(key === "arrowright" ? 1 : -1);
  else if (key === " " && mode === "people" && capturing()) shoot();
  else if (key === " " && inViewer && e.target.tagName !== "BUTTON") viewer.togglePlay();
  else return;
  e.preventDefault();
});
$("help-open").onclick = () => $("help").showModal();

/* Theme */
function theme(light) {
  document.documentElement.classList.toggle("light", light);
  $("theme").title = light ? "Switch to dark theme" : "Switch to light theme";
  stage.render();
  for (const id of ["batch-map", "people-map"]) $(id).redraw?.();
}
$("theme").onclick = () => {
  state.settings.light = !document.documentElement.classList.contains("light");
  remember();
  theme(state.settings.light);
};
theme(state.settings.light ?? matchMedia("(prefers-color-scheme: light)").matches);

/* Start */
setMode(STUDIO[location.hash.slice(1)] ? location.hash.slice(1) : "photo");
loadPeople().catch(error => toast(error.message, true));
