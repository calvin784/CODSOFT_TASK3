// Shared pieces: server calls, DOM helpers, app state, toasts, colours and small widgets.
export const $ = id => document.getElementById(id);

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("aria-") && typeof value === "boolean") { node.setAttribute(key, String(value)); continue; }
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "style") Object.assign(node.style, value);
    else if (key === "vars") for (const [k, v] of Object.entries(value)) node.style.setProperty(k, v);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter(c => c != null && c !== false));
  return node;
}

export async function api(path, body = {}) {
  let reply;
  try {
    reply = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("The server is not running. Start it with: python app.py");
  }
  const data = await reply.json().catch(() => ({ error: "The server sent something unexpected." }));
  if (!reply.ok) throw new Error(data.error);
  return data;
}

/* State shared by every studio */
const saved = (() => { try { return JSON.parse(localStorage.getItem("facelab") || "{}"); } catch { return {}; } })();
export const state = {
  people: [], threshold: 0.4, models: {},
  settings: { detector: "yunet", recognise: true, analysis: true, landmarks: true, privacy: "off", light: null, ...saved },
};
export function remember() {
  try { localStorage.setItem("facelab", JSON.stringify(state.settings)); } catch { /* private window */ }
}
const listeners = {};
export const on = (event, fn) => (listeners[event] ??= []).push(fn);
export const emit = (event, data) => (listeners[event] || []).forEach(fn => fn(data));

export async function loadPeople(data) {
  data ??= await api("people");
  state.people = data.people;
  state.threshold = state.settings.threshold ?? data.threshold;
  state.defaultThreshold = data.threshold;
  state.models = data.models || state.models;
  emit("people");
  return data;
}

/* Expression, age and gender: slow, so asked for one face at a time and kept */
const described = new Map();
export const byTrack = new Map();  // video and camera: keep a face's details while it is tracked
export async function describe(face) {
  if (!face?.id || face.attributes || !state.settings.analysis) return face?.attributes;
  if (!described.has(face.id)) described.set(face.id, api("attributes", { id: face.id }).then(r => r.attributes).catch(() => null));
  const attributes = await described.get(face.id);
  if (attributes) {
    face.attributes = attributes;
    if (face.track != null) byTrack.set(face.track, attributes);
    emit("described", face);
  }
  return attributes;
}

/* Images */
export const jpeg = (canvas, quality = 0.92) => canvas.toDataURL("image/jpeg", quality).split(",")[1];
export const src = base64 => base64 ? "data:image/jpeg;base64," + base64 : "";

export function fit(source, width, height, longest, target = document.createElement("canvas")) {
  const scale = Math.min(1, longest / Math.max(width, height));
  target.width = Math.max(1, Math.round(width * scale));
  target.height = Math.max(1, Math.round(height * scale));
  target.getContext("2d").drawImage(source, 0, 0, target.width, target.height);
  return target;
}

export async function readImage(file, longest = 1600) {
  let bitmap;
  try { bitmap = await createImageBitmap(file); }
  catch { throw new Error(`${file.name || "That file"} is not an image this browser can read.`); }
  const canvas = fit(bitmap, bitmap.width, bitmap.height, longest);
  bitmap.close();
  return canvas;
}

/* Feedback */
export function toast(text, error = false, action = null) {
  const node = el("div", { class: "toast" + (error ? " error" : "") }, el("span", { text }),
    action && el("button", { class: "btn small", text: action.text, onclick: () => { node.remove(); action.run(); } }));
  $("toasts").append(node);
  setTimeout(() => { node.classList.add("out"); setTimeout(() => node.remove(), 300); }, action ? 9000 : error ? 6000 : 3500);
}

/* A steady colour for each person, from their name */
export function hue(name) {
  let h = 0;
  for (const ch of name || "") h = (h * 31 + ch.codePointAt(0)) % 360;
  return h;
}
export const personColour = name => `hsl(${hue(name)} 70% ${document.documentElement.classList.contains("light") ? 42 : 62}%)`;
export const css = name => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();

export function initials(name, size = "") {
  const letters = (name || "?").split(" ").map(w => [...w][0]).slice(0, 2).join("").toUpperCase();
  return el("div", { class: "initials " + size, text: letters, style: { background: personColour(name) } });
}

/* Widgets */
export function bar(label, value, { text, colour, mark } = {}) {
  const width = Math.max(0, Math.min(1, value ?? 0)) * 100 + "%";
  return el("div", { class: "bar" },
    el("span", { text: label, title: label }),
    el("em", { text: text ?? (value == null ? "-" : value.toFixed(2)) }),
    el("i", { class: mark != null ? "mark" : "", vars: { "--v": width, "--c": colour, "--m": mark != null ? mark * 100 + "%" : null } }));
}

export function ring(score, label = "quality") {
  const node = el("div", { class: "ring", role: "img", "aria-label": `${label} ${score} out of 100` });
  const colour = score >= 75 ? "var(--known)" : score >= 50 ? "var(--manual)" : "var(--unknown)";
  node.innerHTML = `<svg viewBox="0 0 112 112"><circle class="track" cx="56" cy="56" r="46"/><circle class="value" cx="56" cy="56" r="46" style="--c:${colour};stroke-dashoffset:289"/></svg><b>${score}</b>`;
  requestAnimationFrame(() => requestAnimationFrame(() => { node.querySelector(".value").style.strokeDashoffset = 289 * (1 - score / 100); }));
  return node;
}

export const percent = v => Math.round(v * 100) + "%";
export const clock = seconds => { const s = Math.max(0, Math.floor(seconds)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

export function download(name, blob) {
  const a = el("a", { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

/* Name shown for a face: one the person confirmed, or the recognised one */
export function shownName(face) {
  if (face.confirmed) return face.confirmed;
  return face.score != null && face.score >= state.threshold ? face.closest : null;
}

/* Should this face be hidden by the privacy blur? */
export function hidden(face) {
  const p = state.settings.privacy;
  return p === "all" || (p === "unknown" && !shownName(face));
}

export function dropTarget(node, onFiles) {
  node.addEventListener("dragover", e => { e.preventDefault(); node.classList.add("drop"); });
  node.addEventListener("dragleave", () => node.classList.remove("drop"));
  node.addEventListener("drop", e => { e.preventDefault(); node.classList.remove("drop"); if (e.dataTransfer.files.length) onFiles([...e.dataTransfer.files], e.dataTransfer); });
}
