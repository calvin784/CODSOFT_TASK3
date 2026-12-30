// Organise studio: many photos at once, known people found, unknown faces grouped by likeness.
import { $, api, dropTarget, el, emit, jpeg, loadPeople, on, personColour, readImage, shownName, src, state, toast } from "./core.js";
import { drawMap } from "./map.js";

let photos = [], groups = [], view = "groups", filter = null, busy = false, turn = 0;
const excluded = new Set();

async function addFiles(files) {
  files = files.filter(f => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif)$/i.test(f.name));
  if (!files.length) return toast("Those are not photos.", true);
  if (busy) return toast("Still working on the last photos.", true);
  busy = true;
  $("batch-progress").hidden = false;
  $("batch-drop").hidden = true;
  let done = 0, failed = 0;
  for (const file of files) {
    progress(done, files.length, file.name);
    try {
      const canvas = await readImage(file, 1280);
      const result = await api("analyse", { image: jpeg(canvas, 0.9), detector: state.settings.detector, threshold: state.threshold, attributes: false });
      const preview = document.createElement("canvas");
      const scale = 360 / Math.max(canvas.width, canvas.height);
      preview.width = canvas.width * scale; preview.height = canvas.height * scale;
      preview.getContext("2d").drawImage(canvas, 0, 0, preview.width, preview.height);
      photos.push({ file, name: file.name, preview: preview.toDataURL("image/jpeg", 0.8), faces: result.faces });
    } catch (error) { failed++; toast(`${file.name}: ${error.message}`, true); }
    done++;
  }
  progress(done, files.length);
  busy = false;
  setTimeout(() => { $("batch-progress").hidden = true; }, 800);
  $("batch-results").hidden = !photos.length;
  $("batch-drop").hidden = false;
  $("batch-clear").disabled = !photos.length;
  if (failed < files.length) toast(`Analysed ${files.length - failed} photo${files.length - failed === 1 ? "" : "s"}.`);
  await regroup();
}

function progress(done, total, name) {
  $("batch-progress").querySelector("i").style.width = (done / total) * 100 + "%";
  $("batch-progress").querySelector("span").textContent = name ? `${done + 1} of ${total}: ${name}` : `${done} of ${total} done`;
}

const allFaces = () => photos.flatMap(p => p.faces.map(f => ({ ...f, photo: p })));

async function regroup() {
  const mine = ++turn, faces = allFaces();
  const known = {}, unknown = [];
  for (const face of faces) {
    const name = shownName(face);
    if (name) (known[name] ??= []).push(face); else unknown.push(face);
  }
  let clusters = [];
  if (unknown.length) {
    try {
      clusters = (await api("cluster", { face_ids: unknown.map(f => f.id), threshold: +$("cluster-threshold").value })).groups;
    } catch (error) { toast(error.message, true); }
  }
  if (mine !== turn) return;
  const byId = new Map(unknown.map(f => [f.id, f]));
  const many = clusters.filter(c => c.length > 1), once = clusters.filter(c => c.length === 1).flat();
  groups = [
    ...Object.entries(known).sort((a, b) => b[1].length - a[1].length).map(([name, list]) => ({ name, faces: list })),
    ...many.map((ids, i) => ({ name: null, label: `Unknown person ${i + 1}`, faces: ids.map(id => byId.get(id)).filter(Boolean) })),
    ...(once.length ? [{ name: null, label: "Seen once", single: true, faces: once.map(id => byId.get(id)).filter(Boolean) }] : []),
  ];
  const people = Object.keys(known).length;
  $("batch-summary").textContent = `${photos.length} photos · ${faces.length} faces · ${people} known ${people === 1 ? "person" : "people"} · ${many.length} unknown group${many.length === 1 ? "" : "s"}`;
  render();
}

function render() {
  document.querySelectorAll("#batch-results .subtabs [data-view]").forEach(b => b.setAttribute("aria-selected", b.dataset.view === view));
  document.querySelectorAll("#batch-results .view").forEach(v => { v.hidden = v.dataset.view !== view; });
  if (view === "groups") renderGroups();
  if (view === "photos") renderPhotos();
  if (view === "map") renderMap();
}

function renderGroups() {
  $("groups").replaceChildren(...groups.map((group, n) => {
    const kept = group.faces.filter(f => !excluded.has(f.id));
    const mosaic = el("div", { class: "mosaic" }, group.faces.slice(0, 14).map(face => {
      const off = excluded.has(face.id);
      return el("button", { class: "btn", style: { padding: 0, minHeight: 0, border: 0, background: "none", opacity: off ? 0.3 : 1 }, title: off ? "Left out: click to include" : "Click to leave this face out", "aria-pressed": !off,
        onclick: () => { off ? excluded.delete(face.id) : excluded.add(face.id); renderGroups(); } },
      el("img", { src: src(face.thumb), alt: `Face from ${face.photo.name}` }));
    }), group.faces.length > 14 && el("span", { class: "more", text: `+${group.faces.length - 14}` }));
    const photoCount = new Set(group.faces.map(f => f.photo)).size;
    const card = el("article", { class: "group-card" + (group.name ? " known" : ""), style: { animationDelay: Math.min(n, 12) * 40 + "ms" } },
      el("header", {}, el("b", { text: group.name || group.label, style: group.name ? { color: personColour(group.name) } : {} }),
        el("span", { class: "sub", text: `${group.faces.length} face${group.faces.length === 1 ? "" : "s"} in ${photoCount} photo${photoCount === 1 ? "" : "s"}` })),
      mosaic);
    if (group.single) {
      card.append(el("p", { class: "sub", text: "Each looks like nobody else here. Lower the strictness to group them, or name them one at a time in the Photo studio." }));
    } else {
      const input = el("input", { list: "people-names", placeholder: group.name ? "Correct the name" : "Who is this?", "aria-label": "Name for this group", value: group.name || "" });
      const save = el("button", { class: "btn primary small", text: group.name ? "Save faces" : "Name group" });
      card.append(el("form", { class: "row", onsubmit: async e => {
        e.preventDefault();
        const name = input.value.trim();
        if (!name) return input.focus();
        if (!kept.length) return toast("Every face in this group is left out.", true);
        save.disabled = true;
        try {
          const reply = await api("people/add-faces", { name, face_ids: kept.map(f => f.id) });
          for (const photo of photos) for (const face of photo.faces) if (kept.some(k => k.id === face.id)) face.confirmed = reply.name;
          await loadPeople(reply);
          toast(`Saved ${reply.added} new face${reply.added === 1 ? "" : "s"} to ${reply.name}.`);
          await regroup();
        } catch (error) { toast(error.message, true); save.disabled = false; }
      } }, input, save));
    }
    return card;
  }));
}

function renderPhotos() {
  const names = {};
  let unknown = 0;
  for (const photo of photos) {
    const seen = new Set(photo.faces.map(shownName));
    for (const n of seen) if (n) names[n] = (names[n] || 0) + 1;
    if (seen.has(null)) unknown++;
  }
  const chip = (label, value, count) => el("button", { class: "chip", "aria-pressed": filter === value, onclick: () => { filter = value; renderPhotos(); } },
    value && value !== "?" ? el("i", { style: { background: personColour(value) } }) : null, `${label} (${count})`);
  $("photo-filter").replaceChildren(chip("All", null, photos.length), ...Object.entries(names).sort((a, b) => b[1] - a[1]).map(([n, c]) => chip(n, n, c)), unknown ? chip("Has unknown faces", "?", unknown) : null);
  const shown = photos.filter(p => filter == null || p.faces.some(f => filter === "?" ? !shownName(f) : shownName(f) === filter));
  $("photos").replaceChildren(...shown.map((photo, i) => {
    const who = [...new Set(photo.faces.map(shownName).filter(Boolean))];
    return el("button", { class: "photo-card", style: { animationDelay: Math.min(i, 16) * 25 + "ms" }, title: "Open in the Photo studio", onclick: () => emit("open-photo", photo.file) },
      el("img", { src: photo.preview, alt: photo.name }),
      el("div", {}, el("b", { text: photo.name }),
        el("span", { class: "sub", text: `${photo.faces.length} face${photo.faces.length === 1 ? "" : "s"}${who.length ? ": " + who.join(", ") : ""}` })));
  }));
}

async function renderMap() {
  const faces = allFaces(), byId = new Map(faces.map(f => [f.id, f]));
  try {
    const { points } = await api("space", { face_ids: faces.map(f => f.id) });
    drawMap($("batch-map"), points.map(p => p.kind === "face"
      ? { ...p, thumb: byId.get(p.id)?.thumb, name: shownName(byId.get(p.id) || {}), label: `${shownName(byId.get(p.id) || {}) || "Unknown"} · ${byId.get(p.id)?.photo.name}` }
      : p));
  } catch (error) { toast(error.message, true); }
}

$("batch-files").onchange = e => { addFiles([...e.target.files]); e.target.value = ""; };
dropTarget($("batch-drop"), files => addFiles(files));
on("organise-files", files => addFiles(files));
$("batch-clear").onclick = () => {
  photos = []; groups = []; excluded.clear(); filter = null;
  $("batch-results").hidden = true;
  $("batch-clear").disabled = true;
};
document.querySelectorAll("#batch-results .subtabs [data-view]").forEach(b => b.onclick = () => { view = b.dataset.view; render(); });
$("cluster-threshold").oninput = () => { $("cluster-shown").textContent = (+$("cluster-threshold").value).toFixed(2); };
$("cluster-threshold").onchange = regroup;
on("threshold", () => { if (photos.length && !$("organise").hidden) regroup(); });
on("people", () => { if (photos.length && !$("organise").hidden && view === "map") renderMap(); });
