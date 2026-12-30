// Photo, video and camera studios: they share the stage, the face strip and the inspector.
import { $, api, byTrack, hidden, clock, describe, download, dropTarget, el, emit, fit, jpeg, on, personColour, readImage, remember, shownName, src, state, toast } from "./core.js";
import { renderInspector } from "./inspector.js";
import { stage } from "./stage.js";

const video = $("video");
let mode = "photo", running = false, turn = 0, camera = null, stream = null, videoUrl = null, cameraStart = 0, frozen = false;
const presence = new Map();  // name -> { segments: [[from, to]], first, last }

const TEXT = {
  photo: ["Open photo", "Drop a photo here", "or open one, or try the sample with six people", "image/*"],
  video: ["Open video", "Drop a video here", "MP4 (H.264) or WebM; or try the sample", "video/*"],
  camera: ["", "Camera", "Press Start camera. Frames are analysed on this computer and not saved.", ""],
};

export const viewer = {
  enter(next) {
    this.leave();
    mode = next;
    const [choose, empty, sub, accept] = TEXT[mode];
    $("choose").querySelector("span").textContent = choose;
    $("file").accept = accept;
    $("empty-text").textContent = empty;
    $("empty-sub").textContent = sub;
    $("timeline").hidden = mode !== "video";
    $("attendance").hidden = mode !== "camera";
    presence.clear();
    renderPresence();
    buttons();
    renderInspector();
  },
  leave() {
    halt();
    turn++;
    setDrawing(false);
    if (videoUrl) { URL.revokeObjectURL(videoUrl); videoUrl = null; }
    video.onerror = null;
    video.removeAttribute("src");
    video.load();
    stage.clear();
  },
  get mode() { return mode; },
  togglePlay() { if (mode !== "photo" && !$("run").hidden) $("run").click(); },
};

/* Analysing ------------------------------------------------------------------------------------ */
function request(image, extra = {}) {
  const s = state.settings;
  return api("analyse", { image, detector: s.detector, threshold: state.threshold, recognise: s.recognise, ...extra });
}

async function analysePhoto() {
  if (mode !== "photo" || !stage.loaded) return;
  const mine = ++turn, manual = stage.faces.filter(f => f.manual).map(f => f.box);
  stage.busy(true);
  try {
    const result = await request(jpeg(stage.still));
    if (mine !== turn) return;
    // Faces drawn by hand are kept: measure them again on the new result.
    for (const box of manual) {
      try { result.faces.push((await api("manual", { image_id: result.image_id, box, threshold: state.threshold })).face); } catch { /* drop it */ }
    }
    stage.set({ ...result, recognise: state.settings.recognise });
    stage.hud(hudParts(result));
    if (!result.faces.length) toast("No faces found. Try the other detector, or draw a box round a face.");
    stage.busy(false);
    // Expression, age and gender arrive face by face after the names.
    for (const face of [...result.faces]) { if (mine !== turn) break; await describe(face); }
  } catch (error) { if (mine === turn) toast(error.message, true); }
  finally { if (mine === turn) stage.busy(false); }
}

function hudParts(result, live) {
  const named = result.faces.filter(shownName).length;
  return [
    live && ["LIVE", "live"],
    [`${result.faces.length} face${result.faces.length === 1 ? "" : "s"}`],
    state.settings.recognise && [`${named} known`],
    [`${state.settings.detector === "yunet" ? "YuNet" : "Haar"} ${result.detect_ms.toFixed(0)} ms`],
    state.settings.recognise && [`recognition ${result.recognise_ms.toFixed(0)} ms`],
  ].filter(Boolean);
}

async function openPhoto(file) {
  const mine = ++turn;
  try {
    const canvas = await readImage(file);
    if (mine !== turn || mode !== "photo") return;
    setDrawing(false);
    stage.result = null;
    stage.show(canvas);
    stage.set(null);
    await analysePhoto();
  } catch (error) { toast(error.message, true); }
}

/* Video and camera: send a frame, wait for the answer, show it, then take the next frame. */
async function loop() {
  const mine = ++turn;
  running = true;
  frozen = false;
  stream = Math.random().toString(36).slice(2);
  byTrack.clear();
  setDrawing(false);
  buttons();
  let shown = 0;
  while (running && mine === turn) {
    if (video.readyState >= 2 && video.videoWidth) {
      const frame = fit(video, video.videoWidth, video.videoHeight, 800), at = video.currentTime;
      try {
        const result = await request(jpeg(frame, 0.85), { stream });
        if (!running || mine !== turn) return;
        for (const face of result.faces) face.attributes ??= byTrack.get(face.track);
        stage.show(frame);
        stage.set({ ...result, recognise: state.settings.recognise }, { animate: false, keep: true });
        const fps = 1000 / Math.max(1, performance.now() - shown);
        shown = performance.now();
        stage.hud([...hudParts(result, true), [`${fps.toFixed(1)} fps`]]);
        note(result.faces, mode === "video" ? at : (Date.now() - cameraStart) / 1000);
      } catch (error) { if (mine === turn) { halt(); toast(error.message, true); } return; }
      if (mode === "video" && video.ended) { halt(); return; }
    }
    await new Promise(done => setTimeout(done, 10));
  }
}

function halt() {
  running = false;
  video.pause();
  buttons();
}

function stopCamera() {
  halt();
  if (camera) { camera.getTracks().forEach(t => t.stop()); camera = null; video.srcObject = null; }
  buttons();
}

function buttons() {
  $("choose").hidden = mode === "camera";
  $("sample").hidden = mode === "camera";
  $("run").hidden = mode === "photo" || (mode === "video" && !video.currentSrc);
  $("run").textContent = mode === "camera" ? (camera ? "Stop camera" : "Start camera") : running ? "Pause" : video.ended ? "Play again" : "Play";
  $("freeze").hidden = mode !== "camera" || !camera;
  $("freeze").textContent = running ? "Freeze frame" : "Resume";
}

function openVideo(source, owned) {
  stage.clear();
  presence.clear();
  renderPresence();
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = owned ? source : null;
  const mine = ++turn;
  video.onerror = () => { if (mine === turn && mode === "video" && video.error) { halt(); toast("This browser cannot play that video. Try MP4 (H.264) or WebM.", true); } };
  video.onloadedmetadata = () => renderPresence();
  video.src = source;
  play();
}

async function play() {
  try { await video.play(); } catch { buttons(); return; }
  loop();
}

$("run").onclick = async () => {
  if (mode === "video") return running ? halt() : play();
  if (camera) return stopCamera();
  $("run").disabled = true;
  try {
    const opened = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    if (mode !== "camera") return opened.getTracks().forEach(t => t.stop());
    camera = opened;
    video.removeAttribute("src");
    video.srcObject = camera;
    await video.play();
    cameraStart = Date.now();
    loop();
  } catch { stopCamera(); toast("The camera could not be opened. Check that it is connected, allowed and not in use.", true); }
  finally { $("run").disabled = false; }
};
$("freeze").onclick = () => {
  if (running) { turn++; running = false; frozen = true; buttons(); toast("Frame frozen. Click faces or draw one by hand."); }
  else { frozen = false; loop(); }
};

/* Who appears when ----------------------------------------------------------------------------- */
function note(faces, at) {
  const now = Date.now();
  for (const name of new Set(faces.map(shownName).filter(Boolean))) {
    const entry = presence.get(name) || { segments: [], first: now, last: now };
    const last = entry.segments.at(-1);
    if (last && at - last[1] <= 1.2 && at >= last[0]) last[1] = at;
    else entry.segments.push([at, at]);
    entry.last = now;
    presence.set(name, entry);
  }
  renderPresence(at);
}

function seen(entry) { return entry.segments.reduce((sum, [a, b]) => sum + (b - a), 0); }

function renderPresence(at) {
  if (mode === "video") {
    const length = video.duration || 0;
    $("timeline-sub").textContent = length ? `${clock(length)} long. Click a lane to jump there.` : "";
    const lanes = [...presence].sort((a, b) => a[1].segments[0][0] - b[1].segments[0][0]).map(([name, entry]) => {
      const track = el("div", { class: "track", vars: { "--c": personColour(name) }, title: `${name}: about ${seen(entry).toFixed(1)} s on screen` },
        entry.segments.map(([a, b]) => el("i", { style: { left: (a / length) * 100 + "%", width: Math.max(0.6, ((b - a) / length) * 100) + "%" } })),
        at != null && el("span", { class: "head", style: { left: (at / length) * 100 + "%" } }));
      track.onclick = e => {
        const r = track.getBoundingClientRect();
        video.currentTime = ((e.clientX - r.left) / r.width) * length;
        if (!running) video.addEventListener("seeked", stillFrame, { once: true });
      };
      return el("div", { class: "lane" }, el("span", { text: name }), track);
    });
    $("lanes").replaceChildren(...(lanes.length ? lanes : [el("p", { class: "sub", text: "Known people will appear here as the video plays." })]));
  } else if (mode === "camera") {
    const time = t => new Date(t).toLocaleTimeString();
    const rows = [...presence].map(([name, e]) => el("tr", {}, el("td", { text: name }), el("td", { text: time(e.first) }), el("td", { text: time(e.last) }), el("td", { text: `${seen(e).toFixed(0)} s` })));
    $("attendance-rows").replaceChildren(...(rows.length ? rows : [el("tr", {}, el("td", { colspan: 4, class: "sub", text: "Known people are logged here when the camera sees them." }))]));
    $("attendance-csv").disabled = !rows.length;
  }
}

/* A single frame of a paused video, so it can be inspected and drawn on */
async function stillFrame() {
  if (running || mode !== "video" || !video.videoWidth) return;
  const frame = fit(video, video.videoWidth, video.videoHeight, 800), mine = ++turn;
  stage.busy(true);
  try {
    const result = await request(jpeg(frame));
    if (mine !== turn) return;
    stage.show(frame);
    stage.set({ ...result, recognise: state.settings.recognise });
    stage.hud(hudParts(result));
  } catch (error) { toast(error.message, true); }
  finally { stage.busy(false); }
}

$("attendance-csv").onclick = () => {
  const quote = v => `"${String(v).replaceAll('"', '""')}"`;
  const lines = [["Person", "First seen", "Last seen", "Seconds seen"], ...[...presence].map(([n, e]) => [n, new Date(e.first).toISOString(), new Date(e.last).toISOString(), seen(e).toFixed(1)])];
  download("attendance.csv", new Blob(["﻿" + lines.map(l => l.map(quote).join(",")).join("\r\n")], { type: "text/csv" }));
};

/* Face strip ----------------------------------------------------------------------------------- */
const cards = new Map();
function renderStrip() {
  const strip = $("strip"), list = [];
  stage.faces.forEach((face, i) => {
    const key = face.id || "box" + i;
    let card = cards.get(key);
    if (!card) {
      card = el("button", { class: "face-card" }, el("img", { alt: "" }), el("span", { class: "tag" }), el("b"), el("small"));
      cards.set(key, card);
    }
    const name = shownName(face), img = card.querySelector("img");
    const thumb = face.thumb ? src(face.thumb) : crop(face.box);
    if (img.getAttribute("src") !== thumb) img.src = thumb;
    img.style.filter = hidden(face) ? "blur(7px)" : "";
    card.querySelector(".tag").className = "tag " + (face.manual ? "manual" : name ? "known" : "unknown");
    card.querySelector(".tag").textContent = face.manual ? "hand" : name ? "known" : state.settings.recognise ? "?" : "face";
    card.querySelector("b").textContent = name || (state.settings.recognise ? "Unknown" : `Face ${i + 1}`);
    card.querySelector("b").className = name ? "known" : "";
    const emotion = face.attributes?.emotion && Object.entries(face.attributes.emotion).sort((a, b) => b[1] - a[1])[0][0];
    card.querySelector("small").textContent = [face.score != null && !face.confirmed ? face.score.toFixed(2) : null, face.quality && `Q${face.quality.score}`, emotion].filter(Boolean).join(" · ");
    card.setAttribute("aria-pressed", i === stage.selected);
    card.setAttribute("aria-label", `${name || "Unknown"}, face ${i + 1}`);
    card.onclick = () => stage.select(i === stage.selected ? -1 : i);
    list.push(card);
  });
  for (const [key, card] of cards) if (!list.includes(card)) cards.delete(key);
  strip.replaceChildren(...list);
  strip.querySelector("[aria-pressed=true]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}
function crop([x, y, w, h]) {
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  c.getContext("2d").drawImage(stage.still, x, y, w, h, 0, 0, 96, 96);
  return c.toDataURL("image/jpeg", 0.8);
}
on("faces", renderStrip);
on("select", renderStrip);
on("threshold", () => { renderStrip(); if (stage.result) stage.hud(hudParts(stage.result, running)); });

/* Drawing a face by hand ----------------------------------------------------------------------- */
function setDrawing(on) {
  if (on && !stage.result?.image_id) { toast("Open a photo first, then draw.", true); on = false; }
  if (on && running) { turn++; running = false; video.pause(); frozen = true; buttons(); }
  stage.drawing = on;
  $("tool-draw").setAttribute("aria-pressed", on);
  $("stage").classList.toggle("drawing", on);
  $("draw-hint").hidden = !on;
}
export { setDrawing };
$("tool-draw").onclick = () => setDrawing(!stage.drawing);
on("drawn", async box => {
  stage.busy(true);
  try {
    const { face } = await api("manual", { image_id: stage.result.image_id, box, threshold: state.threshold });
    stage.add(face);
    describe(face);
    const name = shownName(face);
    toast(name ? `Added a face: looks like ${name} (${face.score.toFixed(2)}).` : "Added a face. Name it in the panel to save it.");
  } catch (error) { toast(error.message, true); }
  finally { stage.busy(false); }
});

/* Sources and tools ---------------------------------------------------------------------------- */
function open(file) {
  if (!file) return;
  if (mode === "photo") openPhoto(file);
  else if (mode === "video") openVideo(URL.createObjectURL(file), true);
}
$("file").onchange = e => { open(e.target.files[0]); e.target.value = ""; };
dropTarget($("stage"), files => { if (mode !== "camera") open(files[0]); });
$("sample").onclick = async () => {
  const wanted = mode;
  try {
    const reply = await fetch(wanted === "video" ? "samples/video.webm" : "samples/group.jpg");
    if (!reply.ok) throw new Error("The sample is missing. Create it with: python make_samples.py");
    const file = await reply.blob();
    if (mode === wanted) open(file);
  } catch (error) { toast(error.message, true); }
};
$("save").onclick = async () => download("faces.jpg", await stage.toBlob());

function setPrivacy(value) {
  state.settings.privacy = value;
  remember();
  document.querySelectorAll("[data-privacy]").forEach(b => b.setAttribute("aria-checked", b.dataset.privacy === value));
  stage.render();
  renderStrip();
  renderInspector();
}
export function cyclePrivacy() {
  const order = ["off", "unknown", "all"];
  setPrivacy(order[(order.indexOf(state.settings.privacy) + 1) % 3]);
  toast({ off: "Blur off", unknown: "Blurring unknown faces", all: "Blurring every face" }[state.settings.privacy]);
}
document.querySelectorAll("[data-privacy]").forEach(b => b.onclick = () => setPrivacy(b.dataset.privacy));
setPrivacy(state.settings.privacy);

on("settings", key => {
  if (["detector", "recognise"].includes(key) && mode === "photo") analysePhoto();
  if (key === "detector" || key === "recognise") emit("faces");
});
on("people", renderStrip);
on("described", renderStrip);
on("settings", key => { if (key === "analysis" && mode === "photo") stage.faces.forEach(describe); });
