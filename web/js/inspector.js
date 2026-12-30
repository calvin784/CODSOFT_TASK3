// Right-hand panel: everything about the selected face, or a summary and the settings.
import { $, api, bar, describe, el, hidden, emit, loadPeople, on, percent, personColour, remember, ring, shownName, src, state, toast } from "./core.js";
import { stage } from "./stage.js";

const panel = $("inspector"), info = el("div", { class: "info" });
let controls = null;

export function renderInspector() {
  // Do not rebuild under someone typing a name while a video plays.
  const typing = info.contains(document.activeElement) && document.activeElement.tagName === "INPUT";
  const face = stage.faces[stage.selected];
  if (!typing) info.replaceChildren(...(face ? details(face) : overview()));
  if (!controls) { controls = settings(); panel.replaceChildren(info, controls); }
}
on("select", face => { renderInspector(); if (face && !face.attributes) describe(face); });
on("described", face => { if (face === stage.faces[stage.selected]) renderInspector(); });
on("faces", renderInspector);
on("people", () => {
  if (controls) { const fresh = settings(); controls.replaceWith(fresh); controls = fresh; }
  renderInspector();
});

function details(face) {
  const name = shownName(face), index = stage.selected;
  const head = el("section", {},
    el("div", { class: "row", style: { justifyContent: "space-between" } },
      el("h3", { text: `Face ${index + 1} of ${stage.faces.length}` }),
      el("div", { class: "row" },
        el("button", { class: "btn small", "aria-label": "Previous face", text: "←", onclick: () => step(-1) }),
        el("button", { class: "btn small", "aria-label": "Next face", text: "→", onclick: () => step(1) }),
        el("button", { class: "btn small", text: "Close", onclick: () => stage.select(-1) }))),
    el("div", { class: "who" },
      face.thumb ? el("img", { src: src(face.thumb), alt: "The face as the recogniser sees it", title: "Aligned 112 x 112: what ArcFace sees", style: { filter: hidden(face) ? "blur(7px)" : "" } })
        : el("div", { class: "initials", text: "?", style: { width: "96px", height: "96px", borderRadius: "12px", background: "var(--raise)" } }),
      el("div", {},
        el("div", { class: "name " + (name ? "known" : "unknown"), text: name || "Unknown" }),
        el("div", { class: "badges" },
          face.manual && el("span", { class: "badge manual", text: "Drawn by hand" }),
          face.confirmed && el("span", { class: "badge", text: "Confirmed by you" }),
          face.confidence != null && el("span", { class: "badge", text: `Detector ${percent(face.confidence)} sure` }),
          face.track != null && el("span", { class: "badge", text: `Track #${face.track}` })))));

  const parts = [head];
  if (face.candidates?.length) {
    parts.push(el("section", {}, el("h3", { text: "Closest saved people" }),
      el("div", { class: "bars" }, face.candidates.map(c => bar(c.name, c.score, { colour: personColour(c.name), mark: state.threshold }))),
      el("p", { class: "sub", text: `The line marks the match threshold (${state.threshold.toFixed(2)}).` })));
  } else if (state.settings.recognise && !state.people.length) {
    parts.push(el("section", {}, el("p", { class: "sub", text: "No one is saved yet, so every face is Unknown. Name this face below to save it." })));
  }
  parts.push(fixer(face));
  if (face.quality) parts.push(quality(face));
  const attributes = face.attributes || {};
  if (!face.attributes && face.id && state.settings.analysis) parts.push(el("section", {}, el("h3", { text: "Expression and estimates" }), el("p", { class: "sub", text: "Working them out…" })));
  if (attributes.emotion) {
    const ranked = Object.entries(attributes.emotion).sort((a, b) => b[1] - a[1]);
    parts.push(el("section", {}, el("h3", { text: "Expression" }),
      el("div", { class: "bars" }, ranked.slice(0, 4).map(([label, p]) => bar(label, p, { text: percent(p), colour: "var(--violet)" })))));
  }
  if (attributes.age || attributes.gender) {
    parts.push(el("section", {}, el("h3", { text: "Estimates" }),
      el("dl", { class: "facts" },
        attributes.age && [el("dt", { text: "Age range" }), el("dd", { text: `${attributes.age.range} (${percent(attributes.age.confidence)})` })],
        attributes.gender && [el("dt", { text: "Gender" }), el("dd", { text: `${attributes.gender.label} (${percent(attributes.gender.confidence)})` })]),
      el("p", { class: "estimate", text: "Guesses from appearance by a small model. They are often wrong and say nothing about how a person identifies." })));
  }
  return parts;
}

function step(direction) {
  if (!stage.faces.length) return;
  stage.select((stage.selected + direction + stage.faces.length) % stage.faces.length);
}
export { step };

function fixer(face) {
  const input = el("input", { list: "people-names", maxlength: 60, placeholder: "Who is this?", "aria-label": "Name for this face", value: shownName(face) || "" });
  const save = el("button", { class: "btn primary", text: "Save" });
  const form = el("form", { class: "fix" },
    el("h3", { text: shownName(face) ? "Wrong name? Correct it" : "Name this face" }),
    el("div", { class: "row" }, input, save),
    el("p", { class: "sub", text: "Saves this face to that person, so they are recognised better next time." }),
    face.manual && el("button", { type: "button", class: "btn small danger", text: "Remove this box", onclick: () => {
      stage.result.faces.splice(stage.selected, 1);
      stage.select(-1);
      emit("faces");
    } }));
  if (!face.id) {
    save.disabled = input.disabled = true;
    form.querySelector(".sub").textContent = "Turn on recognition to name faces.";
  }
  form.onsubmit = async e => {
    e.preventDefault();
    const name = input.value.trim();
    if (!name) return input.focus();
    // A loose box or a wrong name can teach the app the wrong face, so check first.
    const other = face.closest && face.score >= 0.5 && face.closest.toLowerCase() !== name.toLowerCase();
    if (other && !confirm(`This face strongly matches ${face.closest} (${face.score.toFixed(2)}). Saving it as ${name} may make ${face.closest} be recognised as ${name}. Save anyway?`)) return;
    if (face.quality && face.quality.score < 40 && !confirm(`This face is poor quality (${face.quality.score}/100: ${face.quality.issues.join(", ") || "unclear"}). It may make recognition worse. Save anyway?`)) return;
    save.disabled = true;
    try {
      const reply = await api("people/add-faces", { name, face_ids: [face.id], threshold: state.threshold });
      face.confirmed = reply.name;
      await loadPeople(reply);
      toast(reply.added ? `Saved this face to ${reply.name}.` : `${reply.name} already has this face.`);
      stage.render();
      emit("faces");
      renderInspector();
    } catch (error) { toast(error.message, true); save.disabled = false; }
  };
  return el("section", {}, form);
}

function quality(face) {
  const q = face.quality, pose = face.pose;
  const rows = [["Sharpness", q.sharpness], ["Lighting", q.lighting], ["Face size", q.size], ["Facing camera", q.pose]];
  const section = el("section", {}, el("h3", { text: "Photo quality" }),
    el("div", { class: "metrics" }, ring(q.score),
      el("div", { class: "bars" }, rows.map(([label, v]) => bar(label, v, { text: percent(v), colour: v >= 0.75 ? "var(--known)" : v >= 0.5 ? "var(--manual)" : "var(--unknown)" })))),
    q.issues.length ? el("div", { class: "issues" }, q.issues.map(t => el("span", { text: t }))) : null);
  if (pose) {
    const x = Math.max(-1, Math.min(1, pose.yaw / 45)) * 34, y = Math.max(-1, Math.min(1, pose.pitch / 45)) * 34;
    const gauge = el("div", { class: "pose" });
    gauge.innerHTML = `<svg viewBox="-50 -50 100 100" role="img" aria-label="Head turned ${Math.round(pose.yaw)} degrees, tilted ${Math.round(pose.roll)} degrees">
      <circle class="ground" r="44"/><circle class="ground" r="22" stroke-dasharray="3 4"/><path class="ground" d="M-44 0H44M0-44V44" stroke-dasharray="2 5"/>
      <line class="tilt" x1="-30" y1="0" x2="30" y2="0" style="transform:rotate(${pose.roll}deg)"/>
      <circle class="dot" r="7" style="transform:translate(${x}px,${y}px)"/></svg>`;
    gauge.append(el("dl", { class: "facts" },
      el("dt", { text: "Turned" }), el("dd", { text: `${Math.abs(pose.yaw).toFixed(0)}° ${pose.yaw < -3 ? "left" : pose.yaw > 3 ? "right" : ""}` }),
      el("dt", { text: "Up/down" }), el("dd", { text: `${Math.abs(pose.pitch).toFixed(0)}° ${pose.pitch < -3 ? "up" : pose.pitch > 3 ? "down" : ""}` }),
      el("dt", { text: "Tilted" }), el("dd", { text: `${Math.abs(pose.roll).toFixed(0)}°` })));
    section.append(el("h3", { text: "Head pose (estimate)" }), gauge);
  }
  return section;
}

function overview() {
  const faces = stage.faces;
  if (!stage.result) {
    return [el("section", {}, el("h3", { text: "How to use" }),
      el("ol", { class: "sub", style: { margin: 0, paddingLeft: "18px", display: "grid", gap: "6px" } },
        el("li", { text: "Open a photo, video or the camera." }),
        el("li", { text: "Click a face to see who it is, its quality, pose and expression." }),
        el("li", { text: "Missed a face? Press Draw face and drag a box round it." }),
        el("li", { text: "Wrong or no name? Type the right one and save." })))];
  }
  const named = faces.filter(shownName), quality = faces.filter(f => f.quality).map(f => f.quality.score);
  const people = [...new Set(named.map(shownName))];
  return [el("section", {}, el("h3", { text: "In this picture" }),
    el("dl", { class: "facts" },
      el("dt", { text: "Faces" }), el("dd", { text: String(faces.length) }),
      el("dt", { text: "Recognised" }), el("dd", { text: String(named.length) }),
      el("dt", { text: "Drawn by hand" }), el("dd", { text: String(faces.filter(f => f.manual).length) }),
      quality.length && [el("dt", { text: "Average quality" }), el("dd", { text: String(Math.round(quality.reduce((a, b) => a + b, 0) / quality.length)) })]),
    people.length ? el("div", { class: "summary-people" }, people.map(p => el("button", { class: "chip", onclick: () => stage.select(faces.findIndex(f => shownName(f) === p)) },
      el("i", { style: { background: personColour(p) } }), p))) : null,
    faces.length ? el("p", { class: "sub", text: "Click a face, or use the arrow keys, for details." }) : null)];
}

function settings() {
  const s = state.settings;
  const threshold = el("input", { type: "range", min: 0.1, max: 0.7, step: 0.01, value: state.threshold, "aria-label": "Match threshold" });
  const shown = el("output", { text: state.threshold.toFixed(2) });
  threshold.oninput = () => {
    state.threshold = +threshold.value;
    s.threshold = state.threshold;
    shown.textContent = state.threshold.toFixed(2);
    remember();
    stage.render();
    emit("threshold");
  };
  threshold.onchange = () => { emit("faces"); renderInspector(); };
  const detector = el("select", {}, el("option", { value: "yunet", text: "YuNet (deep learning)" }), el("option", { value: "haar", text: "Haar cascade (classic)" }));
  detector.value = s.detector;
  detector.onchange = () => change("detector", detector.value);
  const check = (key, label, disabled) => {
    const box = el("input", { type: "checkbox", disabled });
    box.checked = s[key];
    box.onchange = () => change(key, box.checked);
    return el("label", { class: "check" }, box, label);
  };
  const models = state.models, any = models.emotion || models.age || models.gender;
  return el("section", { class: "settings" }, el("h3", { text: "Settings" }),
    el("label", {}, "Detector", detector),
    el("label", {}, el("span", {}, "Match threshold ", shown), threshold,
      el("span", { class: "sub", text: "Higher is stricter: fewer wrong names, more Unknown. At 0.40, 6 of 508 strangers were mistaken for someone saved; at 0.30 it was 56." })),
    check("recognise", "Recognise faces (ArcFace)"),
    check("analysis", any ? "Expression, age and gender" : "Expression, age and gender (models missing)", !any),
    check("landmarks", "Show landmarks"));
}

function change(key, value) {
  state.settings[key] = value;
  remember();
  emit("settings", key);
  if (key === "landmarks") stage.render();
}
