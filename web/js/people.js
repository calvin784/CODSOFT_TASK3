// People studio: saved people, their photos, the face map, and adding a person by hand.
import { $, api, bar, dropTarget, el, emit, fit, initials, jpeg, loadPeople, on, personColour, readImage, src, state, toast } from "./core.js";
import { drawMap } from "./map.js";

/* Gallery -------------------------------------------------------------------------------------- */
export function renderPeople() {
  const query = $("people-search").value.trim().toLowerCase();
  const list = state.people.filter(p => p.name.toLowerCase().includes(query));
  $("people-grid").replaceChildren(...(list.length ? list.map((p, i) => el("button", { class: "person", style: { animationDelay: Math.min(i, 16) * 30 + "ms" }, onclick: () => openPerson(p.id), "aria-label": `${p.name}, ${p.photos} photos` },
    p.thumb ? el("img", { src: src(p.thumb), alt: "" }) : initials(p.name),
    el("b", { text: p.name }),
    el("small", { text: `${p.photos} photo${p.photos === 1 ? "" : "s"}` + (p.consistency != null ? ` · consistency ${p.consistency.toFixed(2)}` : "") })))
    : [el("div", { class: "people-empty" }, el("p", { text: state.people.length ? "No names match." : "Nobody is saved yet." }),
      el("p", { class: "sub", text: state.people.length ? "" : "Add a person from your own photos, teach many at once in Data set, or add the four sample people." }))]));
  $("samples").hidden = state.people.length > 0;
  if (!$("people").hidden) renderPeopleMap();
}

async function renderPeopleMap() {
  try { drawMap($("people-map"), (await api("space", {})).points); } catch (error) { toast(error.message, true); }
}

$("people-search").oninput = renderPeople;
$("samples").onclick = async () => {
  $("samples").disabled = true;
  try { await loadPeople(await api("people/samples")); toast("Added four sample people from the LFW research dataset."); }
  catch (error) { toast(error.message, true); }
  $("samples").disabled = false;
};

/* One person ----------------------------------------------------------------------------------- */
async function openPerson(id) {
  let person;
  try { person = await api("people/get", { id }); } catch (error) { return toast(error.message, true); }
  const name = el("input", { value: person.name, maxlength: 60, "aria-label": "Name" });
  const body = $("person-body");
  body.replaceChildren(
    el("div", { class: "person-head" },
      person.thumb ? el("img", { src: src(person.thumb), alt: "" }) : initials(person.name),
      el("div", { style: { display: "grid", gap: "10px" } },
        el("h2", { id: "person-title", text: person.name, style: { color: personColour(person.name) } }),
        el("form", { class: "row", onsubmit: async e => {
          e.preventDefault();
          try {
            await loadPeople(await api("people/rename", { id, name: name.value }));
            toast("Saved the name. Using an existing name merges the two.");
            const again = state.people.find(p => p.name.toLowerCase() === name.value.trim().replace(/\s+/g, " ").toLowerCase());
            again ? openPerson(again.id) : $("person-dialog").close();
          } catch (error) { toast(error.message, true); }
        } }, name, el("button", { class: "btn", text: "Rename" })),
        person.consistency != null && bar("How alike their photos are", person.consistency, { colour: person.consistency > 0.5 ? "var(--known)" : "var(--manual)" }),
        el("button", { class: "btn small danger", style: { justifySelf: "start" }, text: "Delete this person", onclick: async () => {
          if (!confirm(`Delete ${person.name} and all their saved faces? This cannot be undone.`)) return;
          try { await loadPeople(await api("people/remove", { id })); $("person-dialog").close(); toast(`Deleted ${person.name}.`); }
          catch (error) { toast(error.message, true); }
        } }))),
    el("h3", { text: `Saved photos (${person.samples.length})` }),
    el("p", { class: "sub", text: "Fit shows how close each photo is to this person's average face. A low fit may be a wrong photo." }),
    el("div", { class: "samples" }, person.samples.map((s, i) => el("div", { class: "sample" },
      s.thumb ? el("img", { src: src(s.thumb), alt: `Photo ${i + 1}` }) : el("div", { class: "noimg", text: "no picture" }),
      el("div", {},
        el("span", { text: `fit ${s.fit.toFixed(2)}${s.quality ? ` · Q${s.quality.score}` : ""}`, class: s.fit < 0.45 ? "unknown" : "" }),
        el("button", { class: "btn small", text: "Remove", onclick: async () => {
          if (!confirm(person.samples.length === 1 ? `This is ${person.name}'s only photo, so they will be deleted. Continue?` : "Remove this photo?")) return;
          try { await loadPeople(await api("people/remove-sample", { id, index: i })); person.samples.length > 1 ? openPerson(id) : $("person-dialog").close(); }
          catch (error) { toast(error.message, true); }
        } }))))));
  if (!$("person-dialog").open) $("person-dialog").showModal();
}

/* Adding a person ------------------------------------------------------------------------------ */
let candidates = [];
const PROMPTS = ["Look straight at the camera", "Turn your head a little to the left", "Turn a little to the right", "Lift your chin a little", "Now smile"];
let promptIndex = 0, capture = null;

async function addCandidate(canvas, label) {
  const tile = { id: null, label, busy: true };
  candidates.push(tile);
  renderCandidates();
  try {
    const result = await api("analyse", { image: jpeg(canvas), threshold: state.threshold, attributes: false });
    if (!result.faces.length) throw new Error("no face found");
    // In a group photo every face is offered, and the person adding it picks the right one.
    const found = result.faces.sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3]).slice(0, 12).map(face => {
      const other = face.closest && face.score >= state.threshold && face.closest.toLowerCase() !== $("enrol-name").value.trim().toLowerCase();
      return { id: face.id, label, photo: tile, thumb: face.thumb, quality: face.quality, closest: face.closest, score: face.score, many: result.faces.length,
        selected: face.quality.score >= 45 && result.faces.length === 1 && !other };
    });
    const at = candidates.indexOf(tile);
    if (at >= 0) candidates.splice(at, 1, ...found);
  } catch (error) { tile.error = error.message; }
  tile.busy = false;
  renderCandidates();
}

function renderCandidates() {
  const name = $("enrol-name").value.trim().toLowerCase();
  $("candidates").replaceChildren(...candidates.map((c, i) => {
    if (c.busy) return el("div", { class: "candidate" }, el("div", { style: { aspectRatio: "1", display: "grid", placeItems: "center" }, class: "sub", text: "Checking…" }));
    if (c.error) return el("div", { class: "candidate bad", title: c.label }, el("div", { style: { aspectRatio: "1" } }), el("span", { class: "why", text: `${c.label}: ${c.error}` }));
    const warn = [];
    if (c.many > 1 && !c.selected) warn.push(`one of ${c.many} faces: click if this is them`);
    if (c.quality.issues.length) warn.push(c.quality.issues.join(", "));
    if (c.closest && c.score >= state.threshold && c.closest.toLowerCase() !== name) warn.push(`looks like ${c.closest} (${c.score.toFixed(2)})`);
    const colour = c.quality.score >= 75 ? "var(--known)" : c.quality.score >= 50 ? "var(--manual)" : "var(--unknown)";
    return el("button", { class: "candidate" + (warn.length ? " bad" : ""), "aria-pressed": !!c.selected, title: `${c.label}. Click to ${c.selected ? "leave out" : "include"}.`, onclick: () => {
      c.selected = !c.selected;
      if (c.selected) for (const o of candidates) if (o !== c && o.photo === c.photo) o.selected = false;  // nobody is in a photo twice
      renderCandidates();
    } },
      el("img", { src: src(c.thumb), alt: c.label }),
      el("span", { class: "q", text: `Q${c.quality.score}`, vars: { "--c": colour } }),
      warn.length ? el("span", { class: "why", text: warn.join("; ") }) : null);
  }));
  const chosen = candidates.filter(c => c.selected && c.id).length, typed = !!$("enrol-name").value.trim();
  $("enrol-save").disabled = !chosen || !typed;
  $("enrol-save").textContent = chosen ? `Save ${chosen} photo${chosen === 1 ? "" : "s"}${typed ? " of " + $("enrol-name").value.trim() : ""}` : "Save person";
  const steps = document.querySelectorAll("#enrol .steps li");
  steps[0].classList.toggle("done", typed);
  steps[1].classList.toggle("done", candidates.some(c => c.id));
  steps[2].classList.toggle("done", false);
  const scores = candidates.filter(c => c.selected && c.quality).map(c => c.quality.score);
  $("enrol-note").textContent = !scores.length ? "Several photos with different angles and lighting make recognition more reliable."
    : scores.length < 3 ? `Average quality ${Math.round(scores.reduce((a, b) => a + b) / scores.length)}. Three or more photos work better.`
    : `Average quality ${Math.round(scores.reduce((a, b) => a + b) / scores.length)} over ${scores.length} photos. Good.`;
}

$("enrol-name").oninput = renderCandidates;
async function addPhotos(files) {
  $("enrol-name").focus({ preventScroll: true });
  if (innerWidth <= 1100) $("enrol").scrollIntoView();  // the panel is below the map on narrow screens
  for (const file of files) {
    try { await addCandidate(await readImage(file, 1280), file.name); } catch (error) { toast(error.message, true); }
  }
}
$("enrol-files").onchange = e => {
  const files = [...e.target.files];
  e.target.value = "";
  addPhotos(files);
};
on("enrol-files", addPhotos);
dropTarget($("enrol"), files => addPhotos(files));
$("enrol-save").onclick = async () => {
  const name = $("enrol-name").value.trim(), chosen = candidates.filter(c => c.selected && c.id);
  $("enrol-save").disabled = true;
  try {
    const reply = await api("people/add-faces", { name, face_ids: chosen.map(c => c.id) });
    await loadPeople(reply);
    toast(`Saved ${reply.added} photo${reply.added === 1 ? "" : "s"} of ${reply.name}.`, false, { text: "Try a photo", run: () => emit("mode", "photo") });
    candidates = [];
    $("enrol-name").value = "";
    renderCandidates();
    document.querySelectorAll("#enrol .steps li").forEach(li => li.classList.add("done"));
    setTimeout(() => document.querySelectorAll("#enrol .steps li").forEach(li => li.classList.remove("done")), 1600);
  } catch (error) { toast(error.message, true); renderCandidates(); }
};

/* Guided camera capture */
$("enrol-camera").onclick = async () => {
  if (capture) return;
  try {
    capture = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    $("capture-video").srcObject = capture;
    await $("capture-video").play();
    $("capture").hidden = false;
    promptIndex = 0;
    $("capture-prompt").textContent = PROMPTS[0];
  } catch { stopCapture(); toast("The camera could not be opened. Check that it is connected, allowed and not in use.", true); }
};
export function stopCapture() {
  if (capture) capture.getTracks().forEach(t => t.stop());
  capture = null;
  $("capture-video").srcObject = null;
  $("capture").hidden = true;
}
export function shoot() {
  const v = $("capture-video");
  if (!capture || !v.videoWidth) return;
  const frame = fit(v, v.videoWidth, v.videoHeight, 1280);
  addCandidate(frame, `Camera: ${PROMPTS[promptIndex].toLowerCase()}`);
  promptIndex = (promptIndex + 1) % PROMPTS.length;
  $("capture-prompt").textContent = PROMPTS[promptIndex];
  v.animate?.([{ filter: "brightness(2.5)" }, { filter: "none" }], { duration: 250 });
}
$("capture-shot").onclick = shoot;
$("capture-stop").onclick = stopCapture;
export const capturing = () => !!capture;

on("people", () => {
  $("people-names").replaceChildren(...state.people.map(p => el("option", { value: p.name })));
  $("people-count").textContent = state.people.length;
  renderPeople();
});
