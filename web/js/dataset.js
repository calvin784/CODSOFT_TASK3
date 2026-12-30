// Data set studio: learn many people from a labelled folder or ZIP, check the labels, measure, save.
import { $, api, dropTarget, el, emit, jpeg, loadPeople, personColour, readImage, remember, src, state, toast } from "./core.js";
import { drawScores } from "./scores.js";
import { readZip } from "./zip.js";

const PHOTO = /\.(jpe?g|png|webp|bmp|gif|pgm|ppm|tiff?)$/i;
const STEPS = ["choose", "plan", "read", "review", "save"];
let files = [], layout = null, options = { by: "auto", limit: 20 };
let run = null;       // the reading in progress: { id, stopped, failed }
let review = null, faces = [], tab = "check", apart = new Set(), skipped = new Set(), trial = null;

const plural = (n, one, many = one + "s") => `${n.toLocaleString()} ${n === 1 ? one : many}`;

function show(step, ...content) {
  $("ds-steps").querySelectorAll("li").forEach((li, i) => {
    li.classList.toggle("done", i < STEPS.indexOf(step) || step === "save");
    li.toggleAttribute("aria-current", i === STEPS.indexOf(step));
  });
  $("ds-choose").hidden = step !== "choose";
  $("ds-body").replaceChildren(...content.flat().filter(Boolean));
}

function startOver() {
  if (run) run.stopped = true;
  files = []; layout = review = run = trial = null; faces = [];
  apart = new Set(); skipped = new Set(); tab = "check"; options = { by: "auto", limit: options.limit };
  show("choose");
}

/* 1. Choose ------------------------------------------------------------------------------------ */
async function open(found) {
  files = found.filter(f => PHOTO.test(f.path) && !/(^|\/)(\.|__MACOSX)/.test(f.path)).sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
  if (!files.length) return toast("There are no photos in there.", true);
  await makePlan();
}

const fromFiles = list => list.map(file => ({ path: file.webkitRelativePath || file.name, get: async () => file }));

async function fromEntries(entries) {
  const found = [];
  async function walk(entry) {
    if (entry.isFile) {
      const file = await new Promise((done, fail) => entry.file(done, fail));
      found.push({ path: entry.fullPath.slice(1), get: async () => file });
      return;
    }
    const reader = entry.createReader();
    for (;;) {  // a folder is handed over about 100 entries at a time
      const some = await new Promise((done, fail) => reader.readEntries(done, fail));
      if (!some.length) return;
      for (const child of some) await walk(child);
    }
  }
  for (const entry of entries) await walk(entry);
  return found;
}

async function take(list, transfer) {
  // The dropped folders must be asked for before the first await: the browser forgets them after it.
  const entries = [...(transfer?.items || [])].map(item => item.webkitGetAsEntry?.()).filter(Boolean);
  try {
    const zip = list.find(f => /\.zip$/i.test(f.name));
    if (zip) await open(await readZip(zip));
    else await open(entries.some(e => e.isDirectory) ? await fromEntries(entries) : fromFiles(list));
  } catch (error) { toast(error.message, true); }
}

dropTarget($("ds-drop"), take);
for (const id of ["ds-folder", "ds-zip"]) $(id).onchange = e => { const list = [...e.target.files]; e.target.value = ""; if (list.length) take(list); };
$("ds-practice").onclick = async () => {
  $("ds-practice").disabled = true;
  try {
    const reply = await fetch("/samples/dataset.zip");
    if (!reply.ok) throw new Error("The practice data set is missing. Build it with: python make_samples.py");
    await take([new File([await reply.blob()], "practice.zip")]);
  } catch (error) { toast(error.message, true); }
  $("ds-practice").disabled = false;
};
$("ds-own").onchange = e => { const list = [...e.target.files]; e.target.value = ""; if (list.length) { emit("mode", "people"); emit("enrol-files", list); } };
$("ds-own-camera").onclick = () => { emit("mode", "people"); $("enrol-camera").click(); };

/* 2. Check the names --------------------------------------------------------------------------- */
async function makePlan() {
  try { layout = await api("dataset/plan", { paths: files.map(f => f.path), ...options }); }
  catch (error) { return toast(error.message, true); }
  const use = layout.photos.filter(p => p.use), tests = use.filter(p => p.test).length;
  const pick = (label, value) => el("button", { role: "radio", "aria-checked": layout.by === value, text: label, onclick: () => { options.by = value; makePlan(); } });
  const limit = el("select", { "aria-label": "Photos to use for each person", onchange: e => { options.limit = +e.target.value; makePlan(); } },
    [5, 10, 20, 40].map(n => el("option", { value: n, selected: n === options.limit, text: `up to ${n}` })));
  const named = layout.photos.length - layout.unlabelled;
  show("plan", el("div", { class: "card ds-plan" },
    el("h2", { text: layout.people.length ? `${plural(layout.people.length, "person", "people")} in ${plural(named, "photo")}` : "No names found" }),
    el("p", { class: "sub", text: !layout.people.length
      ? "Names come from folders (Tom Hanks/1.jpg) or file names (Tom_Hanks_1.jpg), and these have neither. You can still group the photos by face and name each group."
      : [tests && `${plural(tests, "photo")} from the test folder will only be used to measure accuracy.`,
         layout.unlabelled && `${plural(layout.unlabelled, "photo")} without a name can be recognised afterwards.`].filter(Boolean).join(" ") || "Check that these are the names of people." }),
    el("div", { class: "ds-options" },
      el("div", { class: "field" }, "Names come from", el("div", { class: "seg", role: "radiogroup", "aria-label": "Names come from" }, pick("Folders", "folder"), pick("File names", "file"))),
      layout.people.length ? el("label", { class: "field" }, "Photos for each person", limit) : null),
    el("div", { class: "summary-people" }, layout.people.slice(0, 80).map(p => el("span", { class: "chip ds-name" }, el("i", { style: { background: personColour(p.name) } }), p.name, el("small", { text: p.photos }))),
      layout.people.length > 80 && el("span", { class: "sub", text: `and ${layout.people.length - 80} more` })),
    el("div", { class: "row" },
      layout.people.length ? el("button", { class: "btn primary", text: `Read ${plural(use.length, "photo")}`, onclick: read })
        : el("button", { class: "btn primary", text: "Group them by face", onclick: () => recognise(files) }),
      el("button", { class: "btn", text: "Choose another", onclick: startOver }))));
}

/* 3. Read the photos --------------------------------------------------------------------------- */
async function pack(blob, name) {
  try { return jpeg(await readImage(blob, 1280), 0.92); }
  catch {  // formats the browser cannot show, such as PGM and TIFF, go to the server as they are
    if (blob.size > 14_000_000) throw new Error(`${name} is too large.`);
    return new Promise((done, fail) => {
      const reader = new FileReader();
      reader.onload = () => done(reader.result.split(",")[1]);
      reader.onerror = () => fail(new Error(`${name} could not be read.`));
      reader.readAsDataURL(blob);
    });
  }
}

async function read() {
  const mine = run = { id: Math.random().toString(36).slice(2) + Date.now().toString(36), stopped: false, failed: [] };
  const queue = layout.photos.filter(p => p.use).map(p => ({ ...p, file: files[p.index] }));
  faces = [];
  const bar = el("i"), label = el("span"), wall = el("div", { class: "ds-wall", "aria-hidden": "true" });
  show("read", el("div", { class: "progress", role: "status" }, bar, label),
    el("div", { class: "row ds-reading" }, el("p", { class: "sub", text: "Finding the face in each photo and turning it into 512 numbers." }),
      el("button", { class: "btn small", text: "Stop here", title: "Review the photos read so far", onclick: () => { mine.stopped = true; } })), wall);
  const started = performance.now();
  let done = 0, next = 0;
  const progress = () => {
    const each = (performance.now() - started) / Math.max(done, 1), left = Math.ceil((queue.length - done) * each / 1000);
    bar.style.width = done / queue.length * 100 + "%";
    label.textContent = `${done} of ${queue.length}` + (done > 5 && left > 1 ? ` · about ${left > 90 ? Math.round(left / 60) + " minutes" : left + " seconds"} left` : "");
  };
  async function worker() {
    while (next < queue.length && !mine.stopped) {
      const photo = queue[next++], short = photo.file.path.split("/").pop();
      try {
        const reply = await api("dataset/add", { dataset: mine.id, file: short, name: photo.name, test: photo.test, image: await pack(await photo.file.get(), short) });
        faces[reply.photo] = reply.faces;
        if (reply.faces[0]) wall.append(el("img", { src: src(reply.faces[0]), alt: "", style: { borderColor: personColour(photo.name) } }));
      } catch (error) { mine.failed.push(`${photo.name} / ${short}: ${error.message}`); }
      done++;
      if (run === mine) progress();
    }
  }
  progress();
  await Promise.all([worker(), worker()]);  // one photo is prepared while the server reads the other
  if (run !== mine) return;
  if (!faces.length) { toast(mine.failed[0] || "Nothing was read.", true); return makePlan(); }
  await change("review");
}

/* 4. Review ------------------------------------------------------------------------------------ */
async function change(action, body = {}) {
  try { review = await api("dataset/" + action, { dataset: run.id, ...body }); }
  catch (error) { toast(error.message, true); return; }
  review.photos.forEach((p, i) => { p.number = i; });
  renderReview();
}
const choose = (photo, choice, name) => change("choose", { photo: photo.number, choice, name });
const thumb = (photo, alt = "") => el("img", { src: src(faces[photo.number]?.[photo.face ?? 0]), alt });
const twinKey = names => [...names].sort().join("\n");

const checks = () => review.photos.filter(p => p.state === "check");
const openTwins = () => review.twins.filter(t => !apart.has(twinKey(t.names)));
const openSaved = () => review.saved.filter(s => !apart.has(twinKey([s.name, "saved:" + s.saved])));
const ready = () => review.photos.filter(p => p.state === "good" && !p.test && !skipped.has(p.name));
const people = () => [...new Set(review.photos.map(p => p.name))].sort((a, b) => a.localeCompare(b));
const at = threshold => review.scores.curve.reduce((a, b) => Math.abs(b.threshold - threshold) < Math.abs(a.threshold - threshold) ? b : a);

function renderReview() {
  const waiting = checks().length + openTwins().length + openSaved().length, good = ready(), who = new Set(good.map(p => p.name)).size;
  const { tested } = review.scores, point = at(state.threshold);
  const tile = (value, label, view, tone) => el("button", { class: "tile", onclick: () => { tab = view; renderReview(); } }, el("b", { text: value, class: tone }), el("span", { text: label }));
  const views = [["check", `Needs a look (${waiting})`], ["people", `People (${people().length})`], ["score", "How well it works"]];
  const view = tab === "people" ? peopleView() : tab === "score" ? scoreView() : checkView();
  show("review",
    el("div", { class: "tiles" },
      tile(who.toLocaleString(), who === 1 ? "person ready" : "people ready", "people"),
      tile(good.length.toLocaleString(), good.length === 1 ? "photo ready" : "photos ready", "people"),
      tile(waiting.toLocaleString(), waiting === 1 ? "thing to check" : "things to check", "check", waiting ? "unknown" : "known"),
      tile(tested ? `${point.right}/${tested}` : "-", tested ? "named correctly in the test" : "not enough photos to test", "score")),
    el("div", { class: "subtabs", role: "tablist", "aria-label": "Review" }, views.map(([id, text]) => el("button", { role: "tab", "aria-selected": tab === id, text, onclick: () => { tab = id; renderReview(); } }))),
    view,
    el("div", { class: "ds-save" },
      el("span", { class: "sub", text: waiting ? "Photos you have not settled are left out." : "Everything is settled." }),
      el("button", { class: "btn", text: "Start over", onclick: () => { if (confirm("Forget this data set? Nothing has been saved from it.")) startOver(); } }),
      el("button", { class: "btn primary", disabled: !good.length, text: `Save ${plural(good.length, "photo")} of ${plural(who, "person", "people")}`, onclick: save })));
}

function checkView() {
  const cards = [
    ...openTwins().map(t => pairCard(t.names, `These look like the same person (${t.score.toFixed(2)})`,
      { text: `Join as ${t.names[0]}`, onclick: () => change("rename", { name: t.names[1], to: t.names[0] }) }, "Different people")),
    ...openSaved().map(s => pairCard([s.name], `Looks like ${s.saved}, who is already saved`,
      { text: `Use the name ${s.saved}`, onclick: () => change("rename", { name: s.name, to: s.saved }) }, "Different people", [s.name, "saved:" + s.saved])),
    ...checks().map(photoCard),
  ];
  const missed = review.photos.filter(p => p.state === "none").map(p => `${p.name}: ${p.file}`), failed = run.failed;
  return el("div", { class: "ds-view" },
    cards.length ? el("div", { class: "ds-checks" }, cards) : el("div", { class: "people-empty" }, el("p", { text: "Nothing needs a look." }), el("p", { class: "sub", text: "The photos of each person agree with each other." })),
    listing(missed, `No clear face in ${plural(missed.length, "photo")}`), listing(failed, `${plural(failed.length, "file")} could not be read`));
}
const listing = (lines, title) => lines.length ? el("details", { class: "card" }, el("summary", { text: title }), el("ul", {}, lines.map(text => el("li", { text })))) : null;

function examples(name, count = 4) {
  return review.photos.filter(p => p.name === name && p.state === "good").slice(0, count).map(p => thumb(p, name));
}

function pairCard(names, why, action, no, key = names) {
  return el("article", { class: "group-card" }, el("header", {}, el("b", { text: names.join(" and ") })),
    names.map(n => el("div", { class: "ds-row" }, examples(n, 5))), el("p", { class: "sub", text: why }),
    el("div", { class: "row" }, el("button", { class: "btn primary small", ...action }), el("button", { class: "btn small", text: no, onclick: () => { apart.add(twinKey(key)); renderReview(); } })));
}

function photoCard(photo) {
  const all = faces[photo.number] || [], others = examples(photo.name), rival = photo.rival && photo.other >= review.same ? photo.rival : null;
  return el("article", { class: "group-card" },
    el("header", {}, el("b", { text: photo.name, style: { color: personColour(photo.name) } }), el("span", { class: "sub ds-file", text: photo.file, title: photo.file })),
    el("div", { class: "ds-versus" },
      el("div", {}, el("small", { text: all.length > 1 ? "Click the right face" : "This photo" }), el("div", { class: "ds-row" }, all.map((face, n) =>
        el("button", { class: "ds-face", "aria-pressed": n === photo.face, title: `This face is ${photo.name}`, onclick: () => choose(photo, n) }, el("img", { src: src(face), alt: `Face ${n + 1} in ${photo.file}` }))))),
      others.length ? el("div", {}, el("small", { text: `Others of ${photo.name}` }), el("div", { class: "ds-row" }, others)) : null),
    el("p", { class: "sub", text: photo.why + (rival && !photo.why.includes(rival) ? `. It looks like ${rival} (${photo.other.toFixed(2)})` : "") + "." }),
    el("div", { class: "row" },
      rival && el("button", { class: "btn primary small", text: `It is ${rival}`, onclick: () => choose(photo, photo.face, rival) }),
      photo.face != null && el("button", { class: "btn small", text: `It is ${photo.name}`, onclick: () => choose(photo, photo.face) }),
      el("button", { class: "btn small", text: "Leave out", onclick: () => choose(photo, "out") })));
}

function peopleView() {
  return el("div", { class: "groups" }, people().map(name => {
    const photos = review.photos.filter(p => p.name === name && p.face != null), good = photos.filter(p => p.state === "good" && !p.test).length;
    const input = el("input", { value: name, maxlength: 60, "aria-label": `Name of ${name}` });
    input.onchange = () => {
      const to = input.value.trim(), other = people().find(n => n !== name && n.toLowerCase() === to.toLowerCase());
      if (!to || to === name || (other && !confirm(`Join ${name} with ${other}? This cannot be undone without starting over.`))) { input.value = name; return; }
      if (skipped.delete(name)) skipped.add(other || to);
      change("rename", { name, to });
    };
    return el("article", { class: "group-card" + (skipped.has(name) ? " ds-skipped" : good ? " known" : "") },
      el("header", {}, el("label", { class: "ds-keep" }, el("input", { type: "checkbox", checked: !skipped.has(name), onchange: () => { skipped.delete(name) || skipped.add(name); renderReview(); } }), "Save"),
        el("span", { class: "sub", text: `${good} of ${plural(photos.length, "photo")}` })),
      input,
      el("div", { class: "mosaic" }, photos.map(p => {
        const used = p.state === "good";
        return el("button", { class: "ds-tile", "aria-pressed": used, title: `${p.file}${p.why ? ": " + p.why : ""}. Click to ${used ? "leave out" : "use"}.`, onclick: () => choose(p, used ? "out" : p.state === "out" ? "auto" : p.face) }, thumb(p, p.file), p.test && el("small", { text: "test" }));
      })));
  }));
}

function scoreView() {
  const { tested, strangers, split, curve } = review.scores;
  if (!tested) return el("div", { class: "people-empty" }, el("p", { text: "There is nothing to test yet." }), el("p", { class: "sub", text: "A person needs at least two photos: one to learn from and one to be tested on." }));
  const start = trial ?? state.threshold, chart = el("div", { class: "scores" }), numbers = el("div", { class: "tiles small" }), mistakes = el("div");
  const shown = el("output", {}), use = el("button", { class: "btn small", onclick: () => { state.settings.threshold = trial; remember(); state.threshold = trial; trial = null; emit("threshold"); renderReview(); } });
  const slider = el("input", { type: "range", min: curve[0].threshold, max: curve.at(-1).threshold, step: 0.01, value: start, "aria-label": "Match threshold" });
  const rows = review.photos.filter(p => p.tested && p.own != null);
  const draw = drawScores(chart, [
    { label: "Same person", note: "most alike photo of the same person", colour: "var(--series-1)", values: rows.map(p => p.own) },
    { label: "Someone else", note: "most alike photo of anybody else", colour: "var(--series-2)", values: review.photos.filter(p => p.tested && p.other != null).map(p => p.other) }]);
  function update() {
    trial = +slider.value;
    const point = at(trial), tile = (value, label) => el("div", { class: "tile" }, el("b", { text: value }), el("span", { text: label }));
    shown.textContent = trial.toFixed(2);
    numbers.replaceChildren(tile(`${point.right} of ${tested}`, "named correctly"), tile(point.unknown, "left unknown"), tile(point.wrong, "given a wrong name"),
      strangers ? tile(`${point.strangers} of ${strangers}`, "mistaken for someone else if they were not saved") : null);
    use.hidden = Math.abs(trial - state.threshold) < 0.005;
    use.textContent = `Use ${trial.toFixed(2)} in the whole app`;
    draw(trial);
    const bad = rows.map(p => ({ p, top: Math.max(p.own, p.other ?? -1) })).filter(({ p, top }) => top < trial || (p.other ?? -1) > p.own);
    mistakes.replaceChildren(...(bad.length ? [el("h3", { text: `Photos it got wrong (${bad.length})` }), el("div", { class: "ds-mistakes" }, bad.slice(0, 60).map(({ p, top }) => el("div", {}, thumb(p, p.file),
      el("span", {}, el("b", { text: p.name }), el("small", { class: "sub", text: top < trial ? `left unknown, best match ${top.toFixed(2)}` : `named ${p.rival} (${p.other.toFixed(2)})` }), el("small", { class: "sub ds-file", text: p.file })))))] : [el("p", { class: "sub", text: "It got none of them wrong at this threshold." })]));
  }
  slider.oninput = update;
  update();
  const alone = people().filter(n => review.photos.filter(p => p.name === n && p.face != null && p.state !== "out").length < 2).length;
  return el("div", { class: "ds-view" }, el("div", { class: "card ds-score" },
    el("p", { text: split ? "The photos in the test folder were named using only the others." : "Each photo was hidden in turn, then named using only the other photos, as if it had never been seen." }),
    el("p", { class: "sub", text: (checks().length && !split ? "Photos that still need a look are included, so a wrong label counts as a mistake. " : "") + (alone ? `${plural(alone, "person has", "people have")} a single photo and could not be tested.` : "") }),
    numbers,
    el("label", { class: "inline" }, "Match threshold", slider, shown), use, chart,
    el("p", { class: "sub", text: "The further apart the two shapes are, the easier these people are to tell apart. Photos right of the line count as a match." }),
    el("details", {}, el("summary", { text: "Show as a table" }), el("table", { class: "ds-table" }, el("thead", {}, el("tr", {}, ["Threshold", "Correct", "Unknown", "Wrong name", "Strangers mistaken"].map(text => el("th", { text })))),
      el("tbody", {}, curve.filter((_, i) => i % 5 === 0).map(c => el("tr", {}, [c.threshold.toFixed(2), c.right, c.unknown, c.wrong, c.strangers].map(text => el("td", { text })))))))), mistakes);
}

/* 5. Save -------------------------------------------------------------------------------------- */
async function save() {
  let result;
  try {
    ({ result } = await api("dataset/save", { dataset: run.id, skip: [...skipped] }));
    await loadPeople();
  } catch (error) { return toast(error.message, true); }
  const loose = layout.photos.filter(p => !p.name).map(p => files[p.index]);
  const notes = [result.already && `${plural(result.already, "photo")} had been saved before.`, result.full && `${plural(result.full, "photo")} did not fit: a person can have 40.`].filter(Boolean).join(" ");
  const undo = el("button", { class: "btn", text: "Undo", onclick: async () => {
    try { await loadPeople(await api("people/undo", { batch: result.batch })); toast("Took back everything this data set saved."); change("review"); }
    catch (error) { toast(error.message, true); }
  } });
  show("save", el("div", { class: "card ds-done" },
    el("div", { class: "ds-row" }, result.names.slice(0, 12).flatMap(n => examples(n, 1))),
    el("h2", { text: `${plural(result.names.length, "person", "people")} learned from ${plural(result.photos, "photo")}` }),
    el("p", { class: "sub", text: `They can now be recognised in photos, videos and the camera. ${notes}` }),
    el("div", { class: "row" },
      loose.length ? el("button", { class: "btn primary", text: `Recognise the ${plural(loose.length, "unlabelled photo")}`, onclick: () => recognise(loose) }) : null,
      el("button", { class: "btn" + (loose.length ? "" : " primary"), text: "Try a photo", onclick: () => emit("mode", "photo") }),
      el("button", { class: "btn", text: "See saved people", onclick: () => emit("mode", "people") }),
      result.photos ? undo : null, el("button", { class: "btn", text: "Another data set", onclick: startOver }))));
}

async function recognise(list) {
  if (list.length > 300) toast("Taking the first 300 photos.");
  try {
    const ready = await Promise.all(list.slice(0, 300).map(async f => new File([await f.get()], f.path.split("/").pop(), { type: "image/" + (f.path.split(".").pop().toLowerCase().replace("jpg", "jpeg")) })));
    emit("mode", "organise");
    emit("organise-files", ready);
  } catch (error) { toast(error.message, true); }
}

show("choose");
