// Compare studio: are two photos the same person? (A Siamese comparison.)
import { $, api, bar, css, dropTarget, el, jpeg, readImage, ring, src, toast } from "./core.js";

const slots = [null, null];
let turn = 0;

async function load(i, file) {
  try {
    const canvas = await readImage(file, 1280);
    slots[i] = jpeg(canvas);
    const slot = $("slot-" + i);
    slot.querySelector(".slot-face").style.backgroundImage = `url(${canvas.toDataURL("image/jpeg", 0.85)})`;
    slot.classList.add("filled");
    run();
  } catch (error) { toast(error.message, true); }
}

[0, 1].forEach(i => {
  const slot = $("slot-" + i), input = slot.querySelector("input");
  input.onchange = () => { if (input.files[0]) load(i, input.files[0]); input.value = ""; };
  dropTarget(slot, files => load(i, files[0]));
});

$("swap").onclick = () => {
  slots.reverse();
  const [a, b] = [$("slot-0"), $("slot-1")].map(s => s.querySelector(".slot-face"));
  [a.style.backgroundImage, b.style.backgroundImage] = [b.style.backgroundImage, a.style.backgroundImage];
  [$("slot-0"), $("slot-1")].forEach((s, i) => s.classList.toggle("filled", !!slots[i]));
  run();
};

export async function run() {
  if (!slots[0] || !slots[1]) { show(null); return; }
  const mine = ++turn;
  $("verdict").textContent = "Comparing…";
  try {
    const result = await api("compare", { first: slots[0], second: slots[1] });
    if (mine === turn) show(result);
  } catch (error) { if (mine === turn) { show(null); $("verdict").textContent = error.message; toast(error.message, true); } }
}

function show(result) {
  const dial = $("dial-value");
  $("dial-mark").style.transform = `rotate(${(result?.threshold ?? 0.3) * 360}deg)`;
  $("compare-detail").hidden = !result;
  if (!result) {
    dial.style.strokeDashoffset = 528;
    $("dial-number").textContent = "-";
    $("verdict").textContent = slots[0] || slots[1] ? "Add the other photo" : "Add two photos";
    return;
  }
  const same = result.score >= result.threshold;
  dial.style.setProperty("--c", same ? css("known") : css("unknown"));
  dial.style.strokeDashoffset = 528 * (1 - Math.max(0, Math.min(1, result.score)));
  count($("dial-number"), result.score);
  $("verdict").textContent = same ? (result.score > 0.55 ? "Same person, clearly" : "Probably the same person") : (result.score > result.threshold - 0.08 ? "Unsure: probably different" : "Different people");
  $("verdict").className = "verdict-text " + (same ? "known" : "unknown");
  $("aligned").replaceChildren(el("img", { src: src(result.faces[0].thumb), alt: "Photo 1, aligned" }), el("span", { text: same ? "=" : "≠" }), el("img", { src: src(result.faces[1].thumb), alt: "Photo 2, aligned" }));
  const top = Math.max(0.05, ...Object.values(result.regions).map(Math.abs));
  $("regions").replaceChildren(el("div", { class: "bars" }, Object.entries(result.regions).map(([part, value]) =>
    bar(part[0].toUpperCase() + part.slice(1), Math.max(0, value) / top, { text: (value >= 0 ? "+" : "") + value.toFixed(2), colour: "var(--violet)" }))));
  $("pair-quality").replaceChildren(...result.faces.map((face, i) => el("div", { style: { display: "grid", justifyItems: "center", gap: "6px" } },
    ring(face.quality.score), el("span", { class: "sub", text: `Photo ${i + 1}` }),
    face.quality.issues.length ? el("span", { class: "sub unknown", text: face.quality.issues.join(", ") }) : el("span", { class: "sub", text: `turned ${Math.abs(face.pose?.yaw ?? 0).toFixed(0)}°` }))));
}

function count(node, target) {
  const start = performance.now(), from = parseFloat(node.textContent) || 0;
  const tick = now => {
    const t = Math.min(1, (now - start) / 900), v = from + (target - from) * (1 - (1 - t) ** 3);
    node.textContent = v.toFixed(2);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

