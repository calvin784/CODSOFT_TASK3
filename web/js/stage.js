// The picture with its face boxes: drawing, animation, selection, hand-drawn boxes, privacy blur.
import { $, css, emit, shownName, state } from "./core.js";

const canvas = $("canvas"), pen = canvas.getContext("2d"), box = $("stage");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

export const stage = {
  still: document.createElement("canvas"),  // the picture, without drawings
  result: null,
  selected: -1,
  drawing: false,
  drag: null,
  born: 0,

  get faces() { return this.result?.faces || []; },
  get loaded() { return this.still.width > 1 && !$("frame").hidden; },

  show(source) {
    const same = this.loaded && this.still.width === source.width && this.still.height === source.height;
    this.still.width = source.width;
    this.still.height = source.height;
    this.still.getContext("2d").drawImage(source, 0, 0);
    $("frame").hidden = false;
    $("empty").hidden = true;
    $("save").disabled = false;
    if (same) this.render(); else this.layout();  // video frames keep their size
  },

  set(result, { animate = true, keep = false } = {}) {
    const old = keep ? this.faces[this.selected] : null;
    this.result = result;
    this.selected = old ? this.faces.findIndex(f => f.track != null && f.track === old.track) : -1;
    if (animate) this.born = performance.now();
    this.render();
    emit("faces");
  },

  add(face) {
    this.result.faces.push(face);
    this.born = performance.now();
    this.select(this.faces.length - 1);
    emit("faces");
  },

  select(index) {
    this.selected = index >= 0 && index < this.faces.length ? index : -1;
    this.render();
    emit("select", this.faces[this.selected]);
  },

  clear() {
    this.result = null;
    this.selected = -1;
    this.still.width = this.still.height = 1;
    $("frame").hidden = true;
    $("empty").hidden = false;
    $("save").disabled = true;
    $("hud").hidden = true;
    this.busy(false);
    emit("faces");
    emit("select", undefined);
  },

  busy(on) { box.classList.toggle("busy", on); },

  hud(parts) {
    $("hud").hidden = !parts.length;
    $("hud").replaceChildren(...parts.map(([text, cls]) => Object.assign(document.createElement("span"), { textContent: text, className: cls || "" })));
  },

  /* Fit the picture inside the stage without changing its shape */
  layout() {
    const room = box.clientWidth - 24, tall = Math.max(240, Math.min(innerHeight * 0.68, 720));
    const scale = Math.min(room / this.still.width, tall / this.still.height, 3);
    canvas.width = this.still.width;
    canvas.height = this.still.height;
    canvas.style.width = Math.round(this.still.width * scale) + "px";
    canvas.style.height = Math.round(this.still.height * scale) + "px";
    this.render();
  },

  render() {
    if (canvas.width !== this.still.width) { canvas.width = this.still.width; canvas.height = this.still.height; }
    pen.drawImage(this.still, 0, 0);
    const faces = this.faces, unit = canvas.width / (canvas.clientWidth || canvas.width);
    const privacy = state.settings.privacy;
    for (const face of faces) {
      if (privacy === "all" || (privacy === "unknown" && !shownName(face))) pixelate(this.still, face.box);
    }
    const age = reduced ? 1 : Math.min(1, (performance.now() - this.born) / 420);
    const colours = { known: css("known"), unknown: css("unknown"), manual: css("manual"), plain: css("plain"), ink: css("on") };
    faces.forEach((face, i) => drawFace(face, i === this.selected, unit, age, colours, !!this.result.recognise));
    if (this.drag) {
      const [x, y, w, h] = this.drag;
      pen.setLineDash([8 * unit, 6 * unit]);
      pen.lineWidth = 2.5 * unit;
      pen.strokeStyle = colours.manual;
      pen.strokeRect(x, y, w, h);
      pen.fillStyle = colours.manual + "22";
      pen.fillRect(x, y, w, h);
      pen.setLineDash([]);
    }
    if (age < 1) requestAnimationFrame(() => this.render());
  },

  toBlob() {
    // The saved image keeps the boxes and blur but not the selection glow.
    const keep = this.selected;
    this.selected = -1;
    this.render();
    return new Promise(done => canvas.toBlob(blob => { this.selected = keep; this.render(); done(blob); }, "image/jpeg", 0.92));
  },
};

function pixelate(image, [x, y, w, h]) {
  const pad = 0.12;
  x -= w * pad; y -= h * pad; w *= 1 + 2 * pad; h *= 1 + 2 * pad;
  const blocks = 9, tiny = document.createElement("canvas");
  tiny.width = blocks; tiny.height = Math.max(1, Math.round(blocks * h / w));
  tiny.getContext("2d").drawImage(image, x, y, w, h, 0, 0, tiny.width, tiny.height);
  pen.save();
  pen.imageSmoothingEnabled = false;
  pen.drawImage(tiny, x, y, w, h);
  pen.restore();
}

function drawFace(face, selected, unit, age, colours, recognise) {
  const [x, y, w, h] = face.box, name = shownName(face);
  const colour = face.manual ? colours.manual : !recognise ? colours.plain : name ? colours.known : colours.unknown;
  const arm = Math.min(w, h) * 0.28 * (0.3 + 0.7 * ease(age));
  pen.globalAlpha = 0.25 + 0.75 * ease(age);
  if (selected) {
    pen.fillStyle = colour + "26";
    pen.fillRect(x, y, w, h);
    pen.shadowColor = colour;
    pen.shadowBlur = 18 * unit;
  }
  pen.strokeStyle = colour;
  pen.lineWidth = (selected ? 4 : 3) * unit;
  pen.lineCap = "round";
  pen.beginPath();
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x + w, y + h, -1, -1], [x, y + h, 1, -1]]) {
    pen.moveTo(cx, cy + dy * arm); pen.lineTo(cx, cy); pen.lineTo(cx + dx * arm, cy);
  }
  pen.stroke();
  pen.shadowBlur = 0;
  pen.lineWidth = 1 * unit;
  pen.globalAlpha *= 0.5;
  pen.strokeRect(x, y, w, h);
  pen.globalAlpha = 0.25 + 0.75 * ease(age);
  if (state.settings.landmarks && face.points) {
    pen.fillStyle = colour;
    for (const [px, py] of face.points) { pen.beginPath(); pen.arc(px, py, 2.6 * unit, 0, 7); pen.fill(); }
  }
  if (recognise || face.manual) {
    const font = 13.5 * unit, label = (name || "Unknown") + (face.score != null && !face.confirmed ? `  ${face.score.toFixed(2)}` : "");
    pen.font = `600 ${font}px "Segoe UI","Nirmala UI",sans-serif`;
    const width = pen.measureText(label).width + font * 1.1, height = font * 1.7;
    const left = Math.max(0, Math.min(x, canvas.width - width));
    const top = y - height - 4 * unit >= 0 ? y - height - 4 * unit : Math.min(y + h + 4 * unit, canvas.height - height);
    pen.fillStyle = colour;
    roundRect(left, top, width, height, height / 2);
    pen.fillStyle = "#0b0f17";
    pen.fillText(label, left + font * 0.55, top + font * 1.18);
  }
  pen.globalAlpha = 1;
}

function roundRect(x, y, w, h, r) {
  pen.beginPath();
  pen.roundRect ? pen.roundRect(x, y, w, h, r) : pen.rect(x, y, w, h);
  pen.fill();
}
const ease = t => 1 - (1 - t) ** 3;

/* Pointer: click a face to select it; in draw mode, drag a box */
function point(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * canvas.width / r.width, (e.clientY - r.top) * canvas.height / r.height];
}
function hit([px, py]) {
  let best = -1, area = Infinity;
  stage.faces.forEach((f, i) => {
    const [x, y, w, h] = f.box;
    if (px >= x && px <= x + w && py >= y && py <= y + h && w * h < area) { best = i; area = w * h; }
  });
  return best;
}
let start = null;
canvas.addEventListener("pointerdown", e => {
  if (!stage.drawing) return stage.select(hit(point(e)));
  start = point(e);
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", e => {
  if (start) {
    const [x, y] = point(e);
    stage.drag = [Math.min(x, start[0]), Math.min(y, start[1]), Math.abs(x - start[0]), Math.abs(y - start[1])];
    stage.render();
  } else if (!stage.drawing) {
    canvas.classList.toggle("pointer", hit(point(e)) >= 0);
  }
});
const finish = () => {
  if (!start) return;
  const drawn = stage.drag;
  start = null;
  stage.drag = null;
  stage.render();
  if (drawn && drawn[2] > 6 && drawn[3] > 6) emit("drawn", drawn);
};
canvas.addEventListener("pointerup", finish);
canvas.addEventListener("pointercancel", () => { start = null; stage.drag = null; stage.render(); });
addEventListener("resize", () => { if (stage.loaded) stage.layout(); });
