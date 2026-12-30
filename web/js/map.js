// Face map: each face as a point, placed by its ArcFace numbers squeezed into two dimensions.
import { css, el, personColour, src } from "./core.js";

const images = new Map();
function picture(thumb, redraw) {
  if (!images.has(thumb)) {
    const img = new Image();
    img.onload = redraw;
    img.src = src(thumb);
    images.set(thumb, img);
  }
  const img = images.get(thumb);
  return img.complete && img.naturalWidth ? img : null;
}

/* points: [{x, y, kind: "saved"|"face", name, thumb, label}] with x and y from -1 to 1 */
export function drawMap(canvas, points) {
  const draw = () => {
    const ratio = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const pen = canvas.getContext("2d");
    pen.scale(ratio, ratio);
    pen.clearRect(0, 0, w, h);
    const pad = 46, place = p => [pad + (p.x + 1) / 2 * (w - 2 * pad), pad + (1 - (p.y + 1) / 2) * (h - 2 * pad)];
    pen.strokeStyle = css("line");
    pen.lineWidth = 1;
    for (let i = 0; i <= 8; i++) {
      const x = pad + i * (w - 2 * pad) / 8, y = pad + i * (h - 2 * pad) / 8;
      pen.beginPath(); pen.moveTo(x, pad); pen.lineTo(x, h - pad); pen.stroke();
      pen.beginPath(); pen.moveTo(pad, y); pen.lineTo(w - pad, y); pen.stroke();
    }
    if (!points.length) {
      pen.fillStyle = css("soft");
      pen.font = "14px Segoe UI, sans-serif";
      pen.textAlign = "center";
      pen.fillText("Not enough faces for a map yet", w / 2, h / 2);
      canvas.hits = [];
      return;
    }
    const hits = [];
    // Soft halo round each saved person, then their points, then the faces.
    const groups = {};
    for (const p of points) if (p.kind === "saved") (groups[p.name] ??= []).push(place(p));
    for (const [name, spots] of Object.entries(groups)) {
      const cx = spots.reduce((s, q) => s + q[0], 0) / spots.length, cy = spots.reduce((s, q) => s + q[1], 0) / spots.length;
      const glow = pen.createRadialGradient(cx, cy, 0, cx, cy, 60);
      glow.addColorStop(0, personColour(name).replace(")", " / .28)"));
      glow.addColorStop(1, "transparent");
      pen.fillStyle = glow;
      pen.fillRect(cx - 60, cy - 60, 120, 120);
    }
    for (const p of points.filter(p => p.kind === "saved")) {
      const [x, y] = place(p);
      pen.fillStyle = personColour(p.name);
      pen.beginPath(); pen.moveTo(x, y - 7); pen.lineTo(x + 7, y); pen.lineTo(x, y + 7); pen.lineTo(x - 7, y); pen.closePath(); pen.fill();
      hits.push({ x, y, p });
    }
    for (const p of points.filter(p => p.kind === "face")) {
      const [x, y] = place(p), r = 15, img = p.thumb && picture(p.thumb, draw);
      pen.save();
      pen.beginPath(); pen.arc(x, y, r, 0, 7); pen.closePath();
      pen.fillStyle = css("raise"); pen.fill();
      pen.clip();
      if (img) pen.drawImage(img, x - r, y - r, 2 * r, 2 * r);
      pen.restore();
      pen.lineWidth = 2.5;
      pen.strokeStyle = p.name ? personColour(p.name) : css("faint");
      pen.beginPath(); pen.arc(x, y, r, 0, 7); pen.stroke();
      hits.push({ x, y, p });
    }
    pen.font = "600 13px Segoe UI, Nirmala UI, sans-serif";
    pen.textAlign = "center";
    for (const [name, spots] of Object.entries(groups)) {
      const cx = spots.reduce((s, q) => s + q[0], 0) / spots.length, cy = Math.min(...spots.map(q => q[1]));
      pen.fillStyle = css("ink");
      pen.fillText(name, cx, cy - 14);
    }
    canvas.hits = hits;
  };
  draw();
  canvas.redraw = draw;
  if (!canvas.wired) {
    canvas.wired = true;
    const tip = canvas.parentElement.querySelector(".map-tip");
    canvas.addEventListener("pointermove", e => {
      const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const near = (canvas.hits || []).reduce((best, h) => {
        const d = Math.hypot(h.x - mx, h.y - my);
        return d < 18 && (!best || d < best.d) ? { ...h, d } : best;
      }, null);
      tip.hidden = !near;
      if (!near) return;
      tip.style.left = near.x + "px";
      tip.style.top = near.y + "px";
      tip.replaceChildren(...[near.p.thumb && el("img", { src: src(near.p.thumb), alt: "" }),
        el("span", { text: near.p.label || near.p.name || "Unknown face" })].filter(Boolean));
    });
    canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
    new ResizeObserver(() => canvas.redraw?.()).observe(canvas);
  }
}
