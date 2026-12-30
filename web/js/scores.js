// Two histograms on one similarity scale: photos of the same person, and of other people.
import { el } from "./core.js";

const NS = "http://www.w3.org/2000/svg";
const LOW = -0.2, HIGH = 1, STEP = 0.04, BINS = Math.round((HIGH - LOW) / STEP);
const WIDTH = 720, LEFT = 8, RIGHT = 8, ROW = 92, TOP = 26, AXIS = 26;

function shape(tag, attributes, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

/** Draws the rows ({label, note, colour, values}) once; returns a function that moves the threshold line. */
export function drawScores(box, rows) {
  const x = v => LEFT + (v - LOW) / (HIGH - LOW) * (WIDTH - LEFT - RIGHT);
  const height = rows.length * (ROW + TOP) + AXIS, floor = rows.length * (ROW + TOP);
  const svg = shape("svg", { viewBox: `0 0 ${WIDTH} ${height}`, role: "img", "aria-label": rows.map(r => `${r.label}: ${r.values.length} photos`).join(". ") });
  const tip = el("div", { class: "map-tip", hidden: true });

  for (let v = LOW; v <= HIGH + 0.001; v += 0.2) {
    svg.append(shape("line", { x1: x(v), x2: x(v), y1: TOP, y2: floor, class: "grid" }), shape("text", { x: x(v), y: floor + 18, "text-anchor": v < LOW + 0.01 ? "start" : v > HIGH - 0.01 ? "end" : "middle" }, v.toFixed(1).replace("-0.0", "0.0")));
  }
  rows.forEach((row, r) => {
    const base = (r + 1) * (ROW + TOP), counts = new Array(BINS).fill(0);
    for (const v of row.values) counts[Math.max(0, Math.min(BINS - 1, Math.floor((v - LOW) / STEP)))]++;
    const most = Math.max(1, ...counts), wide = (WIDTH - LEFT - RIGHT) / BINS;
    svg.append(shape("text", { x: LEFT, y: base - ROW - 8, class: "title" }, `${row.label}: ${row.note}`), shape("line", { x1: LEFT, x2: WIDTH - RIGHT, y1: base, y2: base, class: "base" }));
    counts.forEach((count, i) => {
      if (!count) return;
      const tall = Math.max(3, count / most * (ROW - 6)), left = LEFT + i * wide + 1, w = wide - 2, round = Math.min(4, tall);
      const mark = shape("path", { d: `M${left} ${base}v${-(tall - round)}q0 ${-round} ${round} ${-round}h${w - 2 * round}q${round} 0 ${round} ${round}v${tall - round}z`, class: "mark" });
      mark.style.fill = row.colour;
      const hit = shape("rect", { x: LEFT + i * wide, y: base - ROW, width: wide, height: ROW, class: "hit" });
      hit.onpointerenter = () => {
        const from = LOW + i * STEP;
        tip.textContent = `${row.label}: ${count} photo${count === 1 ? "" : "s"} from ${from.toFixed(2)} to ${(from + STEP).toFixed(2)}`;
        tip.hidden = false;
        const scale = svg.clientWidth / WIDTH;
        tip.style.left = Math.max(110, Math.min(svg.clientWidth - 110, (left + w / 2) * scale)) + "px";
        tip.style.top = (base - tall) * scale + "px";
      };
      hit.onpointerleave = () => { tip.hidden = true; };
      svg.append(mark, hit);
    });
  });
  const line = shape("line", { y1: 6, y2: floor, class: "limit" });
  svg.append(line);
  box.replaceChildren(svg, tip);
  return threshold => { line.setAttribute("x1", x(threshold)); line.setAttribute("x2", x(threshold)); };
}
