// Reads a ZIP file in the browser, one entry at a time, so a large data set never has to fit in memory.
const LARGEST = 50_000_000;  // one photo, unpacked

export async function readZip(file) {
  const tail = new DataView(await file.slice(Math.max(0, file.size - 65_557)).arrayBuffer());
  let end = tail.byteLength - 22;
  while (end >= 0 && tail.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error(`${file.name} is not a ZIP file, or it is damaged.`);
  const count = tail.getUint16(end + 10, true), size = tail.getUint32(end + 12, true), start = tail.getUint32(end + 16, true);
  if (count === 0xffff || start === 0xffffffff) throw new Error("That ZIP is too large to open here. Unpack it and choose the folder instead.");

  const list = new DataView(await file.slice(start, start + size).arrayBuffer()), text = new TextDecoder(), entries = [];
  for (let at = 0, n = 0; n < count && at + 46 <= list.byteLength && list.getUint32(at, true) === 0x02014b50; n++) {
    const flags = list.getUint16(at + 8, true), method = list.getUint16(at + 10, true);
    const packed = list.getUint32(at + 20, true), full = list.getUint32(at + 24, true), offset = list.getUint32(at + 42, true);
    const nameLength = list.getUint16(at + 28, true);
    const path = text.decode(new Uint8Array(list.buffer, at + 46, nameLength));
    at += 46 + nameLength + list.getUint16(at + 30, true) + list.getUint16(at + 32, true);
    if (path.endsWith("/") || full > LARGEST) continue;
    if (flags & 1) throw new Error("That ZIP has a password. Unpack it and choose the folder instead.");
    if (method !== 0 && method !== 8) throw new Error("That ZIP uses a compression this app cannot read. Unpack it and choose the folder instead.");
    entries.push({ path, get: () => unpack(file, offset, packed, method) });
  }
  return entries;
}

async function unpack(file, offset, packed, method) {
  const head = new DataView(await file.slice(offset, offset + 30).arrayBuffer());
  const from = offset + 30 + head.getUint16(26, true) + head.getUint16(28, true);
  const data = file.slice(from, from + packed);
  return method === 0 ? data : new Response(data.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
}
