const $ = (id) => document.getElementById(id);
const images = {
  "555705": ["Hery Zo Rakotondramanana", "saveoursmile/5808419943", "by-sa"],
  "559366": ["Jason Grote", "jasongrote/78234543", "by-sa"],
  "333772": ["Michael Gorzka", "mac-minimalist/4212612461", "by"],
  "39769": ["DocChewbacca", "st3f4n/210383891", "by-sa"],
  "186483": ["Rob Marquardt", "sometoast/5006003438", "by-sa"]
};
const colors = ["#58e2bb", "#ffb958", "#d99ffd", "#84baf1"];
const reasons = {
  weak_pose: "眼睛的位置不確定",
  face_too_small: "雙眼太小，無法可靠量測",
  pose_not_frontal: "臉部角度過大",
  landmark_outside_body: "眼睛不在身體遮罩內",
  eye_crop_truncated: "眼睛超出可用影像範圍",
  unreliable_eye_mask: "眼睛的分割邊界不可靠",
  unreliable_body: "無法判定身體輪廓",
  overlapping_eyes: "兩眼遮罩重疊",
  ambiguous_sides: "左右眼方向不確定",
  ambiguous_instance: "兩個身體遮罩疑似屬於同一隻貓"
};
const context = $("frame").getContext("2d");
let original, overlay, input, report, chosenPair, generation = 0;
let downloads = [];
let pendingCopy;
const maxBytes = 16 * 1024 * 1024, maxEdge = 4096, maxPixels = 13_000_000;
const copyMaxBytes = 48 * 1024 * 1024, copyMaxEdge = 8192, copyMaxPixels = 52_000_000;

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

function status(text, kind) {
  $("status").textContent = text;
  $("status").dataset.kind = kind || "";
}

function fail(message) {
  status("無法執行", "warn");
  $("alert").textContent = message;
  $("alert").hidden = false;
}

function draw(marked) {
  const img = marked ? overlay : original;
  if (!img) return;
  const canvas = $("frame");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  context.drawImage(img, 0, 0);
  if (marked && chosenPair && report.pairs.length > 1) {
    const endpoints = [chosenPair.a, chosenPair.b].map(
      id => report.animals.find(animal => animal.id === id).right.center
    );
    context.save();
    context.lineWidth = Math.max(1, canvas.width / 480);
    context.setLineDash([5, 4]);
    context.strokeStyle = "white";
    context.shadowColor = "#102c2d";
    context.shadowBlur = 3;
    context.beginPath();
    context.moveTo(...endpoints[0].map(v => v + .5));
    context.lineTo(...endpoints[1].map(v => v + .5));
    context.stroke();
    context.restore();
  }
  $("original").setAttribute("aria-pressed", String(!marked));
  $("marked").setAttribute("aria-pressed", String(marked));
}

function reset() {
  downloads.forEach(url => URL.revokeObjectURL(url));
  downloads = [];
  report = overlay = chosenPair = null;
  $("readings").hidden = $("legend").hidden = $("alert").hidden = true;
  $("details").replaceChildren();
  $("empty").hidden = false;
  $("marked").disabled = true;
  status("待量測");
}

function link(parent, txt, href) {
  const a = node("a", txt);
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  parent.append(a);
}

// Read dimensions first, without decompressing a potentially very large image.
async function photoHeader(file) {
  if (file.size > copyMaxBytes) throw new Error("照片超過 48 MiB。請先裁切或匯出較小的 JPEG／PNG。");
  const data = new DataView(await file.arrayBuffer());
  let width, height, orientation = 1, kind;
  function readOrientation(start, end) {
    if (start + 8 > end) return;
    const mark = data.getUint16(start);
    if (mark !== 0x4949 && mark !== 0x4d4d) return;
    const le = mark === 0x4949;
    if (data.getUint16(start + 2, le) !== 42) return;
    const dir = start + data.getUint32(start + 4, le);
    if (dir + 2 > end) return;
    const count = data.getUint16(dir, le);
    for (let i = 0, pos = dir + 2; i < count && pos + 12 <= end; i++, pos += 12) {
      if (data.getUint16(pos, le) === 0x0112 && data.getUint16(pos + 2, le) === 3
          && data.getUint32(pos + 4, le) === 1) {
        orientation = data.getUint16(pos + 8, le);
        return;
      }
    }
  }
  if (data.byteLength >= 24 && data.getUint32(0) === 0x89504e47 && data.getUint32(4) === 0x0d0a1a0a
      && data.getUint32(12) === 0x49484452) {
    kind = "png";
    width = data.getUint32(16); height = data.getUint32(20);
    for (let pos = 8; pos + 12 <= data.byteLength;) {
      const len = data.getUint32(pos), type = data.getUint32(pos + 4), start = pos + 8;
      if (start + len + 4 > data.byteLength) break;
      if (type === 0x6163544c) throw new Error("請使用單張靜態 JPEG 或 PNG，不支援動畫。");
      if (type === 0x65584966) readOrientation(start, start + len);
      pos = start + len + 4;
    }
  } else if (data.byteLength >= 4 && data.getUint16(0) === 0xffd8) {
    kind = "jpg";
    const sof = [0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf];
    for (let pos = 2; pos + 4 <= data.byteLength && data.getUint8(pos++) === 0xff;) {
      while (pos < data.byteLength && data.getUint8(pos) === 0xff) pos++;
      if (pos + 3 > data.byteLength) break;
      const marker = data.getUint8(pos++);
      if (marker === 0xda || marker === 0xd9) break;
      const len = data.getUint16(pos), start = pos + 2, end = pos + len;
      if (len < 2 || end > data.byteLength) break;
      if (sof.includes(marker) && len >= 7) {
        height = data.getUint16(start + 1); width = data.getUint16(start + 3);
      }
      if (marker === 0xe1 && len >= 8 && data.getUint32(start) === 0x45786966
          && data.getUint16(start + 4) === 0) readOrientation(start + 6, end);
      pos = end;
    }
  }
  if (!width || !height) throw new Error("請使用有效的 JPEG 或 PNG。");
  if (orientation >= 5 && orientation <= 8) [width, height] = [height, width];
  return {width, height, kind};
}

function fit(width, height, smaller = 1) {
  const scale = Math.min(smaller, maxEdge / Math.max(width, height), Math.sqrt(maxPixels / (width * height)));
  return [Math.floor(width * scale), Math.floor(height * scale)];
}

function sizeText(width, height) { return width + " × " + height + " px"; }

async function previewImage(file) {
  const preview = new Image();
  const url = URL.createObjectURL(file);
  try {
    preview.src = url;
    await preview.decode();
  } finally {
    URL.revokeObjectURL(url);
  }
  return preview;
}

function showFile(file, preview, id) {
  const w = preview.naturalWidth, h = preview.naturalHeight;
  if (file.size > maxBytes || w > maxEdge || h > maxEdge || w < 32 || h < 32 || w * h > maxPixels)
    throw new Error("量測用圖超過上傳上限，請用較小的 JPEG 或 PNG。");
  if (id && images[id]) {
    const [name, slug, lic] = images[id];
    link($("credit"), name, "https://www.flickr.com/photos/" + slug);
    $("credit").append(" · ");
    link($("credit"), "CC " + lic.toUpperCase() + " 2.0", "https://creativecommons.org/licenses/" + lic + "/2.0/");
  } else {
    $("credit").textContent = "自選影像";
  }
  $("size").textContent = sizeText(w, h);
  original = preview;
  input = file;
  $("frame").hidden = false;
  draw(false);
  $("run").disabled = false;
  status("待量測");
}

async function choose(file) {
  const n = ++generation;
  const id = $("samples").value;
  reset();
  original = input = pendingCopy = null;
  $("photo-copy").hidden = $("copy-note").hidden = true;
  $("original").textContent = "原圖";
  $("units").textContent = "照片";
  $("run").disabled = true;
  $("frame").hidden = true;
  $("size").textContent = "";
  $("credit").replaceChildren();
  $("source").textContent = file ? file.name : "COCO · " + id;
  try {
    if (!file) {
      const res = await fetch("/api/examples/" + id);
      if (!res.ok) throw new Error("範例讀取失敗。");
      file = new File([await res.blob()], id + ".jpg", {type: "image/jpeg"});
    }
    const {width, height, kind} = await photoHeader(file);
    if (generation !== n) return;
    if (Math.min(width, height) < 32) throw new Error("圖片的每邊至少要 32 px。");
    const hint = sizeText(width, height);
    if (Math.max(width, height) > copyMaxEdge || width * height > copyMaxPixels)
      throw new Error(`原圖為 ${hint}，超過瀏覽器可處理的尺寸。請先裁切或匯出較小的圖片。`);
    if (file.size > maxBytes || Math.max(width, height) > maxEdge || width * height > maxPixels) {
      if (Math.min(...fit(width, height)) < 32) throw new Error(`原圖為 ${hint}，比例太窄，請先裁切再上傳。`);
      if (typeof createImageBitmap !== "function") throw new Error("這個瀏覽器無法製作副本。請用新版 Edge／Chrome，或先匯出較小的 JPEG／PNG。");
      pendingCopy = {file, width, height};
      const alpha = kind === "png" ? "，透明區域會轉成白底" : "";
      $("copy-offer").textContent = `原圖 ${hint} 超過直接上傳上限。可製作較小的 JPEG 副本${alpha}。原檔不會改動。做好後，再按「開始量測」。`;
      $("prepare-copy").disabled = false;
      $("photo-copy").hidden = false;
      status("等待製作副本");
      return;
    }
    const preview = await previewImage(file);
    if (generation === n) showFile(file, preview, id);
  } catch (err) {
    if (generation === n) fail(err.name === "EncodingError" ? "請使用有效的 JPEG 或 PNG。" : err.message);
  }
}

async function prepareCopy() {
  const job = pendingCopy;
  if (!job || $("prepare-copy").disabled) return;
  $("prepare-copy").disabled = true;
  $("alert").hidden = true;
  status("正在製作副本…");
  let bitmap, canvas;
  try {
    const slightShrink = Math.min(job.width, job.height) >= 33 ? .99 : 1;
    const [resizeWidth] = fit(job.width, job.height, slightShrink);
    bitmap = await createImageBitmap(job.file, {imageOrientation: "from-image", resizeWidth, resizeQuality: "high"});
    if (pendingCopy !== job) return;
    canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", {alpha: false});
    if (!ctx) throw new Error("瀏覽器無法製作副本。");
    let copy;
    for (const [scale, quality] of [[1, .92], [1, .8], [.8, .8]]) {
      [canvas.width, canvas.height] = fit(bitmap.width, bitmap.height, scale);
      if (Math.min(canvas.width, canvas.height) < 32) break;
      ctx.imageSmoothingQuality = "high";
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      copy = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", quality));
      if (pendingCopy !== job) return;
      if (copy?.type === "image/jpeg" && copy.size <= maxBytes) break;
    }
    if (!copy || copy.type !== "image/jpeg" || copy.size > maxBytes)
      throw new Error("副本仍超過上傳上限。請先裁切或匯出較小的照片。");
    const file = new File([copy], job.file.name.replace(/\.[^.]+$/, "") + "-量測副本.jpg", {type: copy.type});
    const preview = await previewImage(file);
    if (pendingCopy !== job) return;
    showFile(file, preview, "");
    pendingCopy = null;
    $("photo-copy").hidden = true;
    $("original").textContent = "量測用圖";
    $("units").textContent = "縮小副本";
    $("credit").textContent = "縮小副本";
    $("copy-note").textContent = `原圖 ${sizeText(job.width, job.height)}；副本 ${sizeText(preview.naturalWidth, preview.naturalHeight)}。結果採副本的像素，不是原圖像素。`;
    $("copy-note").hidden = false;
  } catch (err) {
    if (pendingCopy === job) fail("製作副本失敗。請改用較小的 JPEG／PNG，或先裁切再上傳。");
  } finally {
    bitmap?.close();
    if (canvas) canvas.width = canvas.height = 0;
    if (pendingCopy === job) $("prepare-copy").disabled = false;
  }
}

function detail(a) {
  if (!a.right.center || !a.left.center) return;
  const fig = node("figure");
  const cap = node("figcaption");
  cap.append(node("strong", a.id + " · 眼部放大"), node("span", a.ipd_px.toFixed(2) + " px"));
  const canvas = node("canvas");
  canvas.width = 480; canvas.height = 184;
  const [rx, ry] = a.right.center, [lx, ly] = a.left.center;
  const w = a.ipd_px * 2.35, h = w * canvas.height / canvas.width;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(original, (rx + lx - w) / 2, (ry + ly - h) / 2, w, h, 0, 0, canvas.width, canvas.height);
  const origin = [(rx + lx - w) / 2, (ry + ly - h) / 2];
  const ratio = canvas.width / w;
  const points = [[rx, ry], [lx, ly]].map(([x, y]) => [(x + .5 - origin[0]) * ratio, (y + .5 - origin[1]) * ratio]);
  ctx.beginPath(); ctx.moveTo(...points[0]); ctx.lineTo(...points[1]);
  ctx.strokeStyle = "white"; ctx.lineWidth = 2; ctx.stroke();
  const color = colors[report.animals.indexOf(a) % colors.length];
  for (const [i, [x, y]] of points.entries()) {
    const eye = i === 0 ? a.right : a.left;
    const [u, v, s, t] = eye.segmentation.box;
    ctx.strokeStyle = color; ctx.lineWidth = 2.5;
    ctx.strokeRect((u - origin[0]) * ratio, (v - origin[1]) * ratio, (s - u + 1) * ratio, (t - v + 1) * ratio);
    ctx.fillStyle = "#102929"; ctx.beginPath(); ctx.arc(x, y, 7, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "white"; ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
  }
  canvas.setAttribute("aria-label", a.id + " 雙眼的遮罩外框與質心");
  fig.append(canvas, cap);
  $("details").append(fig);
}

function row(parent, name, distance, info, pair, color) {
  const selectable = pair && report.pairs.length > 1 && distance !== null;
  const el = node(selectable ? "button" : "div", undefined, "reading");
  const label = node("span");
  if (color) {
    const marker = node("i", undefined, "marker");
    marker.style.backgroundColor = color;
    label.append(marker);
  }
  label.append(name);
  el.append(label);
  if (distance === null) {
    el.classList.add("unavailable");
    el.append(node("p", info || "至少一隻右眼無法量測", "why"));
  } else {
    const result = node("span");
    result.append(node("strong", distance.toFixed(2)), node("small", "px"));
    el.append(result);
  }
  if (selectable) {
    el.setAttribute("aria-pressed", String(chosenPair === pair));
    el.onclick = () => {
      chosenPair = pair;
      [...parent.querySelectorAll("button")].forEach(x => x.setAttribute("aria-pressed", String(x === el)));
      draw(true);
    };
  }
  parent.append(el);
}

function present() {
  $("empty").hidden = true;
  $("readings").hidden = $("legend").hidden = false;
  $("marked").disabled = false;
  const complete = report.status === "ok";
  status(complete ? "已量測" : report.status === "partial" ? "部分可測" : "無法量測", complete ? "ok" : "warn");
  $("within").replaceChildren();
  $("across").replaceChildren();
  report.animals.forEach((a, i) => {
    const why = [...new Set([a.right.reason, a.left.reason].filter(Boolean).map(code => reasons[code] || code))];
    row($("within"), "貓 " + a.id, a.ipd_px, why.join("；"), null, colors[i % colors.length]);
    detail(a);
  });
  chosenPair = report.pairs.find(p => p.right_eye_px !== null);
  report.pairs.forEach(p => {
    const sameEye = report.warnings.includes("shared_right_eye:" + p.a + ":" + p.b);
    const why = sameEye ? "兩隻的右眼遮罩指向同一個眼區，無法分開量測。" : null;
    row($("across"), p.a + " ↔ " + p.b, p.right_eye_px, why, p);
  });
  if (!report.animals.length) $("within").append(node("p", "沒有偵測到貓。", "dim"));
  if (!report.pairs.length) $("across").append(node("p", "至少需要兩隻可辨識的貓。", "dim"));
  $("advice").textContent = complete ? "" : "請核對輪廓是否分開、雙眼是否清楚。無法確認的距離會留白。";
  const {overlay_png, csv, ...json} = report;
  $("savepng").href = "data:image/png;base64," + overlay_png;
  for (const [id, body, mime] of [["savecsv", csv, "text/csv"], ["savejson", JSON.stringify(json, null, 2), "application/json"]]) {
    const url = URL.createObjectURL(new Blob([body], {type: mime}));
    $(id).href = url;
    downloads.push(url);
  }
  draw(true);
}

async function run() {
  reset();
  draw(false);
  status("量測中…");
  $("empty").hidden = true;
  const controls = [$("run"), $("samples"), $("browse")];
  controls.forEach(el => el.disabled = true);
  $("run").querySelector("span").textContent = "量測中…";
  try {
    const form = new FormData();
    form.append("file", input);
    const res = await fetch("/api/measure", {method: "POST", body: form});
    const json = await res.json();
    if (!res.ok) throw new Error(typeof json.detail === "string" ? json.detail : "請檢查圖片格式。");
    report = json;
    overlay = new Image();
    overlay.src = "data:image/png;base64," + report.overlay_png;
    await overlay.decode();
    present();
  } catch (err) {
    fail(err.message);
  } finally {
    controls.forEach(el => el.disabled = false);
    $("run").querySelector("span").textContent = "開始量測";
  }
}
$("run").onclick = run;
$("prepare-copy").onclick = prepareCopy;
$("browse").onclick = () => { $("photo").value = ""; $("photo").click(); };
$("photo").onchange = () => {
  const file = $("photo").files[0];
  if (!file) return;
  if (!$("uploadOption")) {
    const option = new Option("自選影像", "");
    option.id = "uploadOption";
    $("samples").add(option);
  }
  $("samples").value = "";
  choose(file);
};
$("samples").onchange = () => {
  $("uploadOption")?.remove();
  choose();
};
$("original").onclick = () => draw(false);
$("marked").onclick = () => draw(true);
choose();
