"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
};

// Element.append() turns null into the text "null", so skip empty children.
const put = (node, ...children) => { for (const c of children) if (c != null) node.append(c); return node; };

const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v ? JSON.parse(v) : fallback; } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ }
  },
};

const state = {
  modes: [],
  byId: {},
  mode: null,
  values: store.get("lcv.values", {}),   // {modeId: {field: value}}
  files: {},                             // {modeId: {field: File}}
  audioDur: {},                          // {modeId: {field: seconds}}, read by the browser
  settings: {},                          // server settings (never includes the API key)
  reuse: null,                           // {mode, jobId, inputs: {field: filename}}
  drawTarget: null,                      // bbox field being drawn
  fieldEls: {},
  jobs: [],
  filter: "all",
  cards: new Map(),
  activeCards: new Map(),
};

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
const fmtDuration = (s) => {
  if (s == null || !isFinite(s)) return "";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${String(sec).padStart(2, "0")}s`;
  return `${sec}s`;
};
const fmtWhen = (t) => new Date(t * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const fileUrl = (job, file, version, download) =>
  `/files/${job.id}/${encodeURI(file)}?v=${version || 0}${download ? "&download=1" : ""}`;

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  return body;
}

// ---------------------------------------------------------------------------
// Mode picker and form
// ---------------------------------------------------------------------------
function modeValues(modeId) {
  const mode = state.byId[modeId];
  const saved = state.values[modeId] || {};
  const out = {};
  for (const f of mode.fields) {
    if (f.type === "file") continue;
    out[f.name] = f.name in saved ? saved[f.name] : (f.default ?? (f.type === "checkbox" ? false : ""));
  }
  return out;
}

function saveValues() { store.set("lcv.values", state.values); }

function renderModes() {
  const nav = $("#modes");
  nav.replaceChildren();
  const groups = [["base", "Video"], ["avatar", "Avatar (audio-driven)"]];
  for (const [model, title] of groups) {
    nav.append(el("p", { class: "group", text: title }));
    for (const m of state.modes.filter((x) => x.model === model)) {
      nav.append(el("button", {
        type: "button", class: "mode-btn" + (m.id === state.mode ? " on" : ""), disabled: !m.enabled,
        title: m.enabled ? m.description : `Unavailable: ${m.disabled_reason}`, "aria-pressed": String(m.id === state.mode),
        onclick: () => selectMode(m.id),
      }, m.label));
    }
  }
}

function selectMode(id) {
  state.mode = id;
  state.drawTarget = null;
  store.set("lcv.mode", id);
  renderModes();
  renderForm();
}

function renderForm() {
  const mode = state.byId[state.mode];
  $("#mode-desc").textContent = mode.enabled ? mode.description : `Unavailable: ${mode.disabled_reason}`;
  const basic = $("#fields"), adv = $("#advanced-fields");
  basic.replaceChildren(); adv.replaceChildren();
  state.fieldEls = {};
  state.values[mode.id] = modeValues(mode.id);
  const fields = mode.fields;
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i];
    const target = f.advanced ? adv : basic;
    if (f.name === "height" && fields[i + 1] && fields[i + 1].name === "width") {
      const row = el("div", { class: "row2" }, renderField(f), renderField(fields[i + 1]));
      target.append(row);
      i++;
      continue;
    }
    target.append(renderField(f));
  }
  renderReuseNote();
  applyVisibility();
  scheduleEstimate(0);
  $("#submit").disabled = !mode.enabled;
  hideError();
}

function onValue(name, value) {
  state.values[state.mode][name] = value;
  saveValues();
  applyVisibility();
  drawBoxes();
  scheduleEstimate();
}

// ---- time estimate for the current form ---------------------------------------
let estimateTimer = null, estimateSeq = 0;
function scheduleEstimate(delay = 400) {
  clearTimeout(estimateTimer);
  estimateTimer = setTimeout(updateEstimate, delay);
}

async function updateEstimate() {
  const box = $("#estimate");
  const mode = state.byId[state.mode];
  if (!mode || !mode.enabled) { box.hidden = true; return; }
  const seq = ++estimateSeq;
  let r;
  try {
    r = await api("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: mode.id, params: { ...state.values[mode.id], _audio_durations: state.audioDur[mode.id] || {} } }) });
  } catch { return; }
  if (seq !== estimateSeq) return;  // a newer request is on its way
  if (r.reason) { box.hidden = true; return; }
  box.hidden = false;
  let length = null;
  if (r.audio_seconds != null) length = `${r.segments} segment${r.segments === 1 ? "" : "s"} to cover ${r.audio_seconds.toFixed(1)} s of audio`;
  else if (mode.id === "long" && r.segments) length = `${r.segments} clips, ${fmtDuration((93 + 80 * (r.segments - 1)) / 15)} of video`;
  const lengthEl = length ? el("span", { class: "est-detail", text: length }) : null;
  if (r.seconds == null) {
    box.replaceChildren(...[lengthEl, el("span", { text: r.note || "No time estimate." })].filter(Boolean));
    return;
  }
  const parts = [`~${fmtDuration(r.seconds)}`];
  if (r.load_seconds != null) parts.push(`including ~${fmtDuration(r.load_seconds)} to load the model`);
  const detail = length ? [length] : [];
  if (r.queue_wait) detail.push(`starts in ~${fmtDuration(r.queue_wait)} after the current queue`);
  if (!r.unknown_stages.length) detail.push(`based on ${r.runs} earlier run${r.runs === 1 ? "" : "s"}`);
  box.replaceChildren(el("span", { class: "est-main" }, "Estimated time: ", el("b", { text: parts.join(", ") })),
    el("span", { class: "est-detail", text: detail.join(" · ") }));
}

function renderField(f) {
  const id = `f-${f.name}`;
  const wrap = el("div", { class: "field", "data-name": f.name });
  const help = f.help ? el("div", { class: "help", text: f.help }) : null;
  const label = (forId) => el("label", { for: forId }, f.label, f.required ? el("span", { class: "req", "aria-hidden": "true", text: "*" }) : null);
  const value = state.values[state.mode][f.name];

  if (f.type === "checkbox") {
    const input = el("input", { type: "checkbox", id, onchange: (e) => onValue(f.name, e.target.checked) });
    input.checked = !!value;
    put(wrap, el("label", { class: "toggle", for: id }, input, el("span", { text: f.label })), help);
    if (f.name === "enhance_prompt") {
      put(wrap, el("div", { class: "llm-warning", id: "llm-warning", hidden: llmConfigured() },
        "No LLM is set up, so the prompt will be used as written. ",
        el("button", { type: "button", onclick: openSettings }, "Open Settings")));
    }
  } else if (f.type === "select") {
    const select = el("select", { id, onchange: (e) => onValue(f.name, e.target.value) },
      f.options.map((o) => el("option", { value: o.value, disabled: !!o.disabled, text: o.label + (o.disabled ? " (unavailable)" : "") })));
    select.value = value;
    const reasons = f.options.filter((o) => o.disabled && o.reason).map((o) => `${o.label}: ${o.reason}`);
    put(wrap, label(id), select, help, reasons.length ? el("div", { class: "help", text: reasons.join(" · ") }) : null);
  } else if (f.type === "textarea") {
    const ta = el("textarea", { id, rows: f.rows || 3, oninput: (e) => onValue(f.name, e.target.value) });
    ta.value = value ?? "";
    put(wrap, label(id), ta, help);
  } else if (f.type === "number") {
    const input = el("input", {
      type: "number", id, min: f.min, max: f.max, step: f.step ?? (f.integer ? 1 : "any"), inputmode: f.integer ? "numeric" : "decimal",
      oninput: (e) => onValue(f.name, e.target.value === "" ? "" : Number(e.target.value)),
    });
    input.value = value ?? "";
    put(wrap, label(id), input, help);
  } else if (f.type === "file") {
    put(wrap, el("div", { class: "label" }, f.label, f.required ? el("span", { class: "req", "aria-hidden": "true", text: "*" }) : null));
    const slot = el("div", { class: "file-slot" });
    put(wrap, slot, help);
    state.fieldEls[f.name] = { wrap, slot, field: f };
    renderFile(f);
    return wrap;
  } else if (f.type === "bbox") {
    const input = el("input", { type: "text", id, placeholder: "y_min, x_min, y_max, x_max", oninput: (e) => onValue(f.name, e.target.value) });
    input.value = value ?? "";
    const color = f.name === "bbox1" ? "var(--p1)" : "var(--p2)";
    const drawBtn = el("button", { type: "button", class: "btn small", onclick: () => toggleDraw(f.name) }, "Draw on image");
    const clearBtn = el("button", { type: "button", class: "btn small ghost", "aria-label": `Clear ${f.label}`, onclick: () => { input.value = ""; onValue(f.name, ""); } }, "Clear");
    put(wrap, el("label", { for: id }, el("span", { class: "swatch", style: `background:${color}` }), f.label),
      el("div", { class: "bbox-row" }, input, drawBtn, clearBtn), help);
    state.fieldEls[f.name] = { wrap, input, drawBtn, field: f };
    return wrap;
  } else {
    const input = el("input", { type: "text", id, oninput: (e) => onValue(f.name, e.target.value) });
    input.value = value ?? "";
    put(wrap, label(id), input, help);
  }
  state.fieldEls[f.name] = { wrap, field: f };
  return wrap;
}

// ---- files -----------------------------------------------------------------
function currentFile(f) {
  const file = (state.files[state.mode] || {})[f.name];
  if (file) return { name: file.name, url: URL.createObjectURL(file), own: true };
  const r = state.reuse;
  if (r && r.mode === state.mode && r.inputs[f.name]) {
    return { name: `${r.inputs[f.name]} (from earlier job)`, url: `/files/${r.jobId}/inputs/${encodeURIComponent(r.inputs[f.name])}` };
  }
  return null;
}

function setFile(f, file) {
  state.files[state.mode] = state.files[state.mode] || {};
  if (file) state.files[state.mode][f.name] = file;
  else {
    delete state.files[state.mode][f.name];
    if (state.audioDur[state.mode]) delete state.audioDur[state.mode][f.name];
    if (state.reuse && state.reuse.mode === state.mode) delete state.reuse.inputs[f.name];
  }
  if (f.name === "image") { state.drawTarget = null; }
  renderFile(f);
  hideError();
}

function renderFile(f) {
  const { slot } = state.fieldEls[f.name];
  const old = slot.querySelector("[data-url]");
  if (old && old.dataset.own) URL.revokeObjectURL(old.dataset.url);
  slot.replaceChildren();
  const cur = currentFile(f);
  if (!cur) {
    const input = el("input", { type: "file", accept: (f.accept || []).join(","), onchange: (e) => e.target.files[0] && setFile(f, e.target.files[0]) });
    const drop = el("label", { class: "drop", tabindex: "0" }, input,
      el("div", { text: `Drop ${f.kind || "a file"} here or click to browse` }),
      el("div", { class: "help", text: (f.accept || []).join(" ") }));
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault(); drop.classList.remove("over");
      const file = e.dataTransfer.files[0];
      if (file) setFile(f, file);
    });
    slot.append(drop);
    return;
  }
  let media;
  if (f.kind === "image") {
    media = el("div", { class: "media" }, el("img", { src: cur.url, alt: `${f.label} preview`, onload: drawBoxes }));
    if (hasBboxFields()) {
      media.querySelector("img").style.maxHeight = "none";
      media.querySelector("img").style.objectFit = "fill";
      media.append(el("div", { class: "bbox-layer idle", id: "bbox-layer" }));
    }
  } else if (f.kind === "video") {
    media = el("div", { class: "media" }, el("video", { src: cur.url, controls: true, muted: true, playsinline: true, preload: "metadata" }));
  } else {
    const mode = state.mode;
    const audio = el("audio", { src: cur.url, controls: true, preload: "metadata" });
    // The browser reads the clip's length, so the time estimate can work out the segments before upload.
    audio.addEventListener("loadedmetadata", () => {
      if (!isFinite(audio.duration)) return;
      (state.audioDur[mode] = state.audioDur[mode] || {})[f.name] = audio.duration;
      if (mode === state.mode) scheduleEstimate(0);
    });
    media = el("div", { class: "media" }, audio);
  }
  const box = el("div", { class: "file-preview", "data-url": cur.url, "data-own": cur.own ? "1" : undefined },
    media,
    el("div", { class: "file-bar" }, el("span", { class: "name", title: cur.name, text: cur.name }),
      el("button", { type: "button", class: "btn small ghost", onclick: () => setFile(f, null) }, "Remove")));
  slot.append(box);
  if (f.kind === "image" && hasBboxFields()) setupBboxLayer();
}

// ---- bounding boxes (two-person avatar) ---------------------------------------
const hasBboxFields = () => state.byId[state.mode].fields.some((f) => f.type === "bbox");

function parseBox(text) {
  const n = String(text || "").split(/[,;\s]+/).filter(Boolean).map(Number);
  return n.length === 4 && n.every(isFinite) ? n : null;
}

function toggleDraw(name) {
  state.drawTarget = state.drawTarget === name ? null : name;
  const layer = $("#bbox-layer");
  if (!layer) { showError("Upload the reference image first, then draw the box on it."); state.drawTarget = null; }
  for (const key of ["bbox1", "bbox2"]) {
    const fe = state.fieldEls[key];
    if (fe) {
      fe.drawBtn.classList.toggle("on", state.drawTarget === key);
      fe.drawBtn.textContent = state.drawTarget === key ? "Drag on the image…" : "Draw on image";
    }
  }
  if (layer) layer.classList.toggle("idle", !state.drawTarget);
}

function setupBboxLayer() {
  const layer = $("#bbox-layer");
  const img = layer.parentElement.querySelector("img");
  let start = null, live = null;
  const pos = (e) => {
    const r = layer.getBoundingClientRect();
    return [Math.min(Math.max(e.clientX - r.left, 0), r.width), Math.min(Math.max(e.clientY - r.top, 0), r.height)];
  };
  layer.addEventListener("pointerdown", (e) => {
    if (!state.drawTarget) return;
    layer.setPointerCapture(e.pointerId);
    start = pos(e);
    live = el("div", { class: "bbox-rect", style: `border-color:${state.drawTarget === "bbox1" ? "var(--p1)" : "var(--p2)"}` });
    layer.append(live);
  });
  layer.addEventListener("pointermove", (e) => {
    if (!start) return;
    const [x, y] = pos(e);
    Object.assign(live.style, { left: `${Math.min(x, start[0])}px`, top: `${Math.min(y, start[1])}px`, width: `${Math.abs(x - start[0])}px`, height: `${Math.abs(y - start[1])}px` });
  });
  layer.addEventListener("pointerup", (e) => {
    if (!start) return;
    const [x, y] = pos(e);
    const sx = img.naturalWidth / layer.clientWidth, sy = img.naturalHeight / layer.clientHeight;
    const box = [Math.min(y, start[1]) * sy, Math.min(x, start[0]) * sx, Math.max(y, start[1]) * sy, Math.max(x, start[0]) * sx].map(Math.round);
    start = null; live.remove(); live = null;
    if (box[2] - box[0] < 4 || box[3] - box[1] < 4) return;
    const name = state.drawTarget;
    state.fieldEls[name].input.value = box.join(", ");
    onValue(name, box.join(", "));
    toggleDraw(name);
  });
}

function drawBoxes() {
  const layer = $("#bbox-layer");
  if (!layer) return;
  const img = layer.parentElement.querySelector("img");
  if (!img.naturalWidth) return;
  layer.querySelectorAll(".bbox-rect.saved").forEach((n) => n.remove());
  const sx = layer.clientWidth / img.naturalWidth, sy = layer.clientHeight / img.naturalHeight;
  const vals = state.values[state.mode];
  [["bbox1", "var(--p1)", "1"], ["bbox2", "var(--p2)", "2"]].forEach(([name, color, tag]) => {
    const b = parseBox(vals[name]);
    if (!b) return;
    layer.append(el("div", {
      class: "bbox-rect saved",
      style: `border-color:${color};left:${b[1] * sx}px;top:${b[0] * sy}px;width:${(b[3] - b[1]) * sx}px;height:${(b[2] - b[0]) * sy}px`,
    }, el("span", { style: `background:${color}`, text: `Person ${tag}` })));
  });
}
window.addEventListener("resize", () => drawBoxes());

// ---- visibility, reuse, submit -------------------------------------------------
function visible(f, vals) {
  for (const [k, want] of Object.entries(f.show_if || {})) {
    const have = vals[k];
    if (Array.isArray(want) ? !want.includes(have) : have !== want) return false;
  }
  return true;
}

function applyVisibility() {
  const vals = state.values[state.mode];
  let advVisible = 0;
  for (const { wrap, field } of Object.values(state.fieldEls)) {
    const show = visible(field, vals);
    wrap.hidden = !show;
    if (show && field.advanced) advVisible++;
  }
  $("#advanced").hidden = advVisible === 0;
  updatePromptRequired();
}

// Same rule as the server: the LLM can write the prompt when it's on, set up, and gets an image or audio.
function promptOptional() {
  const mode = state.byId[state.mode], vals = state.values[state.mode];
  if (!mode.prompt_from_media || !vals.enhance_prompt || !llmConfigured()) return false;
  const shown = (kinds) => mode.fields.some((f) => f.type === "file" && kinds.includes(f.kind) && visible(f, vals));
  return (vals.enhance_send_image && shown(["image", "video"])) || (vals.enhance_send_audio && shown(["audio"]));
}

function updatePromptRequired() {
  const fe = state.fieldEls.prompt;
  const star = fe && fe.wrap.querySelector(".req");
  if (star) star.hidden = promptOptional();
}

function renderReuseNote() {
  const note = $("#reuse-note");
  const r = state.reuse;
  if (!r || r.mode !== state.mode) { note.hidden = true; return; }
  note.hidden = false;
  note.replaceChildren(el("span", { text: `Settings loaded from job ${r.jobId}.` }),
    el("button", { type: "button", class: "btn small ghost", onclick: () => { state.reuse = null; renderForm(); } }, "Clear"));
}

function showError(msg) { const b = $("#form-error"); b.textContent = msg; b.hidden = false; }
function hideError() { $("#form-error").hidden = true; }

async function submit(e) {
  e.preventDefault();
  hideError();
  const mode = state.byId[state.mode];
  const vals = state.values[mode.id];
  for (const f of mode.fields) {
    if (f.type !== "file" || !f.required || !visible(f, vals)) continue;
    if (!currentFile(f)) { showError(`${f.label} is required`); return; }
  }
  const fd = new FormData();
  fd.append("mode", mode.id);
  fd.append("params", JSON.stringify(vals));
  for (const [name, file] of Object.entries(state.files[mode.id] || {})) fd.append(name, file, file.name);
  if (state.reuse && state.reuse.mode === mode.id) fd.append("reuse_from", state.reuse.jobId);
  const btn = $("#submit");
  btn.disabled = true; btn.textContent = "Submitting…";
  try {
    await api("/api/jobs", { method: "POST", body: fd });
    await refresh();
    if (window.matchMedia("(max-width: 900px)").matches) $("#active-wrap").scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Generate";
  }
}

function reuseJob(job) {
  const mode = state.byId[job.mode];
  if (!mode) return;
  const vals = {};
  for (const f of mode.fields) if (f.type !== "file" && f.name in job.params) vals[f.name] = job.params[f.name];
  // Start again from what the user typed, not the LLM's rewrite, so it isn't enhanced twice.
  if ("original_prompt" in job.params) vals.prompt = job.params.original_prompt;
  if (job.params.original_prompt_list) vals.prompts = job.params.original_prompt_list.join("\n");
  state.values[job.mode] = { ...modeValues(job.mode), ...vals };
  saveValues();
  state.files[job.mode] = {};
  state.audioDur[job.mode] = {};
  state.reuse = { mode: job.mode, jobId: job.id, inputs: { ...job.inputs } };
  selectMode(job.mode);
  $(".form-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------------------
// Jobs: in-progress cards and gallery
// ---------------------------------------------------------------------------
function promptText(job, original = false) {
  const p = job.params || {};
  const list = original ? p.original_prompt_list : p.prompt_list;
  if (list) return list.map((x, i) => `${i + 1}. ${x}`).join("\n");
  if (original) return p.original_prompt || "";
  return p.prompt || p.prompts || "";
}

const wasEnhanced = (job) => !!(job.params && ("original_prompt" in job.params || job.params.original_prompt_list));

function paramSummary(job) {
  const p = job.params || {};
  const bits = [];
  if (p.model_version) bits.push(p.model_version.replace("avatar-", "Avatar "));
  if (p.width && p.height) bits.push(`${p.width}x${p.height}`);
  if (p.resolution) bits.push(p.resolution);
  if (p.audio_seconds) bits.push(`${p.audio_seconds.toFixed(1)} s audio`);
  if (p.num_segments > 1) bits.push(`${p.num_segments} ${job.mode.startsWith("avatar") ? "segments" : "clips"}`);
  if (p.prompt_list) bits.push(`${p.prompt_list.length} clips`);
  if (p.use_distill) bits.push("fast");
  if (p.use_refine) bits.push("refined 720p");
  if (p.stage_1 === "at2v") bits.push("audio + text");
  if (p.seed !== undefined) bits.push(`seed ${p.seed}`);
  return bits.join(" · ");
}

function overall(job) {
  const pr = job.progress || {};
  const n = (pr.stages || []).length;
  if (!n) return 0;
  let within = pr.steps ? pr.step / pr.steps : 0;
  // Stages without steps, such as loading the model, move by time against their estimate.
  const done = job.stage_elapsed_seconds, left = job.stage_eta_seconds;
  if (!pr.steps && left != null && done + left > 0) within = Math.min(0.95, done / (done + left));
  return Math.min(1, Math.max(0, (pr.stage + within) / n));
}

function updateActiveCard(card, job) {
  const pr = job.progress || {};
  $(".badge", card).textContent = job.mode_label;
  $(".prompt", card).textContent = promptText(job);
  const now = Date.now() / 1000;
  let st;
  if (job.cancelling) st = "Cancelling…";
  else if (job.status === "queued") {
    st = job.queue_position ? `Queued · #${job.queue_position} in line` : "Queued";
    if (job.start_in_seconds != null) st += ` · starts in ~${fmtDuration(job.start_in_seconds)}`;
    if (job.duration_seconds != null) st += ` · takes ~${fmtDuration(job.duration_seconds)}`;
  }
  else st = `Running · ${fmtDuration(now - job.started_at)} elapsed`;
  $(".state", card).textContent = st;
  $(".cancel", card).disabled = !!job.cancelling;

  const bar = $(".progress", card);
  const frac = job.status === "running" ? overall(job) : 0;
  bar.classList.toggle("indeterminate", job.status === "running" && !pr.steps && job.stage_eta_seconds == null && pr.stage === 0);
  $(".bar", bar).style.width = `${(frac * 100).toFixed(1)}%`;
  bar.setAttribute("aria-valuenow", Math.round(frac * 100));

  const stages = pr.stages || [];
  let text = job.status === "queued" ? "Waiting for the GPU" : (stages[pr.stage] || "Starting");
  if (pr.steps) text += ` · step ${pr.step}/${pr.steps}`;
  if (pr.detail) text += ` · ${pr.detail}`;
  $(".stage-text", card).textContent = text;
  if (pr.sec_per_step && pr.steps) $(".stage-text", card).textContent += ` · ${pr.sec_per_step.toFixed(1)} s/step`;
  let eta = "";
  if (job.status === "running") {
    const parts = [`${Math.round(frac * 100)}%`];
    if (job.stage_eta_seconds >= 1) parts.push(`stage: ~${fmtDuration(job.stage_eta_seconds)} left`);
    else if (job.stage_elapsed_seconds != null) parts.push(`stage: ${fmtDuration(job.stage_elapsed_seconds)} so far, finishing`);
    if (job.eta_seconds != null) parts.push(`total: ~${fmtDuration(job.eta_seconds)} left`);
    eta = parts.join(" · ");
  }
  $(".eta", card).textContent = eta;

  const list = $(".stages", card);
  const sig = stages.join("|") + "#" + pr.stage;
  if (list.dataset.sig !== sig) {
    list.dataset.sig = sig;
    list.replaceChildren(...stages.map((s, i) => el("li", { class: i < pr.stage ? "done" : i === pr.stage ? "current" : "", text: s })));
  }

  const out = (job.outputs || []).find((o) => o.primary) || (job.outputs || [])[0];
  const preview = $(".preview", card);
  if (out) {
    preview.hidden = false;
    const v = $("video", preview);
    const src = fileUrl(job, out.file, out.version);
    if (v.dataset.src !== src && (v.paused || v.ended)) { v.dataset.src = src; v.src = src; }
  }
}

function renderActive(jobs) {
  const wrap = $("#active-wrap"), list = $("#active");
  wrap.hidden = jobs.length === 0;
  const ids = new Set(jobs.map((j) => j.id));
  for (const [id, card] of state.activeCards) if (!ids.has(id)) { card.remove(); state.activeCards.delete(id); }
  // oldest first, so the running job sits on top
  [...jobs].reverse().forEach((job, idx) => {
    let card = state.activeCards.get(job.id);
    if (!card) {
      card = $("#tpl-active").content.firstElementChild.cloneNode(true);
      $(".cancel", card).addEventListener("click", async () => {
        const cur = card._job;
        const question = cur.status === "queued" ? "Cancel this queued job?"
          : "Cancel this job? " + ((cur.outputs || []).length ? "The video made so far is kept, but the job can't be resumed." : "Its progress will be lost.");
        if (!confirm(question)) return;
        try { await api(`/api/jobs/${job.id}/cancel`, { method: "POST" }); refresh(); } catch (e) { alert(e.message); }
      });
      state.activeCards.set(job.id, card);
    }
    if (list.children[idx] !== card) list.insertBefore(card, list.children[idx] || null);
    card._job = job;
    updateActiveCard(card, job);
  });
}

function buildCard(job) {
  const card = $("#tpl-card").content.firstElementChild.cloneNode(true);
  card.dataset.id = job.id;
  $(".prompt", card).addEventListener("click", (e) => e.currentTarget.classList.toggle("open"));
  $(".reuse", card).addEventListener("click", () => reuseJob(card._job));
  $(".delete", card).addEventListener("click", async () => {
    if (!confirm("Delete this job and its files?")) return;
    try { await api(`/api/jobs/${job.id}`, { method: "DELETE" }); refresh(); } catch (e) { alert(e.message); }
  });
  return card;
}

function selectOutput(card, file) {
  card._selected = file;
  updateCard(card, card._job, true);
}

function updateCard(card, job, force = false) {
  const sig = JSON.stringify([job.status, job.outputs, job.error]);
  card._job = job;
  if (!force && card.dataset.sig === sig) return;
  card.dataset.sig = sig;
  const outs = job.outputs || [];
  const primary = outs.find((o) => o.primary) || outs[0];
  if (!outs.some((o) => o.file === card._selected)) card._selected = primary && primary.file;
  const sel = outs.find((o) => o.file === card._selected);

  $(".badge", card).textContent = job.mode_label;
  const took = job.finished_at && job.started_at ? ` · took ${fmtDuration(job.finished_at - job.started_at)}` : "";
  $(".when", card).textContent = fmtWhen(job.created_at) + took;
  $(".prompt", card).textContent = promptText(job);
  const promptEl = $(".prompt", card);
  let toggle = $(".prompt-toggle", card);
  if (wasEnhanced(job) && job.params.original_prompt === "") {
    if (toggle) toggle.remove();
    promptEl.textContent = "Written by the LLM: " + promptText(job);
  } else if (wasEnhanced(job)) {
    if (!toggle) {
      toggle = el("button", { type: "button", class: "chip prompt-toggle", onclick: () => {
        card._showOriginal = !card._showOriginal;
        updateCard(card, card._job, true);
      } });
      promptEl.after(toggle);
    }
    toggle.textContent = card._showOriginal ? "Show enhanced prompt" : "Show your original prompt";
    promptEl.textContent = (card._showOriginal ? "Your prompt: " : "Enhanced: ") + promptText(job, !!card._showOriginal);
  } else if (toggle) toggle.remove();
  let meta = paramSummary(job);
  const es = job.params && job.params.enhance_status;
  if (es && !es.startsWith("enhanced")) meta += ` · prompt enhancement ${es}`;
  if (job.status === "failed" && sel) meta += ` · failed: ${job.error}`;
  if (job.status === "cancelled" && sel) meta += " · cancelled (partial result)";
  $(".meta", card).textContent = meta;

  const video = $(".player video", card), box = $(".failed-box", card);
  if (sel) {
    const src = fileUrl(job, sel.file, sel.version);
    if (video.dataset.src !== src) { video.dataset.src = src; video.src = src; }
    video.hidden = false; box.hidden = true;
  } else {
    video.removeAttribute("src"); video.dataset.src = ""; video.hidden = true;
    box.hidden = false;
    box.className = "failed-box" + (job.status === "cancelled" ? " cancelled" : "");
    box.textContent = job.status === "cancelled" ? "Cancelled" : `Failed\n${job.error || ""}`;
  }

  const outsEl = $(".outputs", card);
  outsEl.replaceChildren(...(outs.length > 1 ? outs.map((o) => el("button", {
    type: "button", class: "chip" + (o.file === card._selected ? " on" : ""), "aria-pressed": String(o.file === card._selected),
    onclick: () => selectOutput(card, o.file),
  }, o.label)) : []));

  const dl = $(".download", card);
  if (sel) {
    dl.href = fileUrl(job, sel.file, sel.version, true);
    dl.removeAttribute("aria-disabled");
    dl.textContent = outs.length > 1 ? `Download ${sel.label.split(",")[0].toLowerCase()}` : "Download";
  } else {
    dl.removeAttribute("href");
    dl.setAttribute("aria-disabled", "true");
  }
}

function renderGallery(jobs) {
  const gallery = $("#gallery");
  const shown = jobs.filter((j) => state.filter === "all" || (state.filter === "done" ? j.status === "done" : j.status !== "done"));
  const ids = new Set(shown.map((j) => j.id));
  for (const [id, card] of state.cards) if (!ids.has(id)) { card.remove(); state.cards.delete(id); }
  shown.forEach((job, idx) => {
    let card = state.cards.get(job.id);
    if (!card) { card = buildCard(job); state.cards.set(job.id, card); }
    if (gallery.children[idx] !== card) gallery.insertBefore(card, gallery.children[idx] || null);
    updateCard(card, job);
  });
  $("#empty").hidden = shown.length > 0;
  $("#empty").textContent = jobs.length && !shown.length ? "Nothing matches this filter." : "Generated videos will appear here.";
}

const UNLOAD_CHOICES = [0, 5, 10, 30, 60, 120];
let unloadSaving = false;

function unloadSelect(current) {
  const opts = UNLOAD_CHOICES.includes(current) ? UNLOAD_CHOICES : [...UNLOAD_CHOICES, current].sort((a, b) => a - b);
  const select = el("select", {
    class: "pill-select", "aria-label": "Unload the model after the queue is idle for",
    title: "Free GPU memory after the queue has been empty this long",
    onchange: async (e) => {
      unloadSaving = true;
      try {
        await api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ unload_after_min: Number(e.target.value) }) });
      } catch (err) { alert(err.message); }
      unloadSaving = false;
      refresh();
    },
  }, opts.map((m) => el("option", { value: m, text: m ? (m >= 60 && m % 60 === 0 ? `${m / 60} h` : `${m} min`) : "never" })));
  select.value = String(current);
  return el("label", { class: "pill" }, "Auto-unload: ", select);
}

function renderStatus(s) {
  // Don't rebuild the bar while the user has the dropdown open or a save is in flight.
  const open = document.activeElement && document.activeElement.classList.contains("pill-select");
  if (open || unloadSaving) return;
  const pills = [];
  if (s.fake) pills.push(["Backend", "simulated"]);
  else if (s.gpu && s.gpu.name) pills.push(["GPU", s.gpu.name + (s.gpu.allocated_gb != null ? ` · ${s.gpu.allocated_gb} GB in use` : "")]);
  pills.push(["Model", s.loaded_model || "none loaded"]);
  pills.push(["Queue", s.running ? `1 running${s.queued ? `, ${s.queued} waiting` : ""}` : (s.queued ? `${s.queued} waiting` : "idle")]);
  const nodes = pills.map(([k, v]) => el("span", { class: "pill" }, `${k}: `, el("b", { text: v })));
  nodes.push(unloadSelect(s.unload_after_min || 0));
  if (s.loaded_model) {
    const busy = s.running || s.queued;
    nodes.push(el("button", {
      type: "button", class: "btn small ghost", disabled: !!busy,
      title: busy ? "Available once the queue is empty" : "Free the GPU memory now. The next job loads the model again.",
      onclick: async (e) => {
        e.currentTarget.disabled = true;
        e.currentTarget.textContent = "Unloading…";
        try { await api("/api/unload", { method: "POST" }); } catch (err) { alert(err.message); }
        setTimeout(refresh, 1500);
      },
    }, "Unload model"));
  }
  $("#status").replaceChildren(...nodes);
}

let pollTimer = null;
async function refresh() {
  clearTimeout(pollTimer);
  let active = false;
  try {
    const [{ jobs }, status] = await Promise.all([api("/api/jobs"), api("/api/status")]);
    state.jobs = jobs;
    const act = jobs.filter((j) => j.status === "queued" || j.status === "running");
    active = act.length > 0;
    renderActive(act);
    renderGallery(jobs.filter((j) => j.status !== "queued" && j.status !== "running"));
    renderStatus(status);
    if (active || state.wasActive) updateEstimate();  // queue wait and timings change as jobs run
    state.wasActive = active;
  } catch (e) {
    $("#status").replaceChildren(el("span", { class: "pill" }, "Server unreachable: ", el("b", { text: e.message })));
  }
  const delay = document.hidden ? 10000 : active ? 1500 : 5000;
  pollTimer = setTimeout(refresh, delay);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Settings dialog
// ---------------------------------------------------------------------------
const llmConfigured = () => !!(state.settings.llm_url && state.settings.llm_model);

function updateLlmWarning() {
  const w = $("#llm-warning");
  if (w) w.hidden = llmConfigured();
  updatePromptRequired();
}

async function loadSettings() {
  try { state.settings = await api("/api/settings"); } catch { /* keep the old values */ }
  updateLlmWarning();
}

function fillModels(models, selected) {
  const select = $("#llm-model");
  const list = [...new Set([...(selected ? [selected] : []), ...models])];
  select.replaceChildren(...(list.length ? list : [""]).map((m) => el("option", { value: m, text: m || "Load the list of models first" })));
  select.value = selected || list[0] || "";
}

async function loadModels() {
  const status = $("#llm-models-status"), btn = $("#llm-load");
  const url = $("#llm-url").value.trim();
  if (!url) { status.textContent = "Enter the API URL first."; return; }
  btn.disabled = true; status.textContent = "Loading models…";
  try {
    const { models } = await api("/api/llm/models", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, api_key: $("#llm-key").value || undefined }) });
    fillModels(models, models.includes($("#llm-model").value) ? $("#llm-model").value : models[0]);
    status.textContent = models.length ? `${models.length} model${models.length === 1 ? "" : "s"} available.` : "The API returned no models.";
  } catch (e) {
    status.textContent = e.message;
  } finally { btn.disabled = false; }
}

function openSettings() {
  const s = state.settings;
  $("#llm-url").value = s.llm_url || "";
  $("#llm-key").value = "";
  $("#llm-key").placeholder = s.llm_has_key ? "Saved. Leave empty to keep it." : "";
  const help = $("#llm-key-help");
  help.replaceChildren(s.llm_has_key
    ? el("button", { type: "button", class: "btn small ghost", onclick: async () => {
        await saveSettings({ llm_api_key: "" }); openSettings(); } }, "Remove the saved key")
    : document.createTextNode(s.llm_key_from_env ? "Using the key from LONGCAT_LLM_API_KEY." : "Stored on the server, never shown again."));
  fillModels([], s.llm_model || "");
  $("#llm-models-status").textContent = "";
  $("#settings-error").hidden = true;
  $("#settings").showModal();
  if (s.llm_url) loadModels();
}

async function saveSettings(changes) {
  state.settings = await api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(changes) });
  updateLlmWarning();
}

function setupSettings() {
  $("#open-settings").addEventListener("click", openSettings);
  $("#settings-cancel").addEventListener("click", () => $("#settings").close());
  $("#llm-load").addEventListener("click", loadModels);
  $("#settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const changes = { llm_url: $("#llm-url").value.trim(), llm_model: $("#llm-model").value };
    if ($("#llm-key").value) changes.llm_api_key = $("#llm-key").value;
    try {
      await saveSettings(changes);
      $("#settings").close();
    } catch (err) {
      const box = $("#settings-error"); box.textContent = err.message; box.hidden = false;
    }
  });
}

async function init() {
  const { modes } = await api("/api/modes");
  state.modes = modes;
  state.byId = Object.fromEntries(modes.map((m) => [m.id, m]));
  const saved = store.get("lcv.mode", null);
  const first = modes.find((m) => m.enabled) || modes[0];
  state.mode = saved && state.byId[saved] && state.byId[saved].enabled ? saved : first.id;
  setupSettings();
  await loadSettings();
  renderModes();
  renderForm();
  $("#form").addEventListener("submit", submit);
  $("#reset").addEventListener("click", () => {
    delete state.values[state.mode];
    state.files[state.mode] = {};
    if (state.reuse && state.reuse.mode === state.mode) state.reuse = null;
    saveValues();
    renderForm();
  });
  $("#filters").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    if (!b) return;
    state.filter = b.dataset.filter;
    document.querySelectorAll("#filters .chip").forEach((c) => c.classList.toggle("on", c === b));
    renderGallery(state.jobs.filter((j) => j.status !== "queued" && j.status !== "running"));
  });
  refresh();
}

init().catch((e) => {
  document.body.prepend(el("div", { class: "form-error", text: `Failed to start: ${e.message}` }));
});
