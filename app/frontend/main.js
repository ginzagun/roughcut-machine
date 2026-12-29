const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { open: openDialog } = window.__TAURI__.dialog;

let selectedInputs = [];
let lastOutputDir = null;
let isRunning = false;
let startTime = null;
let timerId = null;

const el = (id) => document.getElementById(id);

const PERSIST_IDS = [
  "opt-engine",
  "inp-gemini-key",
  "opt-lang",
  "chk-diarize",
  "chk-fillers",
  "chk-retakes",
  "chk-sentence",
  "opt-codec",
  "opt-orientation",
  "opt-resolution",
  "opt-fit",
  "opt-sort",
  "opt-pause",
  "chk-dedup",
  "chk-black",
  "chk-blur",
  "chk-shaky",
  "chk-unpurpose",
  "chk-shotlist",
  "chk-srt",
  "chk-denoise",
  "chk-fcpxml",
  "chk-loudnorm",
  "chk-reveal",
];

function syncGeminiPanel() {
  const stock = el("opt-engine").value === "stockshot";
  const shakyOn = el("chk-shaky").checked;
  el("opt-pause").disabled = isRunning || stock;
  el("chk-srt").disabled = isRunning || stock;
  const note = el("stock-note");
  note.hidden = !stock;
  if (stock) {
    if (!shakyOn) {
      note.textContent = "⚠ Aktifkan filter Goyang agar ayunan awal/akhir kamera ikut dipangkas.";
      note.classList.add("warn");
    } else {
      note.textContent = "Minimal 2,5 detik per klip (abaikan jeda audio). Filter Goyang memangkas ayunan awal/akhir.";
      note.classList.remove("warn");
    }
  } else {
    note.classList.remove("warn");
  }
  const isGemini = el("opt-engine").value === "gemini";
  el("gemini-panel").classList.toggle("hidden", !isGemini);
}

function loadPrefs() {
  for (const id of PERSIST_IDS) {
    const raw = localStorage.getItem("rc2_" + id);
    if (raw === null) continue;
    const node = el(id);
    if (!node) continue;
    if (node.type === "checkbox") {
      node.checked = raw === "true";
    } else if (node.tagName === "INPUT") {
      node.value = raw;
    } else {
      const hasOption = Array.from(node.options || []).some((o) => o.value === raw);
      if (hasOption) node.value = raw;
    }
  }
  syncGeminiPanel();
}

function savePref(id) {
  const node = el(id);
  if (!node) return;
  localStorage.setItem("rc2_" + id, node.type === "checkbox" ? String(node.checked) : node.value);
}

function fmtBytes(b) {
  if (!b || b <= 0) return "0 B";
  const gb = 1024 ** 3;
  const mb = 1024 ** 2;
  const kb = 1024;
  if (b >= gb) return `${(b / gb).toFixed(2)} GB`;
  if (b >= mb) return `${(b / mb).toFixed(1)} MB`;
  if (b >= kb) return `${Math.round(b / kb)} KB`;
  return `${b} B`;
}

function fmtDur(sec) {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function setInputs(paths) {
  if (!paths || !paths.length) return;
  selectedInputs = paths;
  if (paths.length === 1) {
    const parts = paths[0].split(/[\\/]/);
    el("drop-title").textContent = parts[parts.length - 1] || paths[0];
    el("drop-sub").textContent = paths[0];
  } else {
    el("drop-title").textContent = `${paths.length} item dipilih`;
    el("drop-sub").textContent = paths.map((p) => p.split(/[\\/]/).pop()).join(", ");
  }
  el("btn-clear").classList.remove("hidden");
  el("btn-start").disabled = isRunning;
}

function clearInputs() {
  if (isRunning) return;
  selectedInputs = [];
  el("drop-title").textContent = "Seret Folder Rekaman atau File Video ke Sini";
  el("drop-sub").textContent = "Mode Offline berjalan 100% lokal · Mode Gemini mengirim audio MP3 ringan ke Google AI";
  el("btn-clear").classList.add("hidden");
  el("btn-start").disabled = true;
}

function appendLog(line) {
  const box = el("log-box");
  box.textContent += (box.textContent ? "\n" : "") + line;
  box.scrollTop = box.scrollHeight;
}

function setRunningUI(running) {
  isRunning = running;
  el("idle-actions").classList.toggle("hidden", running);
  el("run-actions").classList.toggle("hidden", !running);
  el("btn-pick-folder").disabled = running;
  el("btn-pick-files").disabled = running;
  el("btn-clear").disabled = running;
  for (const id of PERSIST_IDS) {
    const node = el(id);
    if (node) node.disabled = running;
  }
  el("btn-start").disabled = running || selectedInputs.length === 0;

  syncGeminiPanel();
  if (running) {
    startTime = Date.now();
    el("progress-bar").value = 0;
    el("stage-text").textContent = "Menyiapkan…";
    el("progress-meta").textContent = "0% · 0:00";
    if (timerId) clearInterval(timerId);
    timerId = setInterval(() => {
      const pct = Math.round(el("progress-bar").value * 100);
      const elapsed = Math.floor((Date.now() - startTime) / 1000);
      el("progress-meta").textContent = `${pct}% · ${fmtDur(elapsed)}`;
    }, 500);
  } else if (timerId) {
    clearInterval(timerId);
    timerId = null;
  }
}

function buildSettings() {
  const key = el("inp-gemini-key").value.trim();
  return {
    engine: el("opt-engine").value,
    lang: el("opt-lang").value,
    gemini_api_key: key ? key : null,
    diarize: el("chk-diarize").checked,
    remove_fillers: el("chk-fillers").checked,
    remove_retakes: el("chk-retakes").checked,
    sentence_aware: el("chk-sentence").checked,
    denoise: el("chk-denoise").checked && !el("chk-denoise").disabled,
    dedup: el("chk-dedup").checked,
    dedup_visual: el("chk-dedup").checked,
    max_pause: parseFloat(el("opt-pause").value),
    remove_black: el("chk-black").checked,
    remove_blur: el("chk-blur").checked,
    remove_shaky: el("chk-shaky").checked,
    remove_unpurpose: el("chk-unpurpose").checked,
    codec: el("opt-codec").value,
    orientation: el("opt-orientation").value,
    resolution: el("opt-resolution").value,
    fit: el("opt-fit").value,
    loudnorm: el("chk-loudnorm").checked,
    render_video: true,
    write_fcpxml: el("chk-fcpxml").checked,
    write_srt: el("opt-engine").value !== "stockshot" && el("chk-srt").checked,
    write_shotlist: el("chk-shotlist").checked,
    sort: el("opt-sort").value,
  };
}

async function init() {
  loadPrefs();
  for (const id of PERSIST_IDS) {
    const node = el(id);
    if (!node) continue;
    const evt = node.tagName === "INPUT" && node.type === "password" ? "input" : "change";
    node.addEventListener(evt, () => {
      savePref(id);
      if (id === "opt-engine" || id === "chk-shaky") syncGeminiPanel();
    });
  }

  try {
    const env = await invoke("check_environment");
    const hw = env.has_hevc_hw ? "VideoToolbox HW" : env.has_libx265 ? "CPU x265" : "FFmpeg";
    const df = env.has_deep_filter ? " + Denoise" : "";
    el("env-badge").textContent = `${env.bundled ? "Standalone v2" : "System FFmpeg"} · ${hw}${df}`;
    if (!env.has_deep_filter) {
      el("chk-denoise").checked = false;
      el("chk-denoise").disabled = true;
    }
  } catch (e) {
    el("env-badge").textContent = "FFmpeg tidak ditemukan";
    appendLog("Error: " + e);
  }

  el("btn-pick-folder").addEventListener("click", async () => {
    const picked = await openDialog({ directory: true, multiple: true, title: "Pilih Folder Rekaman" });
    if (picked) setInputs(Array.isArray(picked) ? picked : [picked]);
  });

  el("btn-pick-files").addEventListener("click", async () => {
    const picked = await openDialog({
      multiple: true,
      title: "Pilih File Video",
      filters: [{ name: "Video", extensions: ["mp4", "mov", "m4v", "mkv", "mts", "m2ts", "avi", "webm", "3gp"] }],
    });
    if (picked) setInputs(Array.isArray(picked) ? picked : [picked]);
  });

  el("btn-clear").addEventListener("click", clearInputs);

  el("btn-open-out").addEventListener("click", () => {
    if (lastOutputDir) invoke("reveal_path", { path: lastOutputDir });
  });

  el("btn-start").addEventListener("click", async () => {
    if (!selectedInputs.length || isRunning) return;
    el("result-banner").classList.add("hidden");
    el("log-box").textContent = "";
    lastOutputDir = null;
    el("btn-open-out").classList.add("hidden");
    setRunningUI(true);
    try {
      await invoke("start_roughcut", { inputs: selectedInputs, settings: buildSettings() });
    } catch (e) {
      setRunningUI(false);
      appendLog("Gagal memulai: " + e);
    }
  });

  el("btn-cancel").addEventListener("click", () => {
    el("stage-text").textContent = "Membatalkan…";
    invoke("cancel_roughcut");
  });

  const dz = el("drop-zone");
  const webview = window.__TAURI__.webview?.getCurrentWebview?.();
  if (webview && typeof webview.onDragDropEvent === "function") {
    await webview.onDragDropEvent((event) => {
      const p = event.payload;
      if (p.type === "enter" || p.type === "over") {
        dz.classList.add("drag-over");
      } else if (p.type === "leave") {
        dz.classList.remove("drag-over");
      } else if (p.type === "drop") {
        dz.classList.remove("drag-over");
        if (!isRunning && p.paths && p.paths.length) setInputs(p.paths);
      }
    });
  } else {
    await listen("tauri://drag-enter", () => dz.classList.add("drag-over"));
    await listen("tauri://drag-leave", () => dz.classList.remove("drag-over"));
    await listen("tauri://drag-drop", (e) => {
      dz.classList.remove("drag-over");
      if (!isRunning && e.payload?.paths?.length) setInputs(e.payload.paths);
    });
  }

  await listen("roughcut-log", (e) => appendLog(e.payload));

  await listen("roughcut-progress", (e) => {
    const { fraction, stage } = e.payload;
    el("progress-bar").value = fraction;
    if (stage) el("stage-text").textContent = stage;
    const pct = Math.round(fraction * 100);
    const elapsed = startTime ? Math.floor((Date.now() - startTime) / 1000) : 0;
    el("progress-meta").textContent = `${pct}% · ${fmtDur(elapsed)}`;
  });

  await listen("roughcut-done", (e) => {
    setRunningUI(false);
    const res = e.payload;
    if (res.ok && res.report) {
      const r = res.report;
      lastOutputDir = r.output_dir;
      el("btn-open-out").classList.remove("hidden");
      const outs = Object.keys(r.outputs || {}).filter((k) => k !== "report").map((k) => k.toUpperCase());
      const banner = el("result-banner");
      banner.innerHTML =
        `<strong>✓ Selesai!</strong> Storage: <strong>${fmtBytes(r.bytes_in)} → ${fmtBytes(r.bytes_out)}</strong> ` +
        `(hemat ${r.bytes_saved_pct}%) · Durasi: <strong>${fmtDur(r.duration_in)} → ${fmtDur(r.duration_out)}</strong>` +
        (r.duplicates_removed ? ` · ${r.duplicates_removed} duplikat` : "") +
        (outs.length ? ` · Output: ${outs.join(", ")}` : "");
      banner.classList.remove("hidden");
      if (el("chk-reveal").checked && lastOutputDir) {
        invoke("reveal_path", { path: lastOutputDir });
      }
    } else if (res.cancelled) {
      appendLog("\n⚠ Proses dibatalkan.");
    } else {
      appendLog("\n✗ Error: " + (res.error || "Gagal memproses"));
    }
  });
}

init();
