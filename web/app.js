/* LibriTTS Voice Browser — single page, no framework.
 *
 * Loads data/scores/scores.json (keyed by speaker name) and
 * data/samples/manifest.json (name -> wav filename), builds a live
 * min/max range filter per numeric metric, renders the speaker table,
 * and plays the sample wavs from data/samples/.
 *
 * The data/ directory sits next to this file's directory in the repo
 * checkout (web/../data/) and at the site root on GitHub Pages
 * (see scripts/build-gh-pages.sh); the base is probed once at startup
 * so the same app.js works in both layouts.
 */
(() => {
  "use strict";

  const DATA = { base: "" };

  async function probeDataBase() {
    for (const base of ["data/", "../data/"]) {
      try {
        const resp = await fetch(base + "scores/scores.json", { method: "HEAD" });
        if (resp.ok) { DATA.base = base; return; }
      } catch { /* not served from this base here */ }
    }
    throw new Error("data/ not found at data/ or ../data/");
  }

  // Numeric metrics: grouped, with a dot-path into each score record.
  // `fmt` renders a table cell; `dec` formats slider range labels.
  const METRICS = [
    { group: "Quality", key: "naturalness_mos", label: "Naturalness (MOS)",
      path: "naturalness.naturalness_mos", fmt: v => v.toFixed(2), dec: 2 },
    { group: "Quality", key: "clarity_wer", label: "Clarity (WER)",
      path: "clarity.clarity_wer",
      fmt: v => (v < 1 ? v.toFixed(3) : v.toFixed(2)), dec: 3 },
    { group: "Emotion", key: "valence", label: "Valence",
      path: "emotion.valence", fmt: v => v.toFixed(2), dec: 2 },
    { group: "Emotion", key: "arousal", label: "Arousal",
      path: "emotion.arousal", fmt: v => v.toFixed(2), dec: 2 },
    { group: "Emotion", key: "dominance", label: "Dominance",
      path: "emotion.dominance", fmt: v => v.toFixed(2), dec: 2 },
    { group: "Age & gender", key: "age_years", label: "Age (years)",
      path: "age_gender.age_years", fmt: v => v.toFixed(1), dec: 1 },
    { group: "Speech features", key: "pitch_mean_hz", label: "Pitch mean (Hz)",
      path: "features.pitch_mean_hz", fmt: v => Math.round(v).toLocaleString(), dec: 0 },
    { group: "Speech features", key: "pitch_std_hz", label: "Pitch std (Hz)",
      path: "features.pitch_std_hz", fmt: v => Math.round(v).toLocaleString(), dec: 0 },
    { group: "Speech features", key: "spectral_centroid_hz", label: "Spectral centroid (Hz)",
      path: "features.spectral_centroid_hz", fmt: v => Math.round(v).toLocaleString(), dec: 0 },
    { group: "Speech features", key: "speech_rate_wps", label: "Speech rate (w/s)",
      path: "features.speech_rate_wps", fmt: v => v.toFixed(2), dec: 2 },
    { group: "Speech features", key: "loudness_rms_db", label: "Loudness (RMS dB)",
      path: "features.loudness_rms_db", fmt: v => v.toFixed(1), dec: 1 },
  ];

  // Table columns: play button first, then name, gender, then metrics.
  const COLUMNS = [
    { id: "play", label: "Audio" },
    { id: "name", label: "Speaker" },
    { id: "gender", label: "Gender" },
    ...METRICS.map(m => ({ id: m.key, label: m.label })),
  ];

  const state = {
    scores: null,          // { name: scoreRecord }
    manifest: null,        // { name: wavFile }
    rows: [],              // { name, gender, vals, el }
    byName: new Map(),     // name -> row
    filters: new Map(),    // metricKey -> [lo, hi]
    genders: new Set(),    // active gender toggles: "f" and/or "m"; empty = all
    search: "",
    shown: null,           // rows visible after last filter pass
    sortKey: "name",
    sortDir: 1,
    playing: null,         // speaker name currently playing
    playingUrl: null,      // absolute URL currently loaded in <audio>
  };

  const els = {
    totalCount: document.querySelector("#total-count"),
    search: document.querySelector("#search"),
    genderFilter: document.querySelector("#gender-filter"),
    metricGroups: document.querySelector("#metric-groups"),
    reset: document.querySelector("#reset"),
    status: document.querySelector("#status"),
    headRow: document.querySelector("#head-row"),
    voiceRows: document.querySelector("#voice-rows"),
    player: document.querySelector("#player"),
    loadError: document.querySelector("#load-error"),
    empty: document.querySelector("#empty"),
  };

  function getPath(obj, path) {
    return path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);
  }

  function genderOf(record) {
    const g = record.age_gender.gender;
    let best = "female";
    for (const k of ["child", "female", "male"]) {
      if (g[k] > g[best]) best = k;
    }
    const cls = { child: "c", female: "f", male: "m" }[best];
    return { cls, label: best };
  }

  // A slider step with one significant digit, so the thumbs move smoothly
  // and the range endpoints land exactly on the data min/max.
  function sliderStep(lo, hi) {
    const raw = (hi - lo) / 400 || 1;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
    return nice * mag;
  }

  function fmtRange(m, v) {
    return v.toFixed(m.dec);
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, c => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  // Build one dual-range (min/max) slider for a metric. The two native
  // inputs are overlapped (thumbs are the only pointer targets); the
  // painted .fill span shows the selected band.
  function buildSlider(m) {
    const vals = state.rows.map(r => r.vals[m.key]);
    const dataLo = Math.min(...vals), dataHi = Math.max(...vals);
    const step = sliderStep(dataLo, dataHi);
    const lo = Math.floor(dataLo / step) * step;
    const hi = Math.ceil(dataHi / step) * step;

    const wrap = document.createElement("div");
    wrap.className = "metric";

    const head = document.createElement("div");
    head.className = "metric-head";
    const label = document.createElement("span");
    label.className = "metric-label";
    label.textContent = m.label;
    const range = document.createElement("span");
    range.className = "metric-range";
    head.append(label, range);

    const dual = document.createElement("div");
    dual.className = "dual";
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";

    const mk = which => {
      const inp = document.createElement("input");
      inp.type = "range";
      inp.min = lo;
      inp.max = hi;
      inp.step = step;
      inp.value = which === "lo" ? lo : hi;
      inp.setAttribute("aria-label", `${m.label} ${which === "lo" ? "minimum" : "maximum"}`);
      return inp;
    };
    const loInp = mk("lo"), hiInp = mk("hi");
    dual.append(track, fill, loInp, hiInp);

    const update = () => {
      let a = parseFloat(loInp.value), b = parseFloat(hiInp.value);
      // thumbs may meet but not cross: the one being dragged wins
      if (a > b) {
        if (loInp.dataset.drag === "1") { hiInp.value = String(a); b = a; }
        else { loInp.value = String(b); a = b; }
      }
      state.filters.set(m.key, [a, b]);
      const pctL = ((a - lo) / (hi - lo)) * 100;
      const pctR = ((b - lo) / (hi - lo)) * 100;
      fill.style.left = pctL + "%";
      fill.style.width = (pctR - pctL) + "%";
      range.textContent = `${fmtRange(m, a)} – ${fmtRange(m, b)}`;
      applyFilters();
    };

    const zFix = () => {
      // when both thumbs sit at the top end, the min thumb must win the
      // pointer race, otherwise it gets trapped under the max thumb
      const a = parseFloat(loInp.value);
      loInp.style.zIndex = a >= hi - step / 2 ? 5 : 3;
    };

    loInp.addEventListener("pointerdown", () => (loInp.dataset.drag = "1"));
    hiInp.addEventListener("pointerdown", () => (hiInp.dataset.drag = "1"));
    window.addEventListener("pointerup", () => {
      loInp.dataset.drag = "";
      hiInp.dataset.drag = "";
    });
    loInp.addEventListener("input", () => { update(); zFix(); });
    hiInp.addEventListener("input", () => { update(); zFix(); });
    zFix();
    update(); // set initial fill + label + full-range filter

    wrap.append(head, dual);
    m._slider = { loInp, hiInp, lo, hi, step, update };
    return wrap;
  }

  function buildControls() {
    els.metricGroups.innerHTML = "";
    let groupEl = null, lastGroup = null;
    for (const m of METRICS) {
      if (m.group !== lastGroup) {
        groupEl = document.createElement("div");
        groupEl.className = "group";
        const title = document.createElement("p");
        title.className = "group-title";
        title.textContent = m.group;
        groupEl.appendChild(title);
        els.metricGroups.appendChild(groupEl);
        lastGroup = m.group;
      }
      groupEl.appendChild(buildSlider(m));
    }
  }

  // Build the full row set once (904 rows is small); filtering then just
  // toggles `hidden` instead of rebuilding the DOM on every slider tick.
  function buildRows() {
    for (const [name, rec] of Object.entries(state.scores)) {
      const vals = {};
      for (const m of METRICS) vals[m.key] = getPath(rec, m.path);
      const g = genderOf(rec);

      const tr = document.createElement("tr");
      tr.dataset.name = name;

      const tdPlay = document.createElement("td");
      tdPlay.className = "cell-play";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "play-btn";
      btn.textContent = "▶";
      btn.setAttribute("aria-label", `Play ${name}`);
      tdPlay.appendChild(btn);

      const tdName = document.createElement("td");
      tdName.className = "cell-name";
      tdName.textContent = name;

      const tdG = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = "badge " + g.cls;
      badge.textContent = g.cls;
      badge.title = g.label;
      tdG.appendChild(badge);

      tr.append(tdPlay, tdName, tdG);
      for (const m of METRICS) {
        const td = document.createElement("td");
        td.textContent = m.fmt(vals[m.key]);
        tr.appendChild(td);
      }
      els.voiceRows.appendChild(tr);

      const row = { name, gender: g.cls, vals, el: tr };
      state.rows.push(row);
      state.byName.set(name, row);
    }
  }

  function buildHead() {
    for (const c of COLUMNS) {
      const th = document.createElement("th");
      if (c.id !== "play") th.dataset.sort = c.id;
      th.textContent = c.label;
      els.headRow.appendChild(th);
    }
    els.headRow.addEventListener("click", e => {
      const th = e.target.closest("th");
      if (!th || !th.dataset.sort) return;
      if (state.sortKey === th.dataset.sort) state.sortDir *= -1;
      else { state.sortKey = th.dataset.sort; state.sortDir = 1; }
      applySort();
    });
  }

  function applySort() {
    const { sortKey, sortDir } = state;
    state.rows.sort((a, b) => {
      let av, bv;
      if (sortKey === "name") { av = a.name; bv = b.name; }
      else if (sortKey === "gender") { av = a.gender; bv = b.gender; }
      else { av = a.vals[sortKey]; bv = b.vals[sortKey]; }
      const cmp = typeof av === "string" ? av.localeCompare(bv) : av - bv;
      return cmp * sortDir || a.name.localeCompare(b.name);
    });
    for (const r of state.rows) els.voiceRows.appendChild(r.el);

    for (const th of els.headRow.children) {
      const old = th.querySelector(".arrow");
      if (old) old.remove();
      if (th.dataset.sort === sortKey) {
        const arrow = document.createElement("span");
        arrow.className = "arrow";
        arrow.textContent = sortDir === 1 ? "▲" : "▼";
        th.appendChild(arrow);
      }
    }
    updateStatus();
  }

  function applyFilters() {
    const q = state.search.trim().toLowerCase();
    let shown = 0;
    for (const r of state.rows) {
      let ok = (!q || r.name.toLowerCase().includes(q))
        && (state.genders.size === 0 || state.genders.has(r.gender));
      if (ok) {
        for (const m of METRICS) {
          const f = state.filters.get(m.key);
          if (f && (r.vals[m.key] < f[0] || r.vals[m.key] > f[1])) {
            ok = false;
            break;
          }
        }
      }
      r.el.hidden = !ok;
      if (ok) shown++;
    }
    state.shown = shown;
    els.empty.hidden = shown !== 0;
    updateStatus();
  }

  function updateStatus() {
    const total = state.rows.length;
    const shown = state.shown == null ? total : state.shown;
    els.status.textContent = `Showing ${shown} of ${total} speakers`;
  }

  function markPlaying(name) {
    if (state.playing) {
      const prev = state.byName.get(state.playing);
      if (prev) {
        prev.el.classList.remove("playing");
        prev.el.querySelector(".play-btn").textContent = "▶";
      }
    }
    state.playing = name;
    if (name) {
      const row = state.byName.get(name);
      row.el.classList.add("playing");
      row.el.querySelector(".play-btn").textContent = "❚❚";
    }
  }

  function togglePlay(name) {
    const p = els.player;
    if (state.playing === name) {
      p.pause();
      p.currentTime = 0;
      markPlaying(null);
      return;
    }
    const file = state.manifest[name];
    if (!file) {
      els.status.textContent = `No sample file for ${name}`;
      return;
    }
    const url = DATA.base + "samples/" + encodeURIComponent(file);
    if (state.playingUrl !== url) {
      p.src = url;
      state.playingUrl = url;
    }
    markPlaying(name);
    p.play().catch(err => {
      console.error("playback failed:", err);
      markPlaying(null);
    });
  }

  function bindEvents() {
    els.search.addEventListener("input", () => {
      state.search = els.search.value;
      applyFilters();
    });

    for (const btn of els.genderFilter.querySelectorAll(".toggle-btn")) {
      btn.addEventListener("click", () => {
        const g = btn.dataset.gender;
        if (state.genders.has(g)) state.genders.delete(g);
        else state.genders.add(g);
        btn.setAttribute("aria-pressed", String(state.genders.has(g)));
        applyFilters();
      });
    }

    els.reset.addEventListener("click", () => {
      for (const m of METRICS) {
        const s = m._slider;
        s.loInp.value = String(s.lo);
        s.hiInp.value = String(s.hi);
        s.update();
      }
      els.search.value = "";
      state.search = "";
      state.genders.clear();
      for (const btn of els.genderFilter.querySelectorAll(".toggle-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }
      applyFilters();
      state.sortKey = "name";
      state.sortDir = 1;
      applySort();
    });

    // one delegated listener for every row's play button
    els.voiceRows.addEventListener("click", e => {
      const btn = e.target.closest(".play-btn");
      if (btn) togglePlay(btn.closest("tr").dataset.name);
    });

    els.player.addEventListener("ended", () => markPlaying(null));
    els.player.addEventListener("error", () => {
      markPlaying(null);
      state.playingUrl = null;
    });
  }

  async function fetchJson(url) {
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
    return resp.json();
  }

  function showLoadError(err) {
    console.error(err);
    els.status.textContent = "Failed to load data";
    els.loadError.hidden = false;
    els.loadError.innerHTML =
      `Could not load the score data (${escapeHtml(err.message)}). ` +
      `Serve the repo root as a static site, e.g. ` +
      `<code>python3 -m http.server</code>, then open <code>/web/</code>.`;
  }

  async function init() {
    try {
      await probeDataBase();
      const [scores, manifest] = await Promise.all([
        fetchJson(DATA.base + "scores/scores.json"),
        fetchJson(DATA.base + "samples/manifest.json"),
      ]);
      state.scores = scores;
      state.manifest = manifest;
      els.totalCount.textContent = String(Object.keys(scores).length);
      buildRows();       // rows first: sliders derive their range from the data
      buildControls();   // sliders (initial filter = full data range)
      buildHead();
      bindEvents();
      applyFilters();
      applySort();       // default: name ascending
    } catch (err) {
      showLoadError(err);
    }
  }

  init();
})();
