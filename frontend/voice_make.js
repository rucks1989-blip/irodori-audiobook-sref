/* koe-seed v5-sref Voice Make Tab UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const shared = () => window.KoeSeedShared;

  const ANCHOR_STORAGE_KEY = "koeSeed.voiceMakeAnchors.v1";

  const AXIS_DEFS = [
    { key: "gender", label: "性別感", sliderId: "vmSliderGender", valId: "vmValGender", resetId: "btnVmResetGender" },
    { key: "pitch", label: "声の高さ", sliderId: "vmSliderPitch", valId: "vmValPitch", resetId: "btnVmResetPitch" },
    { key: "age", label: "年齢感", sliderId: "vmSliderAge", valId: "vmValAge", resetId: "btnVmResetAge" },
    { key: "thickness", label: "太さ", sliderId: "vmSliderThickness", valId: "vmValThickness", resetId: "btnVmResetThickness" },
    { key: "husky", label: "クリア / ハスキー", sliderId: "vmSliderHusky", valId: "vmValHusky", resetId: "btnVmResetHusky" },
    { key: "brightness", label: "明るさ", sliderId: "vmSliderBrightness", valId: "vmValBrightness", resetId: "btnVmResetBrightness" },
  ];

  const DEFAULT_ANCHORS = {
    gender: { pos_seed: 471217, neg_seed: 180623, max_gain: 0.35 },
    pitch: { pos_seed: 176489, neg_seed: 80377, max_gain: 0.30 },
    age: { pos_seed: 7051286, neg_seed: 755622, max_gain: 0.30 },
    thickness: { pos_seed: 244827, neg_seed: 7178258, max_gain: 0.28 },
    husky: { pos_seed: 9139786, neg_seed: 5212641, max_gain: 0.28 },
    brightness: { pos_seed: 495912, neg_seed: 623964, max_gain: 0.28 },
  };

  function cloneAnchors(src) {
    const out = {};
    AXIS_DEFS.forEach(({ key }) => {
      const a = (src && src[key]) || DEFAULT_ANCHORS[key];
      const pos = parseInt(a.pos_seed, 10);
      const neg = parseInt(a.neg_seed, 10);
      const gain = parseFloat(a.max_gain);
      out[key] = {
        pos_seed: Number.isFinite(pos) && pos >= 0 ? pos : DEFAULT_ANCHORS[key].pos_seed,
        neg_seed: Number.isFinite(neg) && neg >= 0 ? neg : DEFAULT_ANCHORS[key].neg_seed,
        max_gain: Number.isFinite(gain) ? Math.max(0.05, Math.min(1.0, Math.round(gain * 100) / 100)) : DEFAULT_ANCHORS[key].max_gain,
      };
    });
    return out;
  }

  function loadStoredAnchors() {
    try {
      const raw = localStorage.getItem(ANCHOR_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          return cloneAnchors(parsed);
        }
      }
    } catch {
      // ignore
    }
    return cloneAnchors(DEFAULT_ANCHORS);
  }

  function saveStoredAnchors(anchors) {
    try {
      localStorage.setItem(ANCHOR_STORAGE_KEY, JSON.stringify(anchors));
    } catch {
      // ignore
    }
  }

  function clampInt(val, lo, hi, fallback = 0) {
    const n = parseInt(val, 10);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(lo, Math.min(hi, n));
  }

  function clampFloat(val, lo, hi, fallback) {
    const n = parseFloat(val);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(lo, Math.min(hi, n));
  }

  const vmState = {
    baseSeed: 12345,
    baseTemperature: 1.0,
    temperature: 1.0,
    sliders: {
      gender: 0,
      pitch: 0,
      age: 0,
      thickness: 0,
      husky: 0,
      brightness: 0,
    },
    anchors: loadStoredAnchors(),
    styleEnabled: false,
    styleSliders: {
      energy: 0,
      tone: 0,
    },
    durationScale: 1.05,
    voiceStable: false,
    excludeSeeds: [],
    undoStack: [],
    isGenerating: false,
    lastAdjustedGen: null,
    lastBaseGen: null,
    history: [],
    inspectTimer: null,
    inspectSeq: 0,
    lastInspect: null,
  };

  function showVmError(msg) {
    const el = $("vmErrorBanner");
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function showVmInfo(msg) {
    const el = $("vmInfoBanner");
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function formatWeight(w) {
    const rounded = Math.round(w * 1000) / 1000;
    const s = rounded.toFixed(3);
    return s.endsWith("0") ? rounded.toFixed(2) : s;
  }

  function buildBlendEntries() {
    const map = new Map();
    const baseSeed = Math.max(0, Math.round(Number(vmState.baseSeed) || 0));
    map.set(baseSeed, 1.0);

    AXIS_DEFS.forEach(({ key }) => {
      const val = clampInt(vmState.sliders[key], -100, 100, 0);
      if (val === 0) return;
      const anchor = vmState.anchors[key] || DEFAULT_ANCHORS[key];
      const posSeed = Math.max(0, Math.round(Number(anchor.pos_seed) || 0));
      const negSeed = Math.max(0, Math.round(Number(anchor.neg_seed) || 0));
      if (posSeed === negSeed) return;
      const delta = (val / 100.0) * Number(anchor.max_gain || 0.3);
      if (Math.abs(delta) < 0.005) return;
      map.set(posSeed, (map.get(posSeed) || 0) + delta);
      map.set(negSeed, (map.get(negSeed) || 0) - delta);
    });

    const entries = [];
    map.forEach((weight, seed) => {
      const r = Math.round(weight * 1000) / 1000;
      if (Math.abs(r) >= 0.005) {
        entries.push({ seed, weight: r });
      }
    });
    if (entries.length === 0) {
      return [{ seed: baseSeed, weight: 1.0 }];
    }
    return entries;
  }

  function buildAdjustedSref() {
    const entries = buildBlendEntries();
    const temp = clampFloat(vmState.temperature, 0.2, 1.6, 1.0);
    const tempSuffix = Math.abs(temp - 1.0) > 1e-4 ? `?t=${temp.toFixed(2)}` : "";
    if (entries.length === 1 && Math.abs(entries[0].weight - 1.0) < 1e-4) {
      return `sref:${entries[0].seed}${tempSuffix}`;
    }
    const body = entries.map((e) => `${e.seed}:${formatWeight(e.weight)}`).join(",");
    return `sref:${body}${tempSuffix}`;
  }

  function buildBaseOnlySref() {
    const baseSeed = Math.max(0, Math.round(Number(vmState.baseSeed) || 0));
    const temp = clampFloat(vmState.baseTemperature, 0.2, 1.6, 1.0);
    const tempSuffix = Math.abs(temp - 1.0) > 1e-4 ? `?t=${temp.toFixed(2)}` : "";
    return `sref:${baseSeed}${tempSuffix}`;
  }

  function parseSrefString(srefStr) {
    const raw = String(srefStr || "").trim();
    if (!raw) return { entries: [], temp: 1.0 };
    const rest = /^sref:/i.test(raw) ? raw.slice(5).trim() : raw;
    const [bodyPart, queryPart] = rest.split("?");
    let temp = 1.0;
    if (queryPart) {
      const m = queryPart.match(/(?:^|&)(?:t|temperature)=([0-9.]+)/i);
      if (m) {
        const parsedT = parseFloat(m[1]);
        if (Number.isFinite(parsedT)) temp = parsedT;
      }
    }
    const entries = [];
    for (const seg of (bodyPart || "").split(",")) {
      const trimmed = seg.trim();
      if (!trimmed) continue;
      const [seedStr, weightStr] = trimmed.split(":");
      const seed = parseInt(seedStr, 10);
      if (!Number.isFinite(seed) || seed < 0) continue;
      const weight = weightStr !== undefined ? parseFloat(weightStr) : 1.0;
      entries.push({ seed, weight: Number.isFinite(weight) ? weight : 1.0 });
    }
    return { entries, temp };
  }

  function captureSnapshot() {
    return {
      version: 1,
      base_seed: vmState.baseSeed,
      base_temperature: vmState.baseTemperature,
      temperature: vmState.temperature,
      sliders: { ...vmState.sliders },
      anchors: cloneAnchors(vmState.anchors),
      style_enabled: Boolean(vmState.styleEnabled),
      style_sliders: { ...vmState.styleSliders },
      duration_scale: vmState.durationScale,
      voice_stable: Boolean(vmState.voiceStable),
    };
  }

  function pushUndoSnapshot() {
    vmState.undoStack.push(captureSnapshot());
    if (vmState.undoStack.length > 20) vmState.undoStack.shift();
    syncUndoButton();
  }

  function syncUndoButton() {
    const btn = $("btnVmBaseUndo");
    if (btn) {
      btn.disabled = vmState.undoStack.length === 0 || vmState.isGenerating;
    }
  }

  function applySnapshot(snap) {
    if (!snap || typeof snap !== "object") return;
    if (snap.base_seed !== undefined) {
      vmState.baseSeed = Math.max(0, clampInt(snap.base_seed, 0, Number.MAX_SAFE_INTEGER, 12345));
    }
    if (snap.base_temperature !== undefined) {
      vmState.baseTemperature = clampFloat(snap.base_temperature, 0.2, 1.6, 1.0);
    }
    if (snap.temperature !== undefined) {
      vmState.temperature = clampFloat(snap.temperature, 0.2, 1.6, 1.0);
    }
    if (snap.sliders && typeof snap.sliders === "object") {
      AXIS_DEFS.forEach(({ key }) => {
        vmState.sliders[key] = clampInt(snap.sliders[key] ?? 0, -100, 100, 0);
      });
    }
    if (snap.anchors && typeof snap.anchors === "object") {
      vmState.anchors = cloneAnchors(snap.anchors);
      renderAnchorConfigRows();
    }
    if (snap.duration_scale !== undefined && snap.duration_scale !== null) {
      vmState.durationScale = clampFloat(snap.duration_scale, 0.8, 1.3, 1.05);
    }
    if (snap.voice_stable !== undefined) {
      vmState.voiceStable = Boolean(snap.voice_stable);
    }
    if (snap.style_sliders && typeof snap.style_sliders === "object") {
      vmState.styleSliders.energy = clampInt(snap.style_sliders.energy ?? 0, -100, 100, 0);
      vmState.styleSliders.tone = clampInt(snap.style_sliders.tone ?? 0, -100, 100, 0);
    }
    if (snap.style_enabled !== undefined) {
      vmState.styleEnabled = Boolean(snap.style_enabled);
    }
    syncAllInputsFromState();
    updateSrefOutputAndInspect();
  }

  function buildStyleDraftFromSliders() {
    const e = clampInt(vmState.styleSliders.energy, -100, 100, 0);
    const t = clampInt(vmState.styleSliders.tone, -100, 100, 0);
    const parts = [];
    if (e <= -60) parts.push("感情を抑えた淡々とした話し方");
    else if (e <= -20) parts.push("落ち着いた控えめな話し方");
    else if (e >= 60) parts.push("明るく元気で感情豊かな話し方");
    else if (e >= 20) parts.push("少し明るく表情のある話し方");

    if (t <= -60) parts.push("柔らかく穏やかで安心感のあるトーン");
    else if (t <= -20) parts.push("優しい語り口");
    else if (t >= 60) parts.push("はきはきと明瞭で芯のある発音");
    else if (t >= 20) parts.push("丁寧で聞き取りやすい発音");

    if (parts.length === 0) return "";
    return `${parts.join("。")}。`;
  }

  function getEffectiveStyleCaption() {
    if (!vmState.styleEnabled) return null;
    const trimmed = ($("vmStyleCaptionInput")?.value || "").trim();
    return trimmed ? trimmed : null;
  }

  function syncStyleUi() {
    const cb = $("vmStyleEnable");
    const badge = $("vmStyleStateBadge");
    const wrap = $("vmStyleControlsWrap");
    const energyEl = $("vmStyleEnergySlider");
    const toneEl = $("vmStyleToneSlider");
    const textEl = $("vmStyleCaptionInput");
    const clearBtn = $("btnVmClearStyle");
    const noteEl = $("vmStyleDraftNote");

    const enabled = Boolean(vmState.styleEnabled);
    if (cb) cb.checked = enabled;
    if (wrap) wrap.classList.toggle("is-disabled", !enabled);
    [energyEl, toneEl, textEl, clearBtn].forEach((el) => {
      if (el) el.disabled = !enabled;
    });
    if (badge) {
      badge.textContent = enabled ? "ON（試聴・保存に反映）" : "OFF（声質のみ）";
      badge.classList.toggle("vm-style-on", enabled);
    }
    if (energyEl) energyEl.value = String(vmState.styleSliders.energy);
    if ($("vmStyleEnergyVal")) $("vmStyleEnergyVal").textContent = formatSigned(vmState.styleSliders.energy);
    if (toneEl) toneEl.value = String(vmState.styleSliders.tone);
    if ($("vmStyleToneVal")) $("vmStyleToneVal").textContent = formatSigned(vmState.styleSliders.tone);
    if (noteEl) {
      const eff = getEffectiveStyleCaption();
      if (!enabled) {
        noteEl.textContent = "OFF のため試聴・ライブラリ保存ともに style_caption は送信されません。";
      } else if (!eff) {
        noteEl.textContent = "空欄のため試聴・ライブラリ保存ともに style_caption は送信されません。";
      } else {
        noteEl.textContent = "試聴生成・ライブラリ登録時に上記の Style Caption を反映します。";
      }
    }
  }

  function formatSigned(n) {
    const v = Math.round(Number(n) || 0);
    return v > 0 ? `+${v}` : String(v);
  }

  function syncAllInputsFromState() {
    if ($("vmBaseSeedInput")) $("vmBaseSeedInput").value = String(vmState.baseSeed);
    AXIS_DEFS.forEach(({ key, sliderId, valId }) => {
      const v = clampInt(vmState.sliders[key], -100, 100, 0);
      vmState.sliders[key] = v;
      const sl = $(sliderId);
      const vl = $(valId);
      if (sl) sl.value = String(v);
      if (vl) vl.textContent = formatSigned(v);
    });
    if ($("vmSliderTemp")) $("vmSliderTemp").value = vmState.temperature.toFixed(2);
    if ($("vmValTemp")) $("vmValTemp").textContent = vmState.temperature.toFixed(2);
    if ($("vmDurationScale")) $("vmDurationScale").value = vmState.durationScale.toFixed(2);
    if ($("vmDurationScaleVal")) $("vmDurationScaleVal").textContent = vmState.durationScale.toFixed(2);
    if ($("vmVoiceStable")) $("vmVoiceStable").checked = Boolean(vmState.voiceStable);
    syncStyleUi();
    syncUndoButton();
  }

  function updateSrefOutputAndInspect() {
    const entries = buildBlendEntries();
    const srefStr = buildAdjustedSref();
    const outEl = $("vmSrefOutput");
    if (outEl) outEl.value = srefStr;

    const wSum = entries.reduce((acc, e) => acc + e.weight, 0);
    const sumHint = $("vmSrefSummaryHint");
    if (sumHint) {
      sumHint.textContent = `構成シード数: ${entries.length} / 64 | 重み合計: ${wSum.toFixed(2)} | 温度: ${vmState.temperature.toFixed(2)}`;
    }

    if (vmState.inspectTimer) clearTimeout(vmState.inspectTimer);
    const seq = ++vmState.inspectSeq;
    vmState.inspectTimer = setTimeout(async () => {
      try {
        const res = await shared().apiJson("/api/sref/inspect", {
          method: "POST",
          body: JSON.stringify({ sref: srefStr, engine: "v5-sref" }),
        });
        if (seq !== vmState.inspectSeq) return;
        vmState.lastInspect = res;
        renderInspectBadges(res);
      } catch {
        if (seq !== vmState.inspectSeq) return;
        const badge = $("vmLatentStatusBadge");
        if (badge) {
          badge.textContent = "||u|| = -";
          badge.className = "pill-tag";
        }
      }
    }, 120);
  }

  function renderInspectBadges(info) {
    const baseBadge = $("vmBaseBandBadge");
    if (baseBadge && info) {
      const f0 = info.base_band_f0_hz ? ` (~${Math.round(info.base_band_f0_hz)}Hz)` : "";
      baseBadge.textContent = `ベース: Band ${info.base_band}${f0}`;
    }
    const statusBadge = $("vmLatentStatusBadge");
    if (statusBadge && info) {
      const statusLabel =
        info.norm_status === "ok"
          ? "適正"
          : info.norm_status === "strong"
          ? "個性強め"
          : "飽和注意";
      const cls =
        info.norm_status === "ok"
          ? "vm-norm-ok"
          : info.norm_status === "strong"
          ? "vm-norm-strong"
          : "vm-norm-high";
      const nearF0 = info.nearest_band_f0_hz ? `~${Math.round(info.nearest_band_f0_hz)}Hz` : "";
      statusBadge.className = `pill-tag ${cls}`;
      statusBadge.textContent = `||u|| = ${Number(info.latent_norm).toFixed(2)} (${statusLabel}) / 推定 Band ${info.nearest_band}${nearF0 ? ` ${nearF0}` : ""}`;
    }
  }

  function getV5SrefLibraryItems() {
    const all = shared()?.getLibraryItems?.() || [];
    return all.filter((it) => it.engine === "v5-sref" && (it.voice_make_state || it.sref || it.source_sref));
  }

  function refreshLibraryDropdown() {
    const sel = $("vmLibrarySelect");
    if (!sel) return;
    const prev = sel.value;
    const items = getV5SrefLibraryItems();
    sel.innerHTML = `<option value="">-- v5-Sref 項目を選択（${items.length}件）--</option>`;
    items.forEach((it) => {
      const opt = document.createElement("option");
      opt.value = it.id;
      const g = it.gender === "male" ? "男" : it.gender === "female" ? "女" : "他";
      const vmsTag = it.voice_make_state ? " [🎛復元可]" : "";
      const refTag = it.saved_as_speaker_embed ? " [Embed]" : "";
      const srefLabel = it.sref || it.source_sref || "";
      opt.textContent = `[${g}] ${it.name}${vmsTag}${refTag} — ${srefLabel}`;
      sel.appendChild(opt);
    });
    if (prev && items.some((x) => x.id === prev)) {
      sel.value = prev;
    }
    renderAnchorConfigRows();
  }

  function extractSingleSeedFromItem(item) {
    const raw = item?.sref || item?.source_sref || "";
    const parsed = parseSrefString(raw);
    if (parsed.entries.length === 0) return null;
    const best = [...parsed.entries].sort((a, b) => b.weight - a.weight)[0];
    return best ? best.seed : null;
  }

  function renderAnchorConfigRows() {
    const container = $("vmAnchorConfigRows");
    if (!container) return;
    const esc = shared().escapeHtml;
    const libItems = getV5SrefLibraryItems().filter((it) => extractSingleSeedFromItem(it) !== null);
    const libOpts = [
      `<option value="">ライブラリから選択...</option>`,
      ...libItems.map((it) => {
        const s = extractSingleSeedFromItem(it);
        return `<option value="${s}">${esc(it.name)} (${s})</option>`;
      }),
    ].join("");

    container.innerHTML = "";
    AXIS_DEFS.forEach(({ key, label }) => {
      const a = vmState.anchors[key] || DEFAULT_ANCHORS[key];
      const row = document.createElement("div");
      row.className = "vm-anchor-row";
      row.innerHTML = `
        <span class="vm-anchor-label">${esc(label)}</span>
        <div class="vm-anchor-field">
          <span class="hint">+seed</span>
          <input type="number" class="vm-anchor-pos" min="0" step="1" value="${a.pos_seed}" />
          <select class="vm-anchor-pos-lib" title="+アンカーをライブラリから選択">${libOpts}</select>
        </div>
        <div class="vm-anchor-field">
          <span class="hint">-seed</span>
          <input type="number" class="vm-anchor-neg" min="0" step="1" value="${a.neg_seed}" />
          <select class="vm-anchor-neg-lib" title="-アンカーをライブラリから選択">${libOpts}</select>
        </div>
        <div class="vm-anchor-gain-wrap">
          <span class="hint">幅</span>
          <input type="number" class="vm-anchor-gain" min="0.05" max="1.00" step="0.01" value="${Number(a.max_gain).toFixed(2)}" />
        </div>
      `;

      const posInp = row.querySelector(".vm-anchor-pos");
      const negInp = row.querySelector(".vm-anchor-neg");
      const gainInp = row.querySelector(".vm-anchor-gain");
      const posLib = row.querySelector(".vm-anchor-pos-lib");
      const negLib = row.querySelector(".vm-anchor-neg-lib");

      posInp.addEventListener("change", () => {
        vmState.anchors[key].pos_seed = Math.max(0, clampInt(posInp.value, 0, Number.MAX_SAFE_INTEGER, DEFAULT_ANCHORS[key].pos_seed));
        posInp.value = String(vmState.anchors[key].pos_seed);
        saveStoredAnchors(vmState.anchors);
        updateSrefOutputAndInspect();
      });
      negInp.addEventListener("change", () => {
        vmState.anchors[key].neg_seed = Math.max(0, clampInt(negInp.value, 0, Number.MAX_SAFE_INTEGER, DEFAULT_ANCHORS[key].neg_seed));
        negInp.value = String(vmState.anchors[key].neg_seed);
        saveStoredAnchors(vmState.anchors);
        updateSrefOutputAndInspect();
      });
      gainInp.addEventListener("change", () => {
        vmState.anchors[key].max_gain = Math.round(clampFloat(gainInp.value, 0.05, 1.0, DEFAULT_ANCHORS[key].max_gain) * 100) / 100;
        gainInp.value = vmState.anchors[key].max_gain.toFixed(2);
        saveStoredAnchors(vmState.anchors);
        updateSrefOutputAndInspect();
      });
      posLib.addEventListener("change", () => {
        if (!posLib.value) return;
        const s = clampInt(posLib.value, 0, Number.MAX_SAFE_INTEGER, 0);
        vmState.anchors[key].pos_seed = s;
        posInp.value = String(s);
        posLib.value = "";
        saveStoredAnchors(vmState.anchors);
        updateSrefOutputAndInspect();
      });
      negLib.addEventListener("change", () => {
        if (!negLib.value) return;
        const s = clampInt(negLib.value, 0, Number.MAX_SAFE_INTEGER, 0);
        vmState.anchors[key].neg_seed = s;
        negInp.value = String(s);
        negLib.value = "";
        saveStoredAnchors(vmState.anchors);
        updateSrefOutputAndInspect();
      });

      container.appendChild(row);
    });
  }

  async function rollBandSeed(bandOrNull) {
    showVmError(null);
    showVmInfo(null);
    try {
      const res = await shared().apiJson("/api/sref/pick-seed", {
        method: "POST",
        body: JSON.stringify({
          engine: "v5-sref",
          band: bandOrNull,
          temperature: vmState.baseTemperature,
          exclude_seeds: [vmState.baseSeed, ...vmState.excludeSeeds].slice(-40),
        }),
      });
      pushUndoSnapshot();
      vmState.excludeSeeds.push(res.seed);
      if (vmState.excludeSeeds.length > 40) vmState.excludeSeeds.shift();
      vmState.baseSeed = res.seed;
      syncAllInputsFromState();
      updateSrefOutputAndInspect();
      const f0 = res.band_f0_hz ? ` (~${Math.round(res.band_f0_hz)}Hz)` : "";
      showVmInfo(`ベースシードを更新しました: ${res.seed} (Band ${res.band}${f0})`);
    } catch (err) {
      showVmError(`ランダムシード抽選エラー: ${err.message}`);
    }
  }

  function loadFromLibraryItem(item, opts = {}) {
    if (!item) return;
    showVmError(null);
    showVmInfo(null);
    if (opts.switchTab && typeof window.KoeSeedSwitchMainTab === "function") {
      window.KoeSeedSwitchMainTab("voice_make");
    }
    pushUndoSnapshot();

    const vms = item.voice_make_state;
    if (vms && typeof vms === "object") {
      applySnapshot({
        ...vms,
        style_enabled: Boolean(vms.style_enabled && item.style_caption),
      });
      if ($("vmStyleCaptionInput")) {
        $("vmStyleCaptionInput").value = vms.style_enabled && item.style_caption ? item.style_caption : "";
      }
      if (item.gender === "male" || item.gender === "female" || item.gender === "other") {
        if ($("vmSaveGender")) $("vmSaveGender").value = item.gender;
      }
      syncStyleUi();
      showVmInfo(`「${item.name}」のスライダー設定（voice_make_state）を復元しました。`);
    } else {
      const rawSref = item.sref || item.source_sref || "";
      const parsed = parseSrefString(rawSref);
      if (parsed.entries.length === 0) {
        showVmError(`「${item.name}」には読み込める sref 情報がありません。`);
        return;
      }
      const primary = [...parsed.entries].sort((a, b) => b.weight - a.weight)[0];
      vmState.baseSeed = primary.seed;
      vmState.baseTemperature = clampFloat(parsed.temp, 0.2, 1.6, 1.0);
      vmState.temperature = clampFloat(parsed.temp, 0.2, 1.6, 1.0);
      AXIS_DEFS.forEach(({ key }) => {
        vmState.sliders[key] = 0;
      });
      vmState.styleEnabled = false;
      vmState.styleSliders = { energy: 0, tone: 0 };
      if ($("vmStyleCaptionInput")) $("vmStyleCaptionInput").value = "";
      if (item.gender === "male" || item.gender === "female" || item.gender === "other") {
        if ($("vmSaveGender")) $("vmSaveGender").value = item.gender;
      }
      syncAllInputsFromState();
      updateSrefOutputAndInspect();
      showVmInfo(`「${item.name}」のシード (${primary.seed}) をベースに読み込みました（スライダーは 0 にリセット）。`);
    }
  }

  function importSrefStringToBase() {
    showVmError(null);
    showVmInfo(null);
    const raw = ($("vmImportSrefInput")?.value || "").trim();
    const parsed = parseSrefString(raw);
    if (parsed.entries.length === 0) {
      showVmError("有効な sref: 文字列を入力してください（例: sref:12345 または sref:1684505?t=1.25）。");
      return;
    }
    pushUndoSnapshot();
    const primary = [...parsed.entries].sort((a, b) => b.weight - a.weight)[0];
    vmState.baseSeed = primary.seed;
    vmState.baseTemperature = clampFloat(parsed.temp, 0.2, 1.6, 1.0);
    vmState.temperature = clampFloat(parsed.temp, 0.2, 1.6, 1.0);
    syncAllInputsFromState();
    updateSrefOutputAndInspect();
    showVmInfo(`ベースシードを ${primary.seed}（?t=${vmState.temperature.toFixed(2)}）に設定しました。`);
  }

  function collectGenerateParams() {
    const seedRaw = ($("vmParamSeed")?.value || "").trim();
    const parsedSeed = seedRaw === "" ? null : parseInt(seedRaw, 10);
    const params = {
      seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
      num_steps: Math.max(1, clampInt($("vmParamSteps")?.value || "40", 4, 100, 40)),
      duration_scale: clampFloat(vmState.durationScale, 0.5, 2.0, 1.05),
      cfg_scale_text: clampFloat($("vmParamCfgText")?.value || "3.0", 0, 15, 3.0),
      cfg_scale_speaker: clampFloat($("vmParamCfgSpeaker")?.value || "5.0", 0, 15, 5.0),
      cfg_scale_tag: clampFloat($("vmParamCfgTag")?.value || "5.0", 0, 15, 5.0),
    };
    if (getEffectiveStyleCaption() !== null) {
      params.cfg_scale_style = clampFloat($("vmParamCfgStyle")?.value || "5.0", 0, 15, 5.0);
    }
    if (vmState.voiceStable) {
      params.voice_stable = true;
    }
    return params;
  }

  function setBusyUi(busy, message) {
    vmState.isGenerating = Boolean(busy);
    if ($("btnVmGenerate")) $("btnVmGenerate").disabled = busy;
    if ($("btnVmGenerateBase")) $("btnVmGenerateBase").disabled = busy;
    if ($("btnVmSaveLibrary")) $("btnVmSaveLibrary").disabled = busy;
    syncUndoButton();
    const sp = $("vmGenerateSpinner");
    if (sp) {
      if (busy) {
        sp.textContent = message || "推論中...";
        sp.classList.remove("hidden");
      } else {
        sp.classList.add("hidden");
      }
    }
  }

  function renderHistory() {
    const list = $("vmHistoryList");
    if (!list) return;
    const esc = shared().escapeHtml;
    if (vmState.history.length === 0) {
      list.innerHTML = `<p class="hint">試聴するとここに履歴が残ります。</p>`;
      return;
    }
    list.innerHTML = "";
    vmState.history.forEach((h) => {
      const row = document.createElement("div");
      row.className = "vm-history-item";
      const kindBadge = h.isBaseCompare
        ? `<span class="tag-badge">比較ベース</span>`
        : `<span class="tag-badge tag-vm">メイク後</span>`;
      row.innerHTML = `
        <div class="vm-history-head">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            ${kindBadge}
            <code class="vm-history-sref">${esc(h.sref)}</code>
          </div>
          <span class="hint">${h.duration_sec}s / 推論 ${h.elapsed_sec}s</span>
        </div>
        <audio controls src="${h.audio_url}" class="audio-player vm-history-audio"></audio>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button type="button" class="btn btn-ghost btn-xs btn-vm-hist-restore">↩ この状態に戻す</button>
          <button type="button" class="btn btn-ghost btn-xs btn-vm-hist-copy">📋 sref コピー</button>
        </div>
      `;
      row.querySelector(".btn-vm-hist-restore").addEventListener("click", () => {
        pushUndoSnapshot();
        applySnapshot(h.snapshot);
        showVmInfo("履歴の状態にスライダーを復元しました。");
      });
      const copyBtn = row.querySelector(".btn-vm-hist-copy");
      copyBtn.addEventListener("click", () => {
        shared().copyTextWithFeedback(h.sref, copyBtn);
      });
      list.appendChild(row);
    });
  }

  async function runVoiceMakeAudition(opts = {}) {
    const baseCompare = Boolean(opts.baseCompare);
    showVmError(null);
    const text = ($("vmTextInput")?.value || "").trim();
    if (!text) {
      showVmError("試聴セリフを入力してください。");
      return null;
    }

    const proceed = await shared().ensureVramReadyBeforeInference();
    if (!proceed) return null;

    const targetSref = baseCompare ? buildBaseOnlySref() : buildAdjustedSref();
    const effectiveStyle = getEffectiveStyleCaption();
    const snapshot = baseCompare
      ? { ...captureSnapshot(), sliders: { gender: 0, pitch: 0, age: 0, thickness: 0, husky: 0, brightness: 0 }, temperature: vmState.baseTemperature }
      : captureSnapshot();

    setBusyUi(true, baseCompare ? "ベース声で比較試聴中..." : "v5-sref で試聴生成中...");
    try {
      const res = await shared().apiJson("/api/generate", {
        method: "POST",
        body: JSON.stringify({
          engine: "v5-sref",
          text,
          voice_caption: null,
          style_caption: effectiveStyle,
          sref: targetSref,
          ref_id: null,
          params: collectGenerateParams(),
        }),
      });
      const enriched = {
        ...res,
        sref: targetSref,
        style_caption: effectiveStyle,
      };
      const rtfx = res.elapsed_sec > 0 ? (res.duration_sec / res.elapsed_sec).toFixed(2) : "-";
      const styleNote = effectiveStyle ? " | Style ON" : " | Style OFF";
      const metaText = `${targetSref}${styleNote} | ${res.duration_sec}s / 推論 ${res.elapsed_sec}s (RTFx ${rtfx}x)`;

      if (baseCompare) {
        vmState.lastBaseGen = enriched;
        $("vmBaseResultBox")?.classList.remove("hidden");
        if ($("vmBaseMeta")) $("vmBaseMeta").textContent = metaText;
        const audioEl = $("vmBaseAudio");
        if (audioEl) {
          audioEl.src = `${res.audio_url}?t=${Date.now()}`;
          audioEl.load();
          audioEl.play().catch(() => {});
        }
      } else {
        vmState.lastAdjustedGen = enriched;
        $("vmAdjustedResultBox")?.classList.remove("hidden");
        if ($("vmAdjustedMeta")) $("vmAdjustedMeta").textContent = metaText;
        if ($("vmAdjustedDownloadLink")) {
          $("vmAdjustedDownloadLink").href = res.audio_url;
          $("vmAdjustedDownloadLink").download = `voicemake_${res.generation_id}.wav`;
        }
        const audioEl = $("vmAdjustedAudio");
        if (audioEl) {
          audioEl.src = `${res.audio_url}?t=${Date.now()}`;
          audioEl.load();
          audioEl.play().catch(() => {});
        }
        if ($("vmSaveName") && !$("vmSaveName").value.trim()) {
          $("vmSaveName").value = `メイク_${vmState.baseSeed}`;
        }
      }

      vmState.history.unshift({
        isBaseCompare: baseCompare,
        sref: targetSref,
        audio_url: res.audio_url,
        duration_sec: res.duration_sec,
        elapsed_sec: res.elapsed_sec,
        snapshot,
      });
      if (vmState.history.length > 8) vmState.history.pop();
      renderHistory();
      shared().refreshStatus();
      return enriched;
    } catch (err) {
      showVmError(`試聴生成エラー: ${err.message}`);
      return null;
    } finally {
      setBusyUi(false);
    }
  }

  async function exportVoiceMakeSafetensors(setAsStudioRef) {
    showVmError(null);
    const srefStr = buildAdjustedSref();
    const statusEl = $("vmExportStatus");
    if (statusEl) statusEl.textContent = "CPU で (32, 768) .speaker.safetensors を生成中（VRAM 0 MB）...";
    try {
      const res = await shared().apiJson("/api/pytorch/sref/export", {
        method: "POST",
        body: JSON.stringify({
          sref: srefStr,
          prior_mode: "p2_gmm_compat",
          filename: ($("vmExportFilename")?.value || "").trim() || null,
          set_as_ref: Boolean(setAsStudioRef),
        }),
      });
      if (setAsStudioRef && res.ref) {
        if (statusEl) statusEl.textContent = `✓ ${res.filename} をスタジオの参照ファイルにセットしました。`;
        await shared().openStudioWithReference(res.ref);
      } else if (res.download_url) {
        const a = document.createElement("a");
        a.href = res.download_url;
        a.download = res.filename || "voicemake.speaker.safetensors";
        document.body.appendChild(a);
        a.click();
        a.remove();
        if (statusEl) statusEl.textContent = `✓ ${res.filename} を保存しました（${res.num_tokens}×${res.speaker_dim} float32 / CPU 実行）。`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `エラー: ${err.message}`;
      showVmError(`.speaker.safetensors 変換エラー: ${err.message}`);
    }
  }

  async function submitVoiceMakeLibrarySave(e) {
    e.preventDefault();
    showVmError(null);
    const name = ($("vmSaveName")?.value || "").trim();
    if (!name) {
      showVmError("声の名前を入力してください。");
      $("vmSaveName")?.focus();
      return;
    }
    const targetSref = buildAdjustedSref();
    const effectiveStyle = getEffectiveStyleCaption();
    const format = document.querySelector('input[name="vmLibrarySaveFormat"]:checked')?.value || "sref";
    const saveAsEmbed = format === "speaker_embed";
    const feedback = $("vmSaveFeedback");

    let targetGen = vmState.lastAdjustedGen;
    const matchesCurrent =
      targetGen &&
      targetGen.generation_id &&
      targetGen.sref === targetSref &&
      (targetGen.style_caption || null) === effectiveStyle;

    if (!matchesCurrent) {
      if (feedback) feedback.textContent = "現在の設定で試聴WAVを生成しています...";
      targetGen = await runVoiceMakeAudition({ baseCompare: false });
      if (!targetGen) {
        if (feedback) feedback.textContent = "キャンセルまたはエラーで中断しました。";
        return;
      }
    }

    if (feedback) feedback.textContent = saveAsEmbed ? ".speaker.safetensors へ変換して保存中..." : "ライブラリへ保存中...";
    if ($("btnVmSaveLibrary")) $("btnVmSaveLibrary").disabled = true;

    try {
      const stateToSave = {
        ...captureSnapshot(),
        style_enabled: effectiveStyle !== null,
      };
      const payload = {
        generation_id: targetGen.generation_id,
        name,
        gender: $("vmSaveGender")?.value || "other",
        favorite: Boolean($("vmSaveFavorite")?.checked),
        memo: ($("vmSaveMemo")?.value || "").trim(),
        save_as_speaker_embed: saveAsEmbed,
        embed_prior_mode: "p2_gmm_compat",
        clear_style_caption: effectiveStyle === null,
        voice_make_state: stateToSave,
      };
      const res = await shared().apiJson("/api/library", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      await shared().loadLibrary();
      refreshLibraryDropdown();
      const modeText = saveAsEmbed ? ".speaker.safetensors Embed" : "sref:";
      if (feedback) feedback.textContent = `保存完了（${modeText}）: ${res.item.wav_file}`;
      showVmInfo(`声ライブラリへ登録しました: 「${res.item.name}」（${modeText} / スライダー状態保存済）`);
    } catch (err) {
      if (feedback) feedback.textContent = `保存エラー: ${err.message}`;
      showVmError(`ライブラリ登録エラー: ${err.message}`);
    } finally {
      if ($("btnVmSaveLibrary")) $("btnVmSaveLibrary").disabled = false;
    }
  }

  function wireVoiceMakeEvents() {
    $("vmBaseSeedInput")?.addEventListener("change", () => {
      const next = Math.max(0, clampInt($("vmBaseSeedInput").value, 0, Number.MAX_SAFE_INTEGER, vmState.baseSeed));
      if (next !== vmState.baseSeed) {
        pushUndoSnapshot();
        vmState.baseSeed = next;
      }
      $("vmBaseSeedInput").value = String(vmState.baseSeed);
      updateSrefOutputAndInspect();
    });

    $("btnVmBaseUndo")?.addEventListener("click", () => {
      if (vmState.undoStack.length === 0 || vmState.isGenerating) return;
      const prev = vmState.undoStack.pop();
      applySnapshot(prev);
      showVmInfo("直前の状態へ戻しました。");
    });

    $("btnVmRollBand0")?.addEventListener("click", () => rollBandSeed(0));
    $("btnVmRollBand1")?.addEventListener("click", () => rollBandSeed(1));
    $("btnVmRollBand2")?.addEventListener("click", () => rollBandSeed(2));
    $("btnVmRollBand3")?.addEventListener("click", () => rollBandSeed(3));
    $("btnVmRollBandAll")?.addEventListener("click", () => rollBandSeed(null));

    $("btnVmLoadLibrary")?.addEventListener("click", () => {
      const id = $("vmLibrarySelect")?.value || "";
      if (!id) return;
      const item = (shared()?.getLibraryItems?.() || []).find((x) => x.id === id);
      if (item) loadFromLibraryItem(item);
    });

    $("btnVmImportSref")?.addEventListener("click", importSrefStringToBase);
    $("vmImportSrefInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        importSrefStringToBase();
      }
    });

    AXIS_DEFS.forEach(({ key, sliderId, valId, resetId }) => {
      const sl = $(sliderId);
      const vl = $(valId);
      const rb = $(resetId);
      if (sl) {
        sl.addEventListener("input", () => {
          const v = clampInt(sl.value, -100, 100, 0);
          vmState.sliders[key] = v;
          if (vl) vl.textContent = formatSigned(v);
          updateSrefOutputAndInspect();
        });
      }
      if (rb) {
        rb.addEventListener("click", () => {
          vmState.sliders[key] = 0;
          if (sl) sl.value = "0";
          if (vl) vl.textContent = "0";
          updateSrefOutputAndInspect();
        });
      }
    });

    $("vmSliderTemp")?.addEventListener("input", () => {
      vmState.temperature = clampFloat($("vmSliderTemp").value, 0.4, 1.5, 1.0);
      if ($("vmValTemp")) $("vmValTemp").textContent = vmState.temperature.toFixed(2);
      updateSrefOutputAndInspect();
    });
    $("btnVmResetTemp")?.addEventListener("click", () => {
      vmState.temperature = 1.0;
      if ($("vmSliderTemp")) $("vmSliderTemp").value = "1.00";
      if ($("vmValTemp")) $("vmValTemp").textContent = "1.00";
      updateSrefOutputAndInspect();
    });

    $("btnVmResetSliders")?.addEventListener("click", () => {
      pushUndoSnapshot();
      AXIS_DEFS.forEach(({ key }) => {
        vmState.sliders[key] = 0;
      });
      vmState.temperature = 1.0;
      syncAllInputsFromState();
      updateSrefOutputAndInspect();
    });

    $("btnVmResetAnchors")?.addEventListener("click", () => {
      vmState.anchors = cloneAnchors(DEFAULT_ANCHORS);
      saveStoredAnchors(vmState.anchors);
      renderAnchorConfigRows();
      updateSrefOutputAndInspect();
      showVmInfo("アンカーシードを初期プリセットに戻しました。");
    });

    // Style Caption controls (default OFF)
    $("vmStyleEnable")?.addEventListener("change", (e) => {
      vmState.styleEnabled = Boolean(e.target.checked);
      syncStyleUi();
    });
    $("vmStyleEnergySlider")?.addEventListener("input", () => {
      vmState.styleSliders.energy = clampInt($("vmStyleEnergySlider").value, -100, 100, 0);
      if ($("vmStyleEnergyVal")) $("vmStyleEnergyVal").textContent = formatSigned(vmState.styleSliders.energy);
      if ($("vmStyleCaptionInput")) $("vmStyleCaptionInput").value = buildStyleDraftFromSliders();
      syncStyleUi();
    });
    $("vmStyleToneSlider")?.addEventListener("input", () => {
      vmState.styleSliders.tone = clampInt($("vmStyleToneSlider").value, -100, 100, 0);
      if ($("vmStyleToneVal")) $("vmStyleToneVal").textContent = formatSigned(vmState.styleSliders.tone);
      if ($("vmStyleCaptionInput")) $("vmStyleCaptionInput").value = buildStyleDraftFromSliders();
      syncStyleUi();
    });
    $("vmStyleCaptionInput")?.addEventListener("input", () => {
      syncStyleUi();
    });
    $("btnVmClearStyle")?.addEventListener("click", () => {
      vmState.styleSliders = { energy: 0, tone: 0 };
      if ($("vmStyleCaptionInput")) $("vmStyleCaptionInput").value = "";
      syncStyleUi();
    });

    $("vmDurationScale")?.addEventListener("input", () => {
      vmState.durationScale = clampFloat($("vmDurationScale").value, 0.8, 1.3, 1.05);
      if ($("vmDurationScaleVal")) $("vmDurationScaleVal").textContent = vmState.durationScale.toFixed(2);
    });
    $("vmVoiceStable")?.addEventListener("change", (e) => {
      vmState.voiceStable = Boolean(e.target.checked);
    });

    // Audition text presets, v5 tags & copy buttons
    $("btnVmCopyText")?.addEventListener("click", () => {
      shared().copyTextWithFeedback($("vmTextInput")?.value || "", $("btnVmCopyText"));
    });
    document.querySelectorAll(".vm-preset-text-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if ($("vmTextInput")) $("vmTextInput").value = btn.dataset.text || "";
      });
    });
    document.querySelectorAll("#vmInlineTagRow .chip-tag").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ta = $("vmTextInput");
        if (!ta) return;
        const start = ta.selectionStart ?? ta.value.length;
        const end = ta.selectionEnd ?? ta.value.length;
        if (btn.dataset.insert) {
          const ins = btn.dataset.insert;
          ta.value = ta.value.slice(0, start) + ins + ta.value.slice(end);
          ta.focus();
          ta.setSelectionRange(start + ins.length, start + ins.length);
        } else if (btn.dataset.wrap) {
          const [openTag, closeTag] = btn.dataset.wrap.split("|");
          const selectedText = ta.value.slice(start, end) || "ここだけの話";
          const rep = `${openTag}${selectedText}${closeTag}`;
          ta.value = ta.value.slice(0, start) + rep + ta.value.slice(end);
          ta.focus();
        }
      });
    });

    $("btnVmGenerate")?.addEventListener("click", () => runVoiceMakeAudition({ baseCompare: false }));
    $("btnVmGenerateBase")?.addEventListener("click", () => runVoiceMakeAudition({ baseCompare: true }));
    $("btnVmHideBaseResult")?.addEventListener("click", () => {
      $("vmBaseResultBox")?.classList.add("hidden");
    });

    $("btnVmCopySref")?.addEventListener("click", () => {
      shared().copyTextWithFeedback($("vmSrefOutput")?.value || buildAdjustedSref(), $("btnVmCopySref"));
    });
    $("btnVmExportSafetensors")?.addEventListener("click", () => exportVoiceMakeSafetensors(false));
    $("btnVmSetAsStudioRef")?.addEventListener("click", () => exportVoiceMakeSafetensors(true));
    $("vmSaveLibraryForm")?.addEventListener("submit", submitVoiceMakeLibrarySave);

    syncAllInputsFromState();
    renderAnchorConfigRows();
    updateSrefOutputAndInspect();
  }

  async function onTabActivated() {
    if (shared()?.loadAllLibrary) {
      try {
        await shared().loadAllLibrary();
      } catch {
        // ignore
      }
    }
    refreshLibraryDropdown();
    updateSrefOutputAndInspect();
  }

  window.KoeSeedVoiceMake = {
    onTabActivated,
    loadFromLibraryItem,
    buildAdjustedSref,
  };

  document.addEventListener("DOMContentLoaded", wireVoiceMakeEvents);
})();
