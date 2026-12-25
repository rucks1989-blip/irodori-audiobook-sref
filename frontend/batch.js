/* koe-seed Batch Audiobook Tab UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const shared = () => window.KoeSeedShared;

  const GACHA_TEMP_STORAGE_KEY = "koeSeed.batchGachaTemp";
  const GACHA_AUTO_AUD_STORAGE_KEY = "koeSeed.batchGachaAutoAudition";

  function clampGachaTemp(val) {
    const num = parseFloat(val);
    if (!Number.isFinite(num)) return 1.25;
    return Math.round(Math.max(1.0, Math.min(1.45, num)) * 100) / 100;
  }

  function loadInitialGachaTemp() {
    try {
      const saved = localStorage.getItem(GACHA_TEMP_STORAGE_KEY);
      if (saved !== null) return clampGachaTemp(saved);
    } catch {
      // ignore
    }
    return 1.25;
  }

  function loadInitialGachaAutoAudition() {
    try {
      const saved = localStorage.getItem(GACHA_AUTO_AUD_STORAGE_KEY);
      if (saved !== null) return saved !== "false";
    } catch {
      // ignore
    }
    return true;
  }

  const batchState = {
    activeMainTab: "studio", // "studio" | "batch"
    project: null,
    characters: [],
    castMap: {},
    voiceStable: { narration: false, dialogue: false },
    selectedCharIds: new Set(),
    charFilter: "all", // "all" | "unassigned" | "assigned" | "major" | "mob"
    charSearch: "",
    ffmpegAvailable: false,
    recentProjects: [],
    dirtyCast: false,
    saveTimer: null,
    jobStatus: null,
    eventSource: null,
    pollTimer: null,
    auditionResults: {}, // character_id -> { generation_id, audio_url, duration_sec, elapsed_sec, engine, sref, style_caption, ref_kind }
    selectedSampleIdx: {}, // character_id -> selected sample index
    keepContext: null,
    lastKeepGender: null,
    gachaTemperature: loadInitialGachaTemp(),
    gachaAutoAudition: loadInitialGachaAutoAudition(),
    gachaUndoStack: {}, // character_id -> Array<snapshot>
    gachaExcludeSrefs: {}, // character_id -> Array<string>
    gachaMeta: {}, // character_id -> { band, min_distance, temperature, sref }
    auditionBusy: {}, // character_id -> boolean
    bulkAssignBusy: false,
    inheritSources: [],
    inheritPreview: null,
    inheritSourceDir: "",
    inheritSelections: {}, // target_character_id -> selected candidate index
    inheritDecisions: {}, // target_character_id -> "pending" | "approved" | "rejected"
    inheritBusy: false,
  };

  function showBatchError(msg) {
    const el = $("batchErrorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function showBatchInfo(msg) {
    const el = $("batchInfoBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function formatBytes(bytes) {
    const n = Number(bytes || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  const PDD_ENGINES = new Set([
    "v5-pdd4-gpu",
    "v5-pdd4-cpu",
    "v5-pdd2-gpu",
    "v5-pdd2-cpu",
  ]);
  const CPU_ENGINES = new Set(["v5-pdd4-cpu", "v5-pdd2-cpu"]);
  const ALL_ENGINES = new Set([
    "v4.1-sref",
    "v5-sref",
    "v5-pdd4-gpu",
    "v5-pdd4-cpu",
    "v5-pdd2-gpu",
    "v5-pdd2-cpu",
    "v5-small",
    "v5-pytorch",
  ]);

  function isSrefEngine(engine) {
    return engine === "v4.1-sref" || engine === "v5-sref" || engine === "v5-pytorch";
  }

  function isPddEngine(engine) {
    return PDD_ENGINES.has(engine);
  }

  function isCpuEngine(engine) {
    return CPU_ENGINES.has(engine);
  }

  function supportsVoiceCaption(engine) {
    return engine === "v5-small" || engine === "v5-pytorch" || isPddEngine(engine);
  }

  function isSpeechCppEngine(engine) {
    return (engine === "v4.1-sref" || engine === "v5-sref") || isPddEngine(engine);
  }

  function engineLabel(engine) {
    if (engine === "v5-pdd4-gpu") return "v5-pdd4 (GPU)";
    if (engine === "v5-pdd4-cpu") return "v5-pdd4 (CPU)";
    if (engine === "v5-pdd2-gpu") return "v5-pdd2 (GPU)";
    if (engine === "v5-pdd2-cpu") return "v5-pdd2 (CPU)";
    if (engine === "v5-sref") return "v5-Sref";
    if (engine === "v4.1-sref") return "v4.1-Sref";
    if (engine === "v5-small") return "v5-Small";
    if (engine === "v5-pytorch") return "PyTorch (CUDA)";
    return String(engine || "-");
  }

  function voiceGgufCompatible(sourceEngine, targetEngine) {
    if (!sourceEngine || !targetEngine) return false;
    if (sourceEngine === targetEngine) return true;
    if (sourceEngine.startsWith("v5-pdd") && targetEngine.startsWith("v5-pdd")) {
      return sourceEngine.replace(/-(?:gpu|cpu)$/, "") === targetEngine.replace(/-(?:gpu|cpu)$/, "");
    }
    return false;
  }

  function normalizeSrefInput(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return "";
    return /^sref:/i.test(trimmed) ? `sref:${trimmed.slice(5).trim()}` : `sref:${trimmed}`;
  }

  function canKeepSref(cast, aud) {
    if (cast && isSrefEngine(cast.engine) && cast.voice_mode === "sref" && normalizeSrefInput(cast.sref)) {
      return true;
    }
    if (aud && isSrefEngine(aud.engine) && aud.sref && !aud.ref_kind) {
      return true;
    }
    return false;
  }

  function resolveKeepSource(ch, cast, aud) {
    const hasCastSref = Boolean(
      cast && isSrefEngine(cast.engine) && cast.voice_mode === "sref" && normalizeSrefInput(cast.sref)
    );
    let engine = "";
    let sref = "";
    let style_caption = (cast?.style_caption || "").trim() || null;

    if (hasCastSref) {
      engine = cast.engine;
      sref = normalizeSrefInput(cast.sref);
    } else if (aud && isSrefEngine(aud.engine) && aud.sref && !aud.ref_kind) {
      engine = aud.engine;
      sref = normalizeSrefInput(aud.sref);
      style_caption = aud.style_caption || style_caption;
    }

    const matchedAudition =
      aud &&
      aud.generation_id &&
      !aud.ref_kind &&
      aud.engine === engine &&
      normalizeSrefInput(aud.sref) === sref
        ? aud
        : null;

    return { engine, sref, style_caption, matchedAudition };
  }

  function inferDefaultGender(ch, cast) {
    if (cast?.gender === "male" || cast?.gender === "female") return cast.gender;
    if (cast?.gender === "unknown") return "other";
    const text = `${ch?.casting_hint || ""} ${ch?.display_name || ""}`;
    const femaleHints = ["女性", "少女", "お姉さん", "姉", "妹", "母", "おばあさん", "姫", "嬢", "魔女", "女"];
    const maleHints = ["男性", "少年", "青年", "オジサン", "おじさん", "兄", "弟", "父", "おじいさん", "紳士", "男"];
    const hasFemale = femaleHints.some((k) => text.includes(k));
    const hasMale = maleHints.some((k) => text.includes(k));
    if (hasFemale && !hasMale) return "female";
    if (hasMale && !hasFemale) return "male";
    return batchState.lastKeepGender || "other";
  }

  function pickDefaultSampleIndex(samples) {
    if (!Array.isArray(samples) || samples.length === 0) return 0;
    const lengths = samples.map((s) => String(s?.text || "").trim().length);
    if (lengths[0] >= 10 && lengths[0] <= 60) return 0;
    const midIdx = lengths.findIndex((len) => len >= 15 && len <= 45);
    if (midIdx >= 0) return midIdx;
    const okIdx = lengths.findIndex((len) => len >= 10 && len <= 60);
    if (okIdx >= 0) return okIdx;
    let bestIdx = 0;
    let bestDiff = Math.abs(lengths[0] - 30);
    for (let i = 1; i < lengths.length; i++) {
      const diff = Math.abs(lengths[i] - 30);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function collectProjectExistingSrefs(targetEngine, excludeCid = null) {
    const libItems = shared().getLibraryItems();
    const out = [];
    const seen = new Set();
    const pushSref = (raw) => {
      const norm = normalizeSrefInput(raw);
      if (norm && !seen.has(norm)) {
        seen.add(norm);
        out.push(norm);
      }
    };
    Object.entries(batchState.castMap || {}).forEach(([cid, cast]) => {
      if (excludeCid && cid === excludeCid) return;
      if (!cast || cast.engine !== targetEngine) return;
      if (cast.voice_mode === "sref" && cast.sref) {
        pushSref(cast.sref);
      } else if (cast.voice_mode === "library" && cast.library_item_id) {
        const item = libItems.find((x) => x.id === cast.library_item_id);
        const useMode = cast.library_use_mode || "auto";
        if (
          item &&
          item.sref &&
          !item.ref_kind &&
          (useMode === "sref" || (useMode === "auto" && item.engine === targetEngine))
        ) {
          pushSref(item.sref);
        }
      }
    });
    return out;
  }

  function pushExcludeSref(cid, rawSref) {
    const norm = normalizeSrefInput(rawSref);
    if (!norm) return;
    const arr = batchState.gachaExcludeSrefs[cid] || (batchState.gachaExcludeSrefs[cid] = []);
    if (!arr.includes(norm)) {
      arr.push(norm);
      if (arr.length > 40) arr.shift();
    }
  }

  function getGachaTemperature() {
    const el = $("batchSrefGachaTemp");
    const val = clampGachaTemp(el ? el.value : batchState.gachaTemperature);
    batchState.gachaTemperature = val;
    if (el) el.value = val.toFixed(2);
    return val;
  }

  function isCastAssigned(cast) {
    if (!cast) return false;
    if (cast.voice_mode === "library") return Boolean(cast.library_item_id);
    if (cast.voice_mode === "sref") {
      return isSrefEngine(cast.engine) && Boolean((cast.sref || "").trim());
    }
    if (cast.voice_mode === "file") {
      const rp = (cast.ref_path || "").trim();
      if (!rp) return false;
      if ((cast.engine === "v5-small" || cast.engine === "v5-pytorch") && rp.toLowerCase().endsWith(".voice.gguf")) {
        return false;
      }
      return true;
    }
    if (cast.voice_mode === "voice_caption") {
      return supportsVoiceCaption(cast.engine) && Boolean((cast.voice_caption || "").trim());
    }
    return false;
  }

  function switchMainTab(tab) {
    const nextTab = tab === "batch" ? "batch" : tab === "voice_make" ? "voice_make" : "studio";
    batchState.activeMainTab = nextTab;
    const isStudio = nextTab === "studio";
    const isVoiceMake = nextTab === "voice_make";
    const isBatch = nextTab === "batch";
    document.querySelectorAll("#mainModeTabs .main-tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mainTab === nextTab);
    });
    $("studioWorkspace").classList.toggle("hidden", !isStudio);
    $("voiceMakeWorkspace")?.classList.toggle("hidden", !isVoiceMake);
    $("genderTabs").classList.toggle("hidden", !isStudio);
    $("engineSwitch").classList.toggle("hidden", !isStudio);
    $("batchWorkspace").classList.toggle("hidden", !isBatch);

    if (isVoiceMake) {
      window.KoeSeedVoiceMake?.onTabActivated?.();
    } else if (isBatch) {
      loadCapabilities();
      if (shared().getLibraryItems().length === 0) {
        shared().loadAllLibrary().then(() => renderCharacters());
      } else {
        renderCharacters();
      }
      ensureJobEventsConnected();
    }
  }

  window.KoeSeedSwitchMainTab = switchMainTab;

  function resolveSrefSplitMode(srefSettings) {
    const mode = srefSettings?.split_mode;
    if (mode === "off" || mode === "sentence" || mode === "long_110") return mode;
    return srefSettings?.client_sentence_split ? "sentence" : "off";
  }

  function syncSrefPreprocessUi(srefSettings, v5SrefSettings, pddSettings, pytorchSettings) {
    if (srefSettings) {
      $("batchSrefStripBrackets").checked = srefSettings.strip_outer_brackets !== false;
      $("batchSrefAutoCleanRef").checked = srefSettings.auto_clean_ref_wav !== false;
      $("batchSrefSplitMode").value = resolveSrefSplitMode(srefSettings);
      $("batchSrefSentencePause").value = Number(srefSettings.sentence_pause_sec ?? 0.30).toFixed(2);
      $("batchSrefStripPeriod").checked = Boolean(srefSettings.strip_trailing_period);
      $("batchTailGuard").checked = srefSettings.tail_guard_enabled !== false;
      $("batchDefaultDurScale").value = Number(srefSettings.default_duration_scale ?? 1.05).toFixed(2);
    }
    if (v5SrefSettings) {
      $("batchV5AutoSplitMulti").checked = v5SrefSettings.auto_split_multi_sentence !== false;
    }
    if (pddSettings && $("batchPddCodecDecoder")) {
      $("batchPddCodecDecoder").value = pddSettings.codec_decoder || "w384-48k";
    }
    if (pytorchSettings) {
      if ($("batchPytorchModel")) $("batchPytorchModel").value = pytorchSettings.model_id || "v5-small";
      if ($("batchPytorchDecoder")) $("batchPytorchDecoder").value = pytorchSettings.codec_decoder || "fast-24k";
      if ($("batchPytorchPrecision")) $("batchPytorchPrecision").value = pytorchSettings.model_precision || "bf16";
      if ($("batchPytorchSrefPrior")) $("batchPytorchSrefPrior").value = pytorchSettings.sref_prior || "p2_gmm_compat";
      if ($("batchPytorchLowVram")) $("batchPytorchLowVram").checked = Boolean(pytorchSettings.low_vram);
    }
  }

  window.KoeSeedBatchSyncConfig = (cfg) => {
    if (cfg) syncSrefPreprocessUi(cfg.sref, cfg.v5_sref, cfg.v5_pdd4_gpu, cfg.v5_pytorch);
  };

  async function saveBatchPytorchSettings() {
    const patch = {
      v5_pytorch: {
        model_id: $("batchPytorchModel")?.value || "v5-small",
        codec_decoder: $("batchPytorchDecoder")?.value || "fast-24k",
        model_precision: $("batchPytorchPrecision")?.value || "bf16",
        sref_prior: $("batchPytorchSrefPrior")?.value || "p2_gmm_compat",
        low_vram: Boolean($("batchPytorchLowVram")?.checked),
      },
    };
    try {
      const updated = await shared().apiJson("/api/config", {
        method: "PATCH",
        body: JSON.stringify(patch),
      });
      showBatchInfo(`PyTorch (CUDA) 既定設定を保存しました（${updated.v5_pytorch.model_id} / ${updated.v5_pytorch.codec_decoder}）。`);
    } catch (err) {
      showBatchError(`PyTorch 設定の保存エラー: ${err.message}`);
    }
  }

  async function saveBatchPddDecoderSetting() {
    const dec = $("batchPddCodecDecoder")?.value || "w384-48k";
    try {
      await shared().apiJson("/api/config", {
        method: "PATCH",
        body: JSON.stringify({
          v5_pdd4_gpu: { codec_decoder: dec },
          v5_pdd4_cpu: { codec_decoder: dec },
          v5_pdd2_gpu: { codec_decoder: dec },
          v5_pdd2_cpu: { codec_decoder: dec },
        }),
      });
      showBatchInfo(`PDD デコーダー設定を ${dec} に変更しました（次回試聴・生成から即時反映されます）。`);
    } catch (err) {
      showBatchError(`デコーダー設定の保存エラー: ${err.message}`);
    }
  }

  async function saveBatchSrefSettings() {
    const pauseVal = parseFloat($("batchSrefSentencePause").value || "0.30");
    const clampedPause = Number.isFinite(pauseVal) ? Math.max(0, Math.min(2.0, pauseVal)) : 0.30;
    const durVal = parseFloat($("batchDefaultDurScale").value || "1.05");
    const clampedDur = Number.isFinite(durVal)
      ? Math.max(1.0, Math.min(1.15, Number(durVal.toFixed(2))))
      : 1.05;
    $("batchDefaultDurScale").value = clampedDur.toFixed(2);
    const srefSplitMode = $("batchSrefSplitMode").value || "off";
    const guardEnabled = $("batchTailGuard").checked;
    const v5AutoSplit = $("batchV5AutoSplitMulti").checked;
    try {
      await shared().apiJson("/api/config", {
        method: "PATCH",
        body: JSON.stringify({
          sref: {
            strip_outer_brackets: $("batchSrefStripBrackets").checked,
            auto_clean_ref_wav: $("batchSrefAutoCleanRef").checked,
            split_mode: srefSplitMode,
            client_sentence_split: srefSplitMode === "sentence",
            sentence_pause_sec: clampedPause,
            strip_trailing_period: $("batchSrefStripPeriod").checked,
            default_duration_scale: clampedDur,
            tail_guard_enabled: guardEnabled,
          },
          v5_sref: {
            auto_split_multi_sentence: v5AutoSplit,
            default_duration_scale: clampedDur,
            tail_guard_enabled: guardEnabled,
          },
        }),
      });
    } catch (err) {
      showBatchError(`前処理設定の保存エラー: ${err.message}`);
    }
  }

  async function loadCapabilities() {
    try {
      const cap = await shared().apiJson("/api/batch/capabilities");
      batchState.ffmpegAvailable = Boolean(cap.ffmpeg_available);
      batchState.recentProjects = cap.recent_projects || [];
      syncSrefPreprocessUi(cap.sref_settings, cap.v5_sref_settings, cap.pdd_settings, cap.pytorch_settings);
      renderRecentProjects();
      syncFfmpegUi();
    } catch {
      // ignore
    }
  }

  function syncFfmpegUi() {
    const badge = $("batchFfmpegBadge");
    const fmtSel = $("mergeOutputFormat");
    if (batchState.ffmpegAvailable) {
      badge.textContent = "ffmpeg 利用可 (M4A・速度調整対応)";
      fmtSel.querySelectorAll("option").forEach((o) => {
        o.disabled = false;
      });
    } else {
      badge.textContent = "ffmpeg なし (WAV結合のみ)";
      fmtSel.querySelectorAll("option").forEach((o) => {
        if (o.value === "m4a" || o.value === "both") o.disabled = true;
      });
      if (fmtSel.value !== "wav") fmtSel.value = "wav";
    }
  }

  function renderRecentProjects() {
    const sel = $("batchRecentSelect");
    const chips = $("batchRecentChips");
    const items = batchState.recentProjects || [];
    sel.innerHTML = `<option value="">（最近のプロジェクトを選択）</option>`;
    chips.innerHTML = "";

    items.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      sel.appendChild(opt);

      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      const parts = p.split(/[\\/]/).filter(Boolean);
      chip.textContent = parts.slice(-2).join("/") || p;
      chip.title = p;
      chip.addEventListener("click", () => {
        $("batchProjectPathInput").value = p;
        loadProject(p);
      });
      chips.appendChild(chip);
    });
  }

  async function loadProject(dirPath, opts = {}) {
    const promptIfEmpty = opts.promptIfEmpty !== false;
    const target = (dirPath ?? $("batchProjectPathInput").value).trim();
    if (!target) {
      showBatchError("プロジェクトフォルダパスを入力してください。");
      return;
    }
    showBatchError(null);
    showBatchInfo(null);
    $("btnBatchLoadProject").disabled = true;
    try {
      const prevProjectDir = batchState.project?.project_dir || null;
      const data = await shared().apiJson("/api/batch/project/load", {
        method: "POST",
        body: JSON.stringify({ project_dir: target }),
      });
      if (prevProjectDir && prevProjectDir !== data.project_dir) {
        batchState.gachaUndoStack = {};
        batchState.gachaExcludeSrefs = {};
        batchState.gachaMeta = {};
        batchState.selectedSampleIdx = {};
        batchState.auditionResults = {};
      }
      batchState.auditionBusy = {};
      batchState.project = data;
      batchState.characters = data.characters || [];
      batchState.castMap = {};
      batchState.characters.forEach((ch) => {
        batchState.castMap[ch.character_id] = { ...(ch.cast || {}) };
      });
      batchState.voiceStable = {
        narration: Boolean(data.voice_stable?.narration),
        dialogue: Boolean(data.voice_stable?.dialogue),
      };
      if ($("batchVoiceStableNarration")) {
        $("batchVoiceStableNarration").checked = batchState.voiceStable.narration;
      }
      if ($("batchVoiceStableDialogue")) {
        $("batchVoiceStableDialogue").checked = batchState.voiceStable.dialogue;
      }
      batchState.recentProjects = data.recent_projects || batchState.recentProjects;
      batchState.ffmpegAvailable = Boolean(data.ffmpeg_available);
      batchState.dirtyCast = false;
      $("batchProjectPathInput").value = data.project_dir;

      const totalLines = data.stats?.total_lines || 0;
      if (totalLines > 0) {
        const curEnd = parseInt($("batchEndLine").value || "0", 10);
        if (!curEnd || curEnd > totalLines || curEnd === 300) {
          $("batchEndLine").value = Math.min(300, totalLines);
          $("mergeEndLine").value = totalLines;
        }
        $("batchStartLine").max = totalLines;
        $("batchEndLine").max = totalLines;
        $("mergeStartLine").max = totalLines;
        $("mergeEndLine").max = totalLines;
      }

      renderRecentProjects();
      syncFfmpegUi();
      renderProjectSummary();
      renderCharacters();
      renderMergedFiles(data.merged_files || []);
      renderJobErrors(data.errors || []);
      renderJobWarnings(data.warnings || []);
      $("btnBatchRefreshProject").disabled = false;
      $("btnBatchOpenInherit").disabled = false;
      $("batchCastSection").classList.remove("hidden");
      $("batchActionSection").classList.remove("hidden");
      $("batchCastSaveStatus").textContent = data.cast_exists
        ? "koe_seed_cast.json から読込済み"
        : "初期設定（未保存）";

      const assignedChars = batchState.characters.filter((c) =>
        isCastAssigned(batchState.castMap[c.character_id])
      ).length;
      if (promptIfEmpty && assignedChars === 0 && batchState.characters.length > 0) {
        openStartModeModal();
      }
    } catch (err) {
      showBatchError(`プロジェクト読込エラー: ${err.message}`);
    } finally {
      $("btnBatchLoadProject").disabled = false;
    }
  }

  function renderProjectSummary() {
    const p = batchState.project;
    if (!p) return;
    const s = p.stats || {};
    const assignedChars = batchState.characters.filter((c) =>
      isCastAssigned(batchState.castMap[c.character_id])
    ).length;

    $("batchProjectBadge").textContent = p.project_id || "読込済";
    $("batchStatsBar").classList.remove("hidden");
    $("statTotalLines").textContent = `${s.total_lines ?? 0} 行`;
    $("statTotalChars").textContent = `${s.total_characters ?? 0} 人`;
    $("statAssignedChars").textContent = `${assignedChars} / ${s.total_characters ?? 0}`;
    $("statGeneratedLines").textContent = `${s.generated_lines ?? 0} / ${s.total_lines ?? 0} (${s.progress_pct ?? 0}%)`;
    $("statSourceFiles").textContent = s.has_source_files ? `${s.source_file_count} 章` : "なし";
    $("statErrorCount").textContent = `${s.error_count ?? 0} 件`;

    const splitCb = $("mergeSplitBySourceFile");
    const splitLabel = $("mergeSplitBySourceFileLabel");
    if (s.has_source_files) {
      splitCb.disabled = false;
      splitLabel.innerHTML = `章ごと（<code>source_file</code> 単位・${s.source_file_count}章）にファイルを分けて出力する`;
    } else {
      splitCb.checked = false;
      splitCb.disabled = true;
      splitLabel.innerHTML = `章ごと（<code>source_file</code> 単位）にファイルを分けて出力する（source_file 未設定）`;
    }

    const errCount = s.error_count || 0;
    $("batchRetryCount").textContent = errCount;
    $("btnBatchRetryErrors").classList.toggle("hidden", errCount === 0);
  }

  function scheduleSaveCast() {
    if (!batchState.project) return;
    batchState.dirtyCast = true;
    $("batchCastSaveStatus").textContent = "保存待ち...";
    if (batchState.saveTimer) clearTimeout(batchState.saveTimer);
    batchState.saveTimer = setTimeout(() => {
      saveCastNow();
    }, 650);
  }

  async function saveCastNow() {
    if (!batchState.project) return true;
    if (batchState.saveTimer) {
      clearTimeout(batchState.saveTimer);
      batchState.saveTimer = null;
    }
    try {
      const res = await shared().apiJson("/api/batch/project/cast", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          characters: batchState.castMap,
          voice_stable: batchState.voiceStable,
        }),
      });
      if (res.voice_stable) {
        batchState.voiceStable = {
          narration: Boolean(res.voice_stable.narration),
          dialogue: Boolean(res.voice_stable.dialogue),
        };
      }
      batchState.dirtyCast = false;
      $("batchCastSaveStatus").textContent = "koe_seed_cast.json に保存済み ✓";
      if (batchState.project?.stats) {
        batchState.project.stats.assigned_characters = res.assigned_characters;
      }
      const warns = res.ref_wav_warnings || {};
      batchState.characters.forEach((ch) => {
        const w = warns[ch.character_id];
        ch.ref_wav_warning = w ? w.warning : null;
        ch.ref_wav_max_silence_sec = w ? w.max_internal_silence_sec : null;
        const cardEl = $("batchCharacterList")?.querySelector(
          `[data-character-id="${CSS.escape(ch.character_id)}"] .char-ref-warn-slot`
        );
        if (cardEl) {
          if (ch.ref_wav_warning) {
            cardEl.textContent = `⚠ ${ch.ref_wav_warning}`;
            cardEl.classList.remove("hidden");
          } else {
            cardEl.textContent = "";
            cardEl.classList.add("hidden");
          }
        }
      });
      renderProjectSummary();
      return true;
    } catch (err) {
      $("batchCastSaveStatus").textContent = `保存エラー: ${err.message}`;
      showBatchError(`キャスティング保存エラー: ${err.message}`);
      return false;
    }
  }

  function getFilteredCharacters() {
    const q = (batchState.charSearch || "").trim().toLowerCase();
    return batchState.characters.filter((ch) => {
      const cast = batchState.castMap[ch.character_id] || ch.cast;
      const assigned = isCastAssigned(cast);
      const lineCnt = Number(ch.line_count || 0);
      if (batchState.charFilter === "unassigned" && assigned) return false;
      if (batchState.charFilter === "assigned" && !assigned) return false;
      if (batchState.charFilter === "major" && lineCnt <= 5) return false;
      if (batchState.charFilter === "mob" && lineCnt > 5) return false;

      if (q) {
        const hay = [
          ch.display_name,
          ch.character_id,
          ch.casting_hint,
          ...(ch.aliases || []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function libraryItemLabel(item) {
    const g = item.gender === "male" ? "男" : item.gender === "female" ? "女" : "他";
    const memoRaw = String(item.memo || "").trim();
    const memoSuffix =
      memoRaw && memoRaw !== String(item.name || "").trim()
        ? ` (${memoRaw.length > 24 ? `${memoRaw.slice(0, 24)}…` : memoRaw})`
        : "";
    if (item.saved_as_wav_ref) {
      return `[WAV版/${g}/${engineLabel(item.engine)}] ${item.name}${memoSuffix} (${item.duration_sec}s)`;
    }
    if (isSrefEngine(item.engine) && item.sref && !item.ref_kind) {
      return `[Sref/${g}/${item.engine}] ${item.name}${memoSuffix} — ${item.sref}`;
    }
    if (item.ref_kind === "speaker_embed") {
      return `[Embed/${g}/${item.engine}] ${item.name}${memoSuffix} (${item.ref_filename || item.duration_sec + "s"})`;
    }
    if (item.ref_kind === "voice_gguf") {
      return `[Voice/${g}/${item.engine}] ${item.name}${memoSuffix} (${item.ref_filename || item.duration_sec + "s"})`;
    }
    return `[WAV/${g}/${item.engine}] ${item.name}${memoSuffix} (${item.duration_sec}s)`;
  }

  function expectedGenForEngine(engine) {
    if (engine === "v5-small" || engine === "v5-pytorch" || engine === "v5-sref" || isPddEngine(engine)) return "v5";
    if (engine === "v4.1-sref") return "v4.1";
    return null;
  }

  function describeLibraryResolution(cast, libItems) {
    if (cast.voice_mode !== "library" || !cast.library_item_id) return "";
    const item = libItems.find((x) => x.id === cast.library_item_id);
    if (!item) return `ライブラリID不明: ${cast.library_item_id}`;
    const useMode = cast.library_use_mode || "auto";
    if (useMode !== "wav" && item.ref_kind === "speaker_embed" && item.ref_saved_file) {
      if (expectedGenForEngine(item.engine) === expectedGenForEngine(cast.engine)) {
        const suffix = (cast.engine === "v5-small" || cast.engine === "v5-pytorch") ? "（PyTorch直接）" : `（${engineLabel(cast.engine)} 用へ自動変換対応）`;
        return `適用Embed: ${item.ref_filename || item.ref_saved_file}${suffix}`;
      }
      return `適用WAV参照（別世代EmbedのためWAV使用）: ${item.wav_file}`;
    }
    if (
      useMode === "auto" &&
      item.ref_kind === "voice_gguf" &&
      item.ref_saved_file &&
      isSpeechCppEngine(cast.engine) &&
      voiceGgufCompatible(item.engine, cast.engine)
    ) {
      return `適用Voice GGUF: ${item.ref_filename || item.ref_saved_file}`;
    }
    if (isSrefEngine(cast.engine)) {
      const hasSref = Boolean((item.sref || "").trim()) && !item.ref_kind;
      if (useMode === "sref") {
        return item.sref ? `適用Sref: ${item.sref}` : `適用WAV: ${item.wav_file}`;
      }
      if (useMode === "auto" && hasSref) {
        if (item.engine === cast.engine) {
          return `適用Sref: ${item.sref}`;
        }
        return `適用WAV参照（別エンジンSrefのため自動WAV化）: ${item.wav_file}`;
      }
      return `適用WAV参照: ${item.wav_file}`;
    }
    if (cast.library_use_mode === "voice_caption" && supportsVoiceCaption(cast.engine) && item.voice_caption) {
      return `適用Caption: ${item.voice_caption}`;
    }
    return `適用WAV参照: ${item.wav_file}`;
  }

  function updateSelectedCharsSummary() {
    $("batchSelectedCharsSummary").textContent = `選択中: ${batchState.selectedCharIds.size}キャラ`;
  }

  function renderCharacters() {
    const list = $("batchCharacterList");
    if (!batchState.project) {
      list.innerHTML = "";
      return;
    }
    const prevScrollTop = list.scrollTop;
    const filtered = getFilteredCharacters();
    const libItems = shared().getLibraryItems();
    const esc = shared().escapeHtml;
    updateSelectedCharsSummary();

    if (filtered.length === 0) {
      list.innerHTML = `<p class="hint">条件に一致するキャラクターがいません。</p>`;
      return;
    }

    list.innerHTML = "";
    filtered.forEach((ch) => {
      const cid = ch.character_id;
      const cast = batchState.castMap[cid] || (batchState.castMap[cid] = { ...ch.cast });
      const assigned = isCastAssigned(cast);
      const isNarrator = cid === "narrator" || ch.role === "narrator" || (ch.narration_line_count || 0) > 0;
      const card = document.createElement("div");
      card.className = `batch-char-card ${isNarrator ? "is-narrator" : ""} ${assigned ? "is-assigned" : "is-unassigned"}`;
      card.dataset.characterId = cid;

      const aliasesText = (ch.aliases || []).slice(0, 8).join(" / ");
      const narrationBadge =
        ch.narration_line_count > 0
          ? `<span class="tag-badge tag-narration">地の文 ${ch.narration_line_count}行</span>`
          : "";
      const assignedBadge = assigned
        ? `<span class="tag-badge tag-assigned">割当済 (${esc(engineLabel(cast.engine))})</span>`
        : `<span class="tag-badge tag-unassigned">未割当</span>`;

      const isV5 = cast.engine === "v5-small";
      const isPt = cast.engine === "v5-pytorch";
      const isPdd = isPddEngine(cast.engine);
      const allowedModes = isPt
        ? [
            ["unassigned", "未割当"],
            ["library", "声ライブラリから選択"],
            ["sref", "Sref 直接指定 (32×768)"],
            ["file", "ファイルパス (.wav / .safetensors)"],
            ["voice_caption", "Voice Caption 指定"],
          ]
        : isV5
        ? [
            ["unassigned", "未割当"],
            ["library", "声ライブラリから選択"],
            ["file", "ファイルパス (.wav / .safetensors)"],
            ["voice_caption", "Voice Caption 指定"],
          ]
        : isPdd
        ? [
            ["unassigned", "未割当"],
            ["library", "声ライブラリから選択"],
            ["file", "ファイルパス (.wav / .safetensors / .voice.gguf)"],
            ["voice_caption", "Voice Caption 指定"],
          ]
        : [
            ["unassigned", "未割当"],
            ["library", "声ライブラリから選択"],
            ["sref", "Sref 直接指定"],
            ["file", "ファイルパス (.wav / .safetensors / .voice.gguf)"],
          ];
      if (!allowedModes.some(([m]) => m === cast.voice_mode)) {
        cast.voice_mode = "unassigned";
      }

      const modeOptionsHtml = allowedModes
        .map(
          ([val, label]) =>
            `<option value="${val}" ${cast.voice_mode === val ? "selected" : ""}>${label}</option>`
        )
        .join("");

      const isSref = isSrefEngine(cast.engine);
      const isBusy = Boolean(batchState.auditionBusy[cid]);
      const undoCount = (batchState.gachaUndoStack[cid] || []).length;
      const genderVal =
        cast.gender === "male" || cast.gender === "female" || cast.gender === "unknown"
          ? cast.gender
          : "unknown";
      cast.gender = genderVal;

      let voiceInputHtml = "";
      if (cast.voice_mode === "library") {
        const libOptions = [
          `<option value="">-- 声ライブラリを選択 --</option>`,
          ...libItems.map(
            (item) =>
              `<option value="${esc(item.id)}" ${cast.library_item_id === item.id ? "selected" : ""}>${esc(libraryItemLabel(item))}</option>`
          ),
        ].join("");
        const selectedItem = libItems.find((x) => x.id === cast.library_item_id);
        const showSrefToggle = isSref && selectedItem && selectedItem.sref;
        const showEmbedToggle =
          Boolean(selectedItem) &&
          selectedItem.ref_kind === "speaker_embed" &&
          !selectedItem.saved_as_wav_ref &&
          Boolean(selectedItem.ref_saved_file) &&
          expectedGenForEngine(selectedItem.engine) === expectedGenForEngine(cast.engine);
        const resolvedNote = describeLibraryResolution(cast, libItems);
        const embedToggleMode = (cast.library_use_mode || "auto") === "wav" ? "wav" : "auto";
        voiceInputHtml = `
          <div class="batch-lib-wrap">
            <select class="char-lib-select">${libOptions}</select>
            ${
              showSrefToggle
                ? `<select class="char-lib-usemode">
                    <option value="auto" ${(cast.library_use_mode || "auto") === "auto" ? "selected" : ""}>自動（Sref文字列を引き継ぐ）</option>
                    <option value="sref" ${cast.library_use_mode === "sref" ? "selected" : ""}>Sref値を使用</option>
                    <option value="wav" ${cast.library_use_mode === "wav" ? "selected" : ""}>WAVファイル参照として使用</option>
                  </select>`
                : showEmbedToggle
                ? `<select class="char-lib-usemode">
                    <option value="auto" ${embedToggleMode === "auto" ? "selected" : ""}>自動（Embed 原本を使用）</option>
                    <option value="wav" ${embedToggleMode === "wav" ? "selected" : ""}>WAVファイル参照として使用</option>
                  </select>`
                : ""
            }
            ${resolvedNote ? `<div class="batch-field-resolved">${esc(resolvedNote)}</div>` : ""}
            ${
              selectedItem
                ? `<audio controls src="${selectedItem.audio_url}" class="audio-player batch-lib-preview-player"></audio>`
                : ""
            }
          </div>
        `;
      } else if (cast.voice_mode === "sref") {
        voiceInputHtml = `
          <div class="input-with-btn">
            <input type="text" class="char-sref-input" value="${esc(cast.sref || "")}" placeholder="例: sref:12345 または sref:256:0.5,4096:0.5?t=0.9" />
            <button type="button" class="btn btn-secondary btn-xs char-random-sref" ${isBusy ? "disabled" : ""} title="現在の性別設定で🎲性別ガチャ（被り防止）">🎲</button>
          </div>
        `;
      } else if (cast.voice_mode === "file") {
        const ph = (isV5 || isPt)
          ? "例: C:\\voices\\char.wav または .speaker.safetensors"
          : cast.engine === "v5-sref" || isPdd
          ? "例: C:\\voices\\char.wav / .speaker.safetensors / .voice.gguf"
          : "例: C:\\voices\\char.wav（30秒以内） / .speaker.safetensors / .voice.gguf";
        const rawFilePath = (cast.ref_path || "").trim();
        const lowerFilePath = rawFilePath.toLowerCase();
        const fileHint = lowerFilePath.endsWith(".speaker.safetensors")
          ? `<div class="batch-field-resolved">${
              (isV5 || isPt)
                ? `Speaker Embed（${esc(engineLabel(cast.engine))} PyTorch 直接読込）`
                : `Speaker Embed（${esc(engineLabel(cast.engine))} 用 .voice.gguf へ自動変換・キャッシュ対応）`
            }</div>`
          : lowerFilePath.endsWith(".voice.gguf")
          ? `<div class="batch-field-resolved">${
              (isV5 || isPt)
                ? `⚠ ${esc(engineLabel(cast.engine))} は .voice.gguf 非対応です`
                : `Voice GGUF（${esc(engineLabel(cast.engine))} で使用）`
            }</div>`
          : "";
        voiceInputHtml = `
          <div class="input-with-btn">
            <input type="text" class="char-file-input" value="${esc(cast.ref_path || "")}" placeholder="${ph}" />
            <button type="button" class="btn btn-secondary btn-xs char-browse-file" title="参照ファイルを選択">📁 参照</button>
          </div>
          ${fileHint}
        `;
      } else if (cast.voice_mode === "voice_caption") {
        voiceInputHtml = `
          <input type="text" class="char-vc-input" value="${esc(cast.voice_caption || "")}" placeholder="例: 澄んだ声を持つ若い女性の声。" />
        `;
      } else if (isPdd) {
        voiceInputHtml = `<div class="hint pdd-unassigned-guide">⚠ ${esc(engineLabel(cast.engine))} は「声ライブラリ」「ファイルパス (.wav / .speaker.safetensors)」または「Voice Caption」を指定してください（sref を使う場合は先に v5-Sref で試聴 → 「💾 ライブラリに登録（WAV）」）。</div>`;
      } else {
        voiceInputHtml = `<div class="hint">声の指定方法を選択するか、右上のランダムSref一括割当を利用できます。</div>`;
      }

      const samples = ch.sample_lines || [];
      if (!Number.isInteger(batchState.selectedSampleIdx[cid]) || batchState.selectedSampleIdx[cid] >= samples.length) {
        batchState.selectedSampleIdx[cid] = pickDefaultSampleIndex(samples);
      }
      const savedSampleIdx = batchState.selectedSampleIdx[cid];
      const sampleOpts =
        samples.length > 0
          ? samples
              .map(
                (s, i) =>
                  `<option value="${i}" ${i === savedSampleIdx ? "selected" : ""}>[${esc(s.line_id)}] ${esc(s.text.slice(0, 56))}${s.text.length > 56 ? "..." : ""}</option>`
              )
              .join("")
          : `<option value="">（セリフ例なし：任意文でテスト可）</option>`;

      const aud = batchState.auditionResults[cid];
      const keepEnabled = canKeepSref(cast, aud);
      const saveWavEnabled = Boolean(aud && aud.generation_id);
      const gMeta = batchState.gachaMeta[cid];
      const normCastSref = normalizeSrefInput(cast.sref);
      const gModePrefix = gMeta?.mode === "contrast" ? "⚡ 個性派 · " : "";
      const gMetaText =
        gMeta && gMeta.sref && normCastSref === normalizeSrefInput(gMeta.sref)
          ? `${gModePrefix}Band ${gMeta.band}${gMeta.min_distance != null ? ` / 距離 ${gMeta.min_distance}` : ""}`
          : "";
      const audRtfx = aud && aud.elapsed_sec > 0 ? ` · RTFx ${(aud.duration_sec / aud.elapsed_sec).toFixed(1)}x` : "";
      const audDec = aud?.used_params?.codec_decoder ? ` / ${aud.used_params.codec_decoder}` : "";
      const audAudioHtml = aud
        ? `<audio controls src="${aud.audio_url}?t=${Date.now()}" class="audio-player batch-audition-player"></audio>
           <span class="hint">${aud.duration_sec}s / 推論 ${aud.elapsed_sec}s${audRtfx} (${esc(engineLabel(aud.engine))}${esc(audDec)})${gMetaText ? ` · ${esc(gMetaText)}` : ""}</span>`
        : gMetaText
        ? `<span class="hint char-aud-meta">${esc(gMetaText)}</span>`
        : `<span class="hint char-aud-meta"></span>`;

      card.innerHTML = `
        <div class="batch-char-top">
          <div class="batch-char-identity">
            <input type="checkbox" class="batch-char-select-cb" ${batchState.selectedCharIds.has(cid) ? "checked" : ""} title="キャラ別生成の対象に選択" />
            <div>
              <div class="batch-char-title-row">
                <span class="batch-char-name">${esc(ch.display_name)}</span>
                <span class="batch-char-id">(${esc(cid)})</span>
                ${assignedBadge}
                ${narrationBadge}
                <span class="tag-badge">総計 ${ch.actual_line_count}行 / セリフ ${ch.dialogue_line_count}行</span>
                <span class="tag-badge">生成済 ${ch.generated_line_count}/${ch.actual_line_count}</span>
              </div>
              ${ch.casting_hint ? `<div class="batch-char-hint">${esc(ch.casting_hint)}</div>` : ""}
              ${aliasesText ? `<div class="batch-char-hint">別名: ${esc(aliasesText)}</div>` : ""}
              <div class="ref-silence-badge char-ref-warn-slot ${ch.ref_wav_warning ? "" : "hidden"}">${ch.ref_wav_warning ? `⚠ ${esc(ch.ref_wav_warning)}` : ""}</div>
            </div>
          </div>
          <div class="char-gender-toggle" role="group" aria-label="キャラ性別設定">
            <button type="button" class="gender-pill-btn is-male ${genderVal === "male" ? "active" : ""}" data-gender="male" title="男性帯域を優先">男</button>
            <button type="button" class="gender-pill-btn is-female ${genderVal === "female" ? "active" : ""}" data-gender="female" title="女性帯域を優先">女</button>
            <button type="button" class="gender-pill-btn is-unknown ${genderVal === "unknown" ? "active" : ""}" data-gender="unknown" title="全帯域対象">不明</button>
          </div>
        </div>

        <div class="batch-char-controls">
          <div>
            <label class="field-label">エンジン</label>
            <select class="char-engine-select">
              <option value="v4.1-sref" ${cast.engine === "v4.1-sref" ? "selected" : ""}>v4.1-Sref</option>
              <option value="v5-sref" ${cast.engine === "v5-sref" ? "selected" : ""}>v5-Sref</option>
              <option value="v5-pdd4-gpu" ${cast.engine === "v5-pdd4-gpu" ? "selected" : ""}>v5-pdd4 (GPU)</option>
              <option value="v5-pdd4-cpu" ${cast.engine === "v5-pdd4-cpu" ? "selected" : ""}>v5-pdd4 (CPU)</option>
              <option value="v5-pdd2-gpu" ${cast.engine === "v5-pdd2-gpu" ? "selected" : ""}>v5-pdd2 (GPU)</option>
              <option value="v5-pdd2-cpu" ${cast.engine === "v5-pdd2-cpu" ? "selected" : ""}>v5-pdd2 (CPU)</option>
              <option value="v5-small" ${cast.engine === "v5-small" ? "selected" : ""}>v5-Small</option>
              <option value="v5-pytorch" ${cast.engine === "v5-pytorch" ? "selected" : ""}>PyTorch (CUDA)</option>
            </select>
          </div>
          <div>
            <label class="field-label">声の指定方法</label>
            <select class="char-mode-select">${modeOptionsHtml}</select>
          </div>
          <div>
            <label class="field-label">声ソース</label>
            ${voiceInputHtml}
          </div>
          <div>
            <label class="field-label">Style（instructions / 空欄可）</label>
            <input type="text" class="char-style-input" value="${esc(cast.style_caption || "")}" placeholder="例: 落ち着いた優しい語り口" />
          </div>
          <div>
            <label class="field-label" title="結合時に適用（個別WAVは1.0倍のまま）">再生速度(結合時)</label>
            <input type="number" class="char-speed-input" min="0.50" max="2.00" step="0.05" value="${Number(cast.playback_speed ?? 1.0).toFixed(2)}" />
          </div>
        </div>

        <div class="batch-audition-row">
          <select class="batch-audition-select">${sampleOpts}</select>
          <button type="button" class="btn btn-ghost btn-xs char-btn-copy-line" title="選択中の1行試聴セリフをクリップボードにコピー">📋 コピー</button>
          <button type="button" class="btn btn-secondary btn-xs char-btn-gacha" ${!isSref || isBusy ? "disabled" : ""} title="${isSref ? "設定された性別の帯域＆声被り防止で新しいSrefを引く" : "Srefエンジン（v4.1-Sref / v5-Sref）専用です"}">🎲 性別ガチャ</button>
          <button type="button" class="btn btn-secondary btn-xs char-btn-contrast-gacha" ${!isSref || isBusy ? "disabled" : ""} title="${isSref ? "同性バンド内の引き算ブレンドで個性的な声を生成" : "Srefエンジン（v4.1-Sref / v5-Sref）専用です"}">⚡ 個性派ガチャ</button>
          <button type="button" class="btn btn-ghost btn-xs char-btn-undo" ${undoCount === 0 || isBusy ? "disabled" : ""} title="再推論なしで直前の声へ戻す（残り ${undoCount} 件）">↩ 戻る</button>
          <button type="button" class="btn btn-secondary btn-xs char-btn-audition" ${isBusy ? "disabled" : ""}>${isBusy ? "生成中..." : "▶ 1行テスト試聴"}</button>
          <button type="button" class="btn btn-secondary btn-xs char-btn-keep" ${keepEnabled ? "" : "disabled"} title="${keepEnabled ? "現在のSrefをメモ付きで声ライブラリへ保存" : "Sref シードを指定するか、Sref で1行試聴するとキープできます"}">📌 キープ</button>
          <button type="button" class="btn btn-secondary btn-xs char-btn-save-wav" ${saveWavEnabled && !isBusy ? "" : "disabled"} title="${saveWavEnabled ? "直前の試聴WAVを全エンジン共通の参照WAVとして声ライブラリに登録" : "先に1行テスト試聴またはガチャでWAVを生成してください"}">💾 ライブラリに登録（WAV）</button>
          <div class="char-aud-player-wrap" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            ${audAudioHtml}
          </div>
        </div>
      `;

      // Wire events
      card.querySelector(".batch-char-select-cb").addEventListener("change", (e) => {
        if (e.target.checked) batchState.selectedCharIds.add(cid);
        else batchState.selectedCharIds.delete(cid);
        updateSelectedCharsSummary();
      });

      card.querySelectorAll(".char-gender-toggle .gender-pill-btn").forEach((gBtn) => {
        gBtn.addEventListener("click", () => {
          const nextGender = gBtn.dataset.gender;
          if (!nextGender || cast.gender === nextGender) return;
          cast.gender = nextGender;
          card.querySelectorAll(".char-gender-toggle .gender-pill-btn").forEach((b) => {
            b.classList.toggle("active", b.dataset.gender === nextGender);
          });
          scheduleSaveCast();
        });
      });

      card.querySelector(".char-engine-select").addEventListener("change", (e) => {
        cast.engine = e.target.value;
        if (!isSrefEngine(cast.engine) && cast.voice_mode === "sref") {
          cast.voice_mode = "unassigned";
        } else if (!supportsVoiceCaption(cast.engine) && cast.voice_mode === "voice_caption") {
          cast.voice_mode = "unassigned";
        }
        scheduleSaveCast();
        renderProjectSummary();
        renderCharacters();
      });

      card.querySelector(".char-mode-select").addEventListener("change", (e) => {
        cast.voice_mode = e.target.value;
        scheduleSaveCast();
        renderProjectSummary();
        renderCharacters();
      });

      const libSel = card.querySelector(".char-lib-select");
      if (libSel) {
        libSel.addEventListener("change", (e) => {
          const itemId = e.target.value || null;
          cast.library_item_id = itemId;
          const item = libItems.find((x) => x.id === itemId);
          if (item) {
            if (item.style_caption) {
              cast.style_caption = item.style_caption;
            }
            if (item.ref_kind === "speaker_embed" && !item.saved_as_wav_ref) {
              cast.library_use_mode = "auto";
            } else if (isSrefEngine(cast.engine) && item.engine === cast.engine && item.sref && !item.ref_kind) {
              cast.library_use_mode = "auto";
              cast.sref = item.sref;
            }
          }
          scheduleSaveCast();
          renderProjectSummary();
          renderCharacters();
        });
      }

      const libUseSel = card.querySelector(".char-lib-usemode");
      if (libUseSel) {
        libUseSel.addEventListener("change", (e) => {
          cast.library_use_mode = e.target.value;
          scheduleSaveCast();
          renderCharacters();
        });
      }

      const srefInp = card.querySelector(".char-sref-input");
      if (srefInp) {
        srefInp.addEventListener("input", (e) => {
          cast.sref = e.target.value;
          const keepBtn = card.querySelector(".char-btn-keep");
          if (keepBtn) {
            const ok = canKeepSref(cast, batchState.auditionResults[cid]);
            keepBtn.disabled = !ok;
            keepBtn.title = ok
              ? "現在のSrefをメモ付きで声ライブラリへ保存"
              : "Sref シードを指定するか、Sref で1行試聴するとキープできます";
          }
          scheduleSaveCast();
          renderProjectSummary();
        });
      }

      const randBtn = card.querySelector(".char-random-sref");
      if (randBtn) {
        randBtn.addEventListener("click", async () => {
          await runGenderGacha(ch, cast, card);
        });
      }

      const fileInp = card.querySelector(".char-file-input");
      if (fileInp) {
        fileInp.addEventListener("input", (e) => {
          cast.ref_path = e.target.value;
          scheduleSaveCast();
          renderProjectSummary();
        });
      }

      const fileBrowseBtn = card.querySelector(".char-browse-file");
      if (fileBrowseBtn) {
        fileBrowseBtn.addEventListener("click", async () => {
          showBatchError(null);
          const origText = fileBrowseBtn.textContent;
          fileBrowseBtn.disabled = true;
          fileBrowseBtn.textContent = "選択中...";
          try {
            const res = await shared().apiJson("/api/batch/browse-file", {
              method: "POST",
              body: JSON.stringify({
                initial_path: (cast.ref_path || "").trim() || null,
                project_dir: batchState.project?.project_dir || null,
                engine: cast.engine,
              }),
            });
            if (!res.cancelled && res.path) {
              cast.ref_path = res.path;
              if (fileInp) fileInp.value = res.path;
              scheduleSaveCast();
              renderProjectSummary();
              renderCharacters();
            }
          } catch (err) {
            showBatchError(`ファイル参照エラー: ${err.message}`);
          } finally {
            fileBrowseBtn.disabled = false;
            fileBrowseBtn.textContent = origText;
          }
        });
      }

      const vcInp = card.querySelector(".char-vc-input");
      if (vcInp) {
        vcInp.addEventListener("input", (e) => {
          cast.voice_caption = e.target.value;
          scheduleSaveCast();
          renderProjectSummary();
        });
      }

      card.querySelector(".char-style-input").addEventListener("input", (e) => {
        cast.style_caption = e.target.value;
        scheduleSaveCast();
      });

      card.querySelector(".char-speed-input").addEventListener("change", (e) => {
        let v = parseFloat(e.target.value);
        if (!Number.isFinite(v)) v = 1.0;
        v = Math.max(0.5, Math.min(2.0, v));
        cast.playback_speed = Number(v.toFixed(2));
        e.target.value = cast.playback_speed.toFixed(2);
        scheduleSaveCast();
      });

      card.querySelector(".batch-audition-select").addEventListener("change", (e) => {
        const idx = parseInt(e.target.value || "0", 10);
        batchState.selectedSampleIdx[cid] = Number.isFinite(idx) ? idx : 0;
      });

      const copyLineBtn = card.querySelector(".char-btn-copy-line");
      if (copyLineBtn) {
        copyLineBtn.addEventListener("click", () => {
          const selEl = card.querySelector(".batch-audition-select");
          const selIdx = selEl ? parseInt(selEl.value || "0", 10) : (batchState.selectedSampleIdx[cid] || 0);
          const chosen = samples[selIdx];
          const text = chosen?.text || `こんにちは、${ch.display_name}のテスト音声です。`;
          shared().copyTextWithFeedback(text, copyLineBtn);
        });
      }

      card.querySelector(".char-btn-gacha").addEventListener("click", async () => {
        await runGenderGacha(ch, cast, card, "standard");
      });

      card.querySelector(".char-btn-contrast-gacha").addEventListener("click", async () => {
        await runGenderGacha(ch, cast, card, "contrast");
      });

      card.querySelector(".char-btn-undo").addEventListener("click", () => {
        runUndoGacha(ch, cast);
      });

      card.querySelector(".char-btn-audition").addEventListener("click", async () => {
        await runLineAudition(ch, cast, card);
      });

      card.querySelector(".char-btn-keep").addEventListener("click", () => {
        openKeepModal(ch, cast, card);
      });

      card.querySelector(".char-btn-save-wav").addEventListener("click", () => {
        openSaveWavModal(ch, cast, card);
      });

      list.appendChild(card);
    });
    list.scrollTop = prevScrollTop;
  }

  function updateCardKeepButtonState(cid, card) {
    if (!card) return;
    const keepBtn = card.querySelector(".char-btn-keep");
    if (keepBtn) {
      const ok = canKeepSref(batchState.castMap[cid], batchState.auditionResults[cid]);
      keepBtn.disabled = !ok;
      keepBtn.title = ok
        ? "現在のSrefをメモ付きで声ライブラリへ保存"
        : "Sref シードを指定するか、Sref で1行試聴するとキープできます";
    }
    const saveWavBtn = card.querySelector(".char-btn-save-wav");
    if (saveWavBtn) {
      const aud = batchState.auditionResults[cid];
      const hasWav = Boolean(aud && aud.generation_id);
      const isBusy = Boolean(batchState.auditionBusy[cid]);
      saveWavBtn.disabled = !hasWav || isBusy;
      saveWavBtn.title = hasWav
        ? "直前の試聴WAVを全エンジン共通の参照WAVとして声ライブラリに登録"
        : "先に1行テスト試聴またはガチャでWAVを生成してください";
    }
  }

  function refreshBatchLibraryDropdowns() {
    const list = $("batchCharacterList");
    if (!list) return;
    const libItems = shared().getLibraryItems();
    const esc = shared().escapeHtml;
    const buildOpts = (selectedId) =>
      [
        `<option value="">-- 声ライブラリを選択 --</option>`,
        ...libItems.map(
          (item) =>
            `<option value="${esc(item.id)}" ${selectedId === item.id ? "selected" : ""}>${esc(libraryItemLabel(item))}</option>`
        ),
      ].join("");

    list.querySelectorAll(".batch-char-card").forEach((card) => {
      const cid = card.dataset.characterId;
      const cast = batchState.castMap[cid];
      const sel = card.querySelector(".char-lib-select");
      if (!cast || !sel) return;
      const prevVal = sel.value || cast.library_item_id || "";
      sel.innerHTML = buildOpts(prevVal);
      if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
        sel.value = prevVal;
      }
      const noteEl = card.querySelector(".batch-field-resolved");
      if (noteEl) {
        noteEl.textContent = describeLibraryResolution(cast, libItems);
      }
    });
  }

  function closeKeepModal() {
    $("batchKeepModal").classList.add("hidden");
    batchState.keepContext = null;
  }

  function openKeepModal(ch, cast, card) {
    const aud = batchState.auditionResults[ch.character_id];
    const src = resolveKeepSource(ch, cast, aud);
    if (!src.engine || !src.sref) {
      showBatchError("キープできる Sref 指定が見つかりません。");
      return;
    }

    batchState.keepContext = { mode: "sref", ch, cast, card, src };
    $("batchKeepModalTitle").textContent = "📌 この声をライブラリへキープ";
    $("btnBatchKeepSave").textContent = "📌 ライブラリへキープ";
    if ($("batchKeepAssignWrap")) $("batchKeepAssignWrap").classList.add("hidden");
    if ($("batchKeepAssignToChar")) $("batchKeepAssignToChar").checked = false;
    $("batchKeepTargetBadge").textContent = `${src.engine} | ${src.sref}`;
    $("batchKeepFeedback").textContent = "";
    $("batchKeepName").value = "";
    $("batchKeepMemo").value = "";
    $("batchKeepFavorite").checked = false;

    const defaultGender = inferDefaultGender(ch, cast);
    document.querySelectorAll('input[name="batchKeepGender"]').forEach((rb) => {
      rb.checked = rb.value === defaultGender;
    });

    const audioWrap = $("batchKeepAudioWrap");
    const audioEl = $("batchKeepAudio");
    if (src.matchedAudition) {
      $("batchKeepHint").textContent =
        "直前の1行試聴WAVと一緒に声ライブラリへ保存します（ページ遷移・画面リセットなし）。";
      audioEl.src = `${src.matchedAudition.audio_url}?t=${Date.now()}`;
      audioWrap.classList.remove("hidden");
    } else {
      $("batchKeepHint").textContent =
        "未試聴（または試聴後に Sref 変更）のため、保存時に選択中のセリフで1行試聴WAVを実推論してからライブラリへ登録します。";
      audioEl.removeAttribute("src");
      audioWrap.classList.add("hidden");
    }

    $("batchKeepModal").classList.remove("hidden");
    setTimeout(() => $("batchKeepName").focus(), 20);
  }

  function openSaveWavModal(ch, cast, card) {
    const aud = batchState.auditionResults[ch.character_id];
    if (!aud || !aud.generation_id) {
      showBatchError("登録できる生成済み試聴WAVがありません。先に1行テスト試聴を実行してください。");
      return;
    }

    batchState.keepContext = { mode: "wav_ref", ch, cast, card, aud };
    $("batchKeepModalTitle").textContent = "💾 生成WAVを声ライブラリへ登録";
    $("btnBatchKeepSave").textContent = "💾 ライブラリに登録（WAV）";
    if ($("batchKeepAssignWrap")) $("batchKeepAssignWrap").classList.remove("hidden");
    if ($("batchKeepAssignToChar")) $("batchKeepAssignToChar").checked = false;

    const badgeParts = [engineLabel(aud.engine)];
    if (aud.sref) badgeParts.push(aud.sref);
    if (aud.used_params?.codec_decoder) badgeParts.push(aud.used_params.codec_decoder);
    $("batchKeepTargetBadge").textContent = badgeParts.join(" | ");

    $("batchKeepHint").textContent =
      "直前の試聴WAVを全エンジン共通の参照音声として声ライブラリへ保存します（v5-pdd4 / v5-pdd2 を含む全エンジンで使い回しできます）。";

    const charLabel = ch.display_name || ch.character_id;
    $("batchKeepName").value = aud.sref
      ? `${charLabel}（sref WAV版）`
      : `${charLabel}（${engineLabel(aud.engine)} WAV版）`;

    const memoParts = [`元: ${engineLabel(aud.engine)}`];
    if (aud.sref) memoParts.push(aud.sref);
    if (aud.text) memoParts.push(`「${String(aud.text).slice(0, 28)}」`);
    $("batchKeepMemo").value = memoParts.join(" / ");
    $("batchKeepFavorite").checked = false;
    $("batchKeepFeedback").textContent = "";

    const defaultGender = inferDefaultGender(ch, cast);
    document.querySelectorAll('input[name="batchKeepGender"]').forEach((rb) => {
      rb.checked = rb.value === defaultGender;
    });

    const audioWrap = $("batchKeepAudioWrap");
    const audioEl = $("batchKeepAudio");
    audioEl.src = `${aud.audio_url}?t=${Date.now()}`;
    audioWrap.classList.remove("hidden");

    $("batchKeepModal").classList.remove("hidden");
    setTimeout(() => {
      $("batchKeepName").focus();
      $("batchKeepName").select();
    }, 20);
  }

  function resolveVoiceStableForPreview(ch, chosen) {
    const t = String(chosen?.type || "").trim().toLowerCase();
    const isNarration =
      t === "narration" || (!t && ch?.character_id === "narrator");
    return isNarration
      ? Boolean(batchState.voiceStable?.narration)
      : Boolean(batchState.voiceStable?.dialogue);
  }

  async function generateAuditionForKeep(ch, cast, card, src) {
    const samples = ch.sample_lines || [];
    const selEl = card?.querySelector(".batch-audition-select");
    const selIdx = selEl ? parseInt(selEl.value || "0", 10) : (batchState.selectedSampleIdx[ch.character_id] || 0);
    const chosen = samples[selIdx];
    const text = chosen?.text || `こんにちは、${ch.display_name}のテスト音声です。`;
    const lineId = chosen?.line_id || null;

    const proceed = await shared().ensureVramReadyBeforeInference();
    if (!proceed) return null;

    const effectiveCast = {
      ...cast,
      engine: src.engine,
      voice_mode: "sref",
      sref: src.sref,
      style_caption: src.style_caption || cast.style_caption || "",
    };

    const res = await shared().apiJson("/api/batch/preview-line", {
      method: "POST",
      body: JSON.stringify({
        project_dir: batchState.project.project_dir,
        character_id: ch.character_id,
        cast: effectiveCast,
        text,
        line_id: lineId,
        line_type: chosen?.type || null,
        voice_stable: resolveVoiceStableForPreview(ch, chosen),
      }),
    });
    batchState.auditionResults[ch.character_id] = res;
    if (card) {
      const wrap = card.querySelector(".char-aud-player-wrap");
      if (wrap) {
        wrap.innerHTML = `
          <audio controls src="${res.audio_url}?t=${Date.now()}" class="audio-player batch-audition-player"></audio>
          <span class="hint">${res.duration_sec}s / 推論 ${res.elapsed_sec}s (${shared().escapeHtml(res.engine)})</span>
        `;
      }
      updateCardKeepButtonState(ch.character_id, card);
    }
    return res;
  }

  async function submitKeepModal(e) {
    e.preventDefault();
    const ctx = batchState.keepContext;
    if (!ctx) return;

    const name = $("batchKeepName").value.trim();
    const memo = $("batchKeepMemo").value.trim();
    const gender =
      document.querySelector('input[name="batchKeepGender"]:checked')?.value || "other";
    const favorite = $("batchKeepFavorite").checked;

    if (!name) {
      $("batchKeepFeedback").textContent = "メモ / 表示名を入力してください。";
      $("batchKeepName").focus();
      return;
    }

    const saveBtn = $("btnBatchKeepSave");
    const origText = saveBtn.textContent;
    saveBtn.disabled = true;
    saveBtn.textContent = "保存中...";
    $("batchKeepFeedback").textContent = "";

    try {
      if (ctx.mode === "wav_ref") {
        const assignToChar = Boolean($("batchKeepAssignToChar")?.checked);
        const saved = await shared().apiJson("/api/library", {
          method: "POST",
          body: JSON.stringify({
            generation_id: ctx.aud.generation_id,
            name,
            gender,
            favorite,
            memo,
            save_as_wav_ref: true,
            source_character_id: ctx.ch.character_id,
            source_character_name: ctx.ch.display_name,
          }),
        });
        batchState.lastKeepGender = gender;
        await shared().loadLibrary();
        refreshBatchLibraryDropdowns();
        shared().refreshStatus();

        const savedItem = saved?.item || {};
        if (assignToChar && savedItem.id) {
          const targetCast = batchState.castMap[ctx.ch.character_id];
          if (targetCast) {
            targetCast.voice_mode = "library";
            targetCast.library_item_id = savedItem.id;
            targetCast.library_use_mode = "wav";
            scheduleSaveCast();
            renderProjectSummary();
            renderCharacters();
          }
        }
        const sourceCard = ctx.card;
        closeKeepModal();
        showBatchInfo(
          `声ライブラリへWAV登録しました: 「${savedItem.name || name}」${assignToChar ? `（${ctx.ch.display_name} の参照音声に切替済み）` : " — 全エンジンの「声ライブラリから選択」からすぐ呼び出せます。"}`
        );
        if (sourceCard) {
          const wavBtn = sourceCard.querySelector(".char-btn-save-wav");
          if (wavBtn) {
            wavBtn.classList.add("is-saved");
            wavBtn.textContent = "💾 登録済 ✓";
            setTimeout(() => {
              wavBtn.classList.remove("is-saved");
              wavBtn.textContent = "💾 ライブラリに登録（WAV）";
            }, 2200);
          }
        }
        return;
      }

      let genId = ctx.src.matchedAudition?.generation_id || null;
      if (!genId) {
        $("batchKeepFeedback").textContent = "1行試聴WAVを実推論しています...";
        const audRes = await generateAuditionForKeep(ctx.ch, ctx.cast, ctx.card, ctx.src);
        if (!audRes) {
          saveBtn.disabled = false;
          saveBtn.textContent = origText;
          $("batchKeepFeedback").textContent = "キャンセルされました。";
          return;
        }
        genId = audRes.generation_id;
      }

      const postLibrary = async (targetGenId) =>
        shared().apiJson("/api/library", {
          method: "POST",
          body: JSON.stringify({
            generation_id: targetGenId,
            name,
            gender,
            favorite,
            memo,
          }),
        });

      let saved;
      try {
        saved = await postLibrary(genId);
      } catch (err) {
        if (/not found|見つかりません|404/i.test(String(err.message || ""))) {
          $("batchKeepFeedback").textContent = "一時WAV期限切れのため再推論して保存しています...";
          const audRes = await generateAuditionForKeep(ctx.ch, ctx.cast, ctx.card, ctx.src);
          if (!audRes) {
            saveBtn.disabled = false;
            saveBtn.textContent = origText;
            $("batchKeepFeedback").textContent = "キャンセルされました。";
            return;
          }
          saved = await postLibrary(audRes.generation_id);
        } else {
          throw err;
        }
      }

      batchState.lastKeepGender = gender;
      await shared().loadLibrary();
      refreshBatchLibraryDropdowns();
      shared().refreshStatus();

      const savedItem = saved?.item || {};
      const sourceCard = ctx.card;
      closeKeepModal();
      showBatchInfo(
        `声ライブラリへキープしました: 「${savedItem.name || name}」(${ctx.src.engine} / ${ctx.src.sref}) — 別キャラの「声ライブラリから選択」からすぐ呼び出せます。`
      );
      if (sourceCard) {
        const keepBtn = sourceCard.querySelector(".char-btn-keep");
        if (keepBtn) {
          keepBtn.classList.add("is-saved");
          keepBtn.textContent = "📌 キープ済 ✓";
          setTimeout(() => {
            keepBtn.classList.remove("is-saved");
            keepBtn.textContent = "📌 キープ";
          }, 2200);
        }
      }
    } catch (err) {
      $("batchKeepFeedback").textContent = `保存エラー: ${err.message}`;
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = origText;
    }
  }

  function syncCardBusyButtons(cid, card) {
    if (!card) return;
    const cast = batchState.castMap[cid];
    const isBusy = Boolean(batchState.auditionBusy[cid]);
    const isSref = isSrefEngine(cast?.engine);
    const undoCount = (batchState.gachaUndoStack[cid] || []).length;

    const gachaBtn = card.querySelector(".char-btn-gacha");
    if (gachaBtn) gachaBtn.disabled = !isSref || isBusy;

    const contrastBtn = card.querySelector(".char-btn-contrast-gacha");
    if (contrastBtn) contrastBtn.disabled = !isSref || isBusy;

    const randBtn = card.querySelector(".char-random-sref");
    if (randBtn) randBtn.disabled = isBusy;

    const undoBtn = card.querySelector(".char-btn-undo");
    if (undoBtn) {
      undoBtn.disabled = undoCount === 0 || isBusy;
      undoBtn.title = `再推論なしで直前の声へ戻す（残り ${undoCount} 件）`;
    }

    const audBtn = card.querySelector(".char-btn-audition");
    if (audBtn) {
      audBtn.disabled = isBusy;
      audBtn.textContent = isBusy ? "生成中..." : "▶ 1行テスト試聴";
    }

    const saveWavBtn = card.querySelector(".char-btn-save-wav");
    if (saveWavBtn) {
      const hasWav = Boolean(batchState.auditionResults[cid]?.generation_id);
      saveWavBtn.disabled = !hasWav || isBusy;
    }
  }

  async function runGenderGacha(ch, cast, card, mode = "standard") {
    const cid = ch.character_id;
    if (batchState.auditionBusy[cid]) return;
    showBatchError(null);

    if (!isSrefEngine(cast.engine)) {
      showBatchError(`「${ch.display_name}」のエンジン（${cast.engine}）は Sref ガチャに対応していません。`);
      return;
    }

    const gachaLabel = mode === "contrast" ? "⚡ 個性派ガチャ（引き算ブレンド）" : "🎲 性別ガチャ";
    if (
      (cast.voice_mode === "file" && (cast.ref_path || "").trim()) ||
      (cast.voice_mode === "library" && cast.library_item_id)
    ) {
      const ok = confirm(
        `「${ch.display_name}」は現在 ${cast.voice_mode === "library" ? "声ライブラリ" : "参照ファイル"} が設定されています。\n` +
          `Sref 直接指定へ切り替えて ${gachaLabel} を実行しますか？（↩ 戻る で元に戻せます）`
      );
      if (!ok) return;
    }

    batchState.auditionBusy[cid] = true;
    syncCardBusyButtons(cid, card);

    const prevSnapshot = {
      engine: cast.engine,
      voice_mode: cast.voice_mode,
      sref: cast.sref || "",
      library_item_id: cast.library_item_id || null,
      library_use_mode: cast.library_use_mode || "auto",
      ref_path: cast.ref_path || "",
      gachaMeta: batchState.gachaMeta[cid] ? { ...batchState.gachaMeta[cid] } : null,
      audition: batchState.auditionResults[cid] ? { ...batchState.auditionResults[cid] } : null,
    };
    if (cast.sref) {
      pushExcludeSref(cid, cast.sref);
    }

    let liveCard = card;
    try {
      const temp = getGachaTemperature();
      const res = await shared().apiJson("/api/batch/sref/gacha-one", {
        method: "POST",
        body: JSON.stringify({
          engine: cast.engine,
          gender: cast.gender || "unknown",
          mode,
          temperature: temp,
          existing_srefs: collectProjectExistingSrefs(cast.engine, cid),
          exclude_srefs: batchState.gachaExcludeSrefs[cid] || [],
        }),
      });

      const stack = batchState.gachaUndoStack[cid] || (batchState.gachaUndoStack[cid] = []);
      stack.push(prevSnapshot);
      if (stack.length > 10) stack.shift();

      cast.voice_mode = "sref";
      cast.sref = res.sref;
      pushExcludeSref(cid, res.sref);
      batchState.gachaMeta[cid] = {
        mode: res.mode || mode,
        band: res.band,
        min_distance: res.min_distance,
        temperature: res.temperature,
        sref: res.sref,
      };
      delete batchState.auditionResults[cid];

      scheduleSaveCast();
      renderProjectSummary();
      renderCharacters();

      liveCard =
        $("batchCharacterList")?.querySelector(`[data-character-id="${CSS.escape(cid)}"]`) ||
        card;

      if (batchState.gachaAutoAudition && liveCard) {
        await runLineAudition(ch, cast, liveCard, { skipBusyGuard: true });
      }
    } catch (err) {
      showBatchError(`${gachaLabel}エラー (${ch.display_name}): ${err.message}`);
    } finally {
      batchState.auditionBusy[cid] = false;
      const finalCard =
        $("batchCharacterList")?.querySelector(`[data-character-id="${CSS.escape(cid)}"]`) ||
        liveCard;
      syncCardBusyButtons(cid, finalCard);
    }
  }

  function runUndoGacha(ch, cast) {
    const cid = ch.character_id;
    if (batchState.auditionBusy[cid]) return;
    const stack = batchState.gachaUndoStack[cid];
    if (!stack || stack.length === 0) return;

    const prev = stack.pop();
    if (cast.sref) {
      pushExcludeSref(cid, cast.sref);
    }

    cast.engine = prev.engine;
    cast.voice_mode = prev.voice_mode;
    cast.sref = prev.sref;
    cast.library_item_id = prev.library_item_id;
    cast.library_use_mode = prev.library_use_mode;
    cast.ref_path = prev.ref_path;

    if (prev.gachaMeta) {
      batchState.gachaMeta[cid] = { ...prev.gachaMeta };
    } else {
      delete batchState.gachaMeta[cid];
    }

    if (prev.audition) {
      batchState.auditionResults[cid] = { ...prev.audition };
    } else {
      delete batchState.auditionResults[cid];
    }

    scheduleSaveCast();
    renderProjectSummary();
    renderCharacters();
  }

  async function runLineAudition(ch, cast, card, opts = {}) {
    const cid = ch.character_id;
    if (!opts.skipBusyGuard && batchState.auditionBusy[cid]) return;
    showBatchError(null);
    if (!isCastAssigned(cast)) {
      showBatchError(`「${ch.display_name}」の声が未割当です。声を割り当ててからテスト試聴してください。`);
      return;
    }
    const samples = ch.sample_lines || [];
    const selEl = card.querySelector(".batch-audition-select");
    const selIdx = selEl ? parseInt(selEl.value || "0", 10) : (batchState.selectedSampleIdx[cid] || 0);
    const chosen = samples[selIdx];
    const text = chosen?.text || `こんにちは、${ch.display_name}のテスト音声です。`;
    const lineId = chosen?.line_id || null;

    if (!opts.skipBusyGuard) {
      batchState.auditionBusy[cid] = true;
      syncCardBusyButtons(cid, card);
    }

    const proceed = isCpuEngine(cast.engine) ? true : await shared().ensureVramReadyBeforeInference();
    if (!proceed) {
      if (!opts.skipBusyGuard) {
        batchState.auditionBusy[cid] = false;
        syncCardBusyButtons(cid, card);
      }
      return;
    }

    const libItems = shared().getLibraryItems();
    const usesSpeakerEmbed =
      (cast.voice_mode === "file" && String(cast.ref_path || "").trim().toLowerCase().endsWith(".speaker.safetensors")) ||
      (cast.voice_mode === "library" &&
        (cast.library_use_mode || "auto") !== "wav" &&
        Boolean(libItems.find((x) => x.id === cast.library_item_id && x.ref_kind === "speaker_embed" && x.ref_saved_file)));

    const btn = card.querySelector(".char-btn-audition");
    const wrap = card.querySelector(".char-aud-player-wrap");
    btn.disabled = true;
    btn.textContent = "生成中...";
    wrap.innerHTML = `<span class="spinner-text">${
      usesSpeakerEmbed && cast.engine !== "v5-small" && cast.engine !== "v5-pytorch"
        ? ".speaker.safetensors 変換確認・推論中..."
        : "推論中..."
    }</span>`;

    try {
      const res = await shared().apiJson("/api/batch/preview-line", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          character_id: cid,
          cast,
          text,
          line_id: lineId,
          line_type: chosen?.type || null,
          voice_stable: resolveVoiceStableForPreview(ch, chosen),
        }),
      });
      batchState.auditionResults[cid] = res;
      const up = res.used_params || {};
      const guardNotes = [];
      if (up.voice_stable) {
        guardNotes.push("声質安定ON");
      }
      if (up.long_dialogue_split) {
        guardNotes.push(`長台詞非常分割(${up.sentence_count || 2}分割)`);
      }
      if (Number(up.tail_retry_count || 0) > 0) {
        guardNotes.push(`語尾ガード ${up.tail_retry_count}回再推論`);
      }
      if (up.tail_cut_suspect) {
        guardNotes.push(`⚠ 語尾注意(${up.tail_last_50ms_db}dB)`);
      }
      if (res.ref_kind === "speaker_embed" && typeof up.voice_gguf_cache_hit === "boolean") {
        guardNotes.push(up.voice_gguf_cache_hit ? "Embedキャッシュ" : "Embed新規変換");
      }
      const guardText = guardNotes.length > 0 ? ` [${guardNotes.join(" / ")}]` : "";
      const gMeta = batchState.gachaMeta[cid];
      const normResSref = normalizeSrefInput(res.sref);
      const gModePrefix = gMeta?.mode === "contrast" ? "⚡ 個性派 · " : "";
      const gMetaText =
        gMeta && gMeta.sref && normResSref === normalizeSrefInput(gMeta.sref)
          ? ` · ${gModePrefix}Band ${gMeta.band}${gMeta.min_distance != null ? ` / 距離 ${gMeta.min_distance}` : ""}`
          : "";
      const rtfxStr = res.elapsed_sec > 0 ? ` · RTFx ${(res.duration_sec / res.elapsed_sec).toFixed(1)}x` : "";
      const decStr = up.codec_decoder ? ` / ${up.codec_decoder}` : "";
      wrap.innerHTML = `
        <audio controls autoplay src="${res.audio_url}?t=${Date.now()}" class="audio-player batch-audition-player"></audio>
        <span class="hint">${res.duration_sec}s / 推論 ${res.elapsed_sec}s${rtfxStr} (${shared().escapeHtml(engineLabel(res.engine))}${shared().escapeHtml(decStr)})${shared().escapeHtml(gMetaText)}${shared().escapeHtml(guardText)}</span>
      `;
      updateCardKeepButtonState(cid, card);
      shared().refreshStatus();
    } catch (err) {
      wrap.innerHTML = `<span class="hint" style="color:var(--danger)">失敗: ${shared().escapeHtml(err.message)}</span>`;
      showBatchError(`1行テスト試聴エラー (${ch.display_name}): ${err.message}`);
    } finally {
      if (!opts.skipBusyGuard) {
        batchState.auditionBusy[cid] = false;
      }
      syncCardBusyButtons(cid, card);
    }
  }

  function applyBulkEngineSwitch() {
    if (!batchState.project) return;
    const scope = $("batchBulkEngineScope")?.value || "visible";
    const targetEngine = $("batchBulkEngineTarget")?.value || "v5-sref";
    if (!ALL_ENGINES.has(targetEngine)) return;

    let targets = [];
    if (scope === "visible") {
      targets = getFilteredCharacters();
    } else if (scope === "unassigned") {
      targets = batchState.characters.filter((ch) => !isCastAssigned(batchState.castMap[ch.character_id]));
    } else {
      targets = batchState.characters;
    }

    let changed = 0;
    let srefChanged = 0;
    let srefCleared = 0;
    let embedPreserved = 0;
    let voiceGgufWarnCount = 0;
    targets.forEach((ch) => {
      const cast = batchState.castMap[ch.character_id];
      if (!cast || cast.engine === targetEngine) return;
      if (cast.voice_mode === "sref") {
        if (isSrefEngine(targetEngine)) {
          srefChanged += 1;
        } else {
          cast.voice_mode = "unassigned";
          srefCleared += 1;
        }
      }
      if (cast.voice_mode === "voice_caption" && !supportsVoiceCaption(targetEngine)) {
        cast.voice_mode = "unassigned";
      }
      if (cast.voice_mode === "file") {
        const lowerPath = String(cast.ref_path || "").trim().toLowerCase();
        if (lowerPath.endsWith(".speaker.safetensors")) {
          embedPreserved += 1;
        } else if (lowerPath.endsWith(".voice.gguf")) {
          voiceGgufWarnCount += 1;
        }
      }
      cast.engine = targetEngine;
      changed += 1;
    });

    if (changed === 0) {
      showBatchInfo(`変更対象のキャラクターはありませんでした（すでに ${engineLabel(targetEngine)} です）。`);
      return;
    }
    const notes = [];
    if (srefChanged > 0) {
      notes.push(`（※ sref 指定 ${srefChanged}キャラは同じシードでもエンジン間で別の声になります）`);
    }
    if (srefCleared > 0) {
      notes.push(`（※ sref 指定だった ${srefCleared}キャラは未割当になりました。参照WAV / .speaker.safetensors / Voice Caption を指定してください）`);
    }
    if (embedPreserved > 0) {
      notes.push(`（.speaker.safetensors ${embedPreserved}キャラは ${engineLabel(targetEngine)} 用にそのまま引き継がれました）`);
    }
    if (voiceGgufWarnCount > 0) {
      notes.push(`（⚠ .voice.gguf 指定 ${voiceGgufWarnCount}キャラは別モデル向けファイルだと不一致エラーになるため、元の .speaker.safetensors または .wav の指定を推奨します）`);
    }
    showBatchInfo(`${changed} キャラクターのエンジンを ${engineLabel(targetEngine)} に一括変更しました。${notes.join(" ")}`);
    scheduleSaveCast();
    renderProjectSummary();
    renderCharacters();
  }

  async function assignRandomSrefToUnassigned(maxLinesOnly) {
    if (!batchState.project || batchState.bulkAssignBusy) return;
    showBatchError(null);
    const rawTarget = $("batchRandomSrefEngine")?.value || "v4.1-sref";
    const targetEngine = isSrefEngine(rawTarget) ? rawTarget : "v4.1-sref";
    const targets = [];
    batchState.characters.forEach((ch) => {
      const cid = ch.character_id;
      const cast = batchState.castMap[cid];
      if (isCastAssigned(cast)) return;
      if (maxLinesOnly !== null && Number(ch.line_count || 0) > maxLinesOnly) return;
      targets.push({
        character_id: cid,
        gender: cast?.gender || "unknown",
      });
    });

    if (targets.length === 0) {
      showBatchInfo("対象の未割当キャラクターはありませんでした。");
      return;
    }

    const mobBtn = $("btnBatchAssignRandomMobs");
    const allBtn = $("btnBatchAssignRandomAll");
    batchState.bulkAssignBusy = true;
    if (mobBtn) mobBtn.disabled = true;
    if (allBtn) allBtn.disabled = true;

    try {
      const temp = getGachaTemperature();
      const res = await shared().apiJson("/api/batch/sref/assign-bulk", {
        method: "POST",
        body: JSON.stringify({
          engine: targetEngine,
          temperature: temp,
          existing_srefs: collectProjectExistingSrefs(targetEngine),
          targets,
        }),
      });
      const assignments = res.assignments || {};
      let count = 0;
      Object.entries(assignments).forEach(([cid, info]) => {
        const cast = batchState.castMap[cid];
        if (!cast || isCastAssigned(cast)) return;
        cast.engine = targetEngine;
        cast.voice_mode = "sref";
        cast.sref = info.sref;
        batchState.gachaMeta[cid] = {
          band: info.band,
          min_distance: info.min_distance,
          temperature: info.temperature,
          sref: info.sref,
        };
        count += 1;
      });
      showBatchInfo(
        `${count} キャラクターに ${targetEngine}（性別対応・声被り防止 / ?t=${temp.toFixed(2)}）でランダムSrefを割り当てました（既存の割当済みキャラは保持）。`
      );
      scheduleSaveCast();
      renderProjectSummary();
      renderCharacters();
    } catch (err) {
      showBatchError(`一括ランダムSref割当エラー: ${err.message}`);
    } finally {
      batchState.bulkAssignBusy = false;
      if (mobBtn) mobBtn.disabled = false;
      if (allBtn) allBtn.disabled = false;
    }
  }

  async function startBatchJob(overrideMode = null) {
    if (!batchState.project) return;
    showBatchError(null);
    showBatchInfo(null);

    if (batchState.dirtyCast) {
      const savedOk = await saveCastNow();
      if (!savedOk) return;
    }

    const selectedMode =
      overrideMode ||
      document.querySelector('input[name="batchTargetMode"]:checked')?.value ||
      "all";
    const startLine = parseInt($("batchStartLine").value || "1", 10);
    const endLine = parseInt($("batchEndLine").value || "300", 10);
    const charIds = Array.from(batchState.selectedCharIds);
    const skipExisting = $("batchSkipExisting").checked;
    const overwrite = $("batchOverwriteExisting").checked;

    if (selectedMode === "characters" && charIds.length === 0) {
      showBatchError("キャラ別生成を実行するには、キャスティング一覧で1人以上チェックしてください。");
      return;
    }

    // Warn upfront if unassigned characters exist
    const targetChars =
      selectedMode === "characters"
        ? batchState.characters.filter((c) => batchState.selectedCharIds.has(c.character_id))
        : batchState.characters;
    const assignedTargets = targetChars.filter((c) => isCastAssigned(batchState.castMap[c.character_id]));
    const unassignedTargets = targetChars.filter((c) => !isCastAssigned(batchState.castMap[c.character_id]));

    if (selectedMode !== "retry_errors") {
      if (assignedTargets.length === 0) {
        showBatchError("対象に声が割り当て済みのキャラクターが1人もいません。先に声を割り当ててください。");
        return;
      }
      if (unassignedTargets.length > 0) {
        const previewNames = unassignedTargets
          .slice(0, 5)
          .map((c) => c.display_name)
          .join("、");
        const suffix = unassignedTargets.length > 5 ? ` ほか${unassignedTargets.length - 5}人` : "";
        const scopeLabel = selectedMode === "characters" ? "選択キャラに" : "プロジェクト内に";
        const ok = confirm(
          `${scopeLabel}未割当キャラクターが ${unassignedTargets.length} 人含まれています（${previewNames}${suffix}）。\n` +
            `対象内の未割当キャラ行は自動スキップして、割当済みキャラのみ生成を進めますか？`
        );
        if (!ok) return;
      }
    }

    const usesAnyGpu = assignedTargets.some(
      (c) => !isCpuEngine(batchState.castMap[c.character_id]?.engine)
    );
    const proceed = usesAnyGpu ? await shared().ensureVramReadyBeforeInference() : true;
    if (!proceed) return;

    try {
      const snap = await shared().apiJson("/api/batch/jobs/start", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          mode: selectedMode,
          start_line: startLine,
          end_line: endLine,
          character_ids: charIds,
          skip_existing: skipExisting,
          overwrite,
        }),
      });
      applyJobSnapshot(snap);
      ensureJobEventsConnected();
    } catch (err) {
      showBatchError(`バッチ生成開始エラー: ${err.message}`);
    }
  }

  function applyJobSnapshot(snap) {
    if (!snap) return;
    const prevStatus = batchState.jobStatus?.status;
    batchState.jobStatus = snap;

    const st = snap.status || "idle";
    const statusLabels = {
      idle: "待機中",
      running: "生成中",
      cancelling: "停止待機中",
      completed: "完了",
      cancelled: "停止済み",
      failed: "失敗",
    };
    $("batchJobStatusBadge").textContent = statusLabels[st] || st;

    const isRunning = st === "running" || st === "cancelling";
    $("btnBatchStartJob").disabled = isRunning;
    $("btnBatchCancelJob").classList.toggle("hidden", !isRunning);
    $("btnBatchCancelJob").disabled = st === "cancelling";

    const total = Number(snap.total || 0);
    const done = Number(snap.completed || 0) + Number(snap.error_count || 0);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : st === "completed" ? 100 : 0;
    $("batchProgressBar").style.width = `${pct}%`;
    $("batchProgressCount").textContent = `${done} / ${total} 行 (成功 ${snap.completed || 0} / 失敗 ${snap.error_count || 0})`;
    $("batchProgressElapsed").textContent = `経過: ${Number(snap.elapsed_sec || 0).toFixed(1)}s`;

    if (isRunning && snap.last_message && snap.last_message.includes("変換中")) {
      $("batchProgressDetail").textContent = snap.last_message;
    } else if (isRunning && snap.current_line_id) {
      $("batchProgressDetail").textContent =
        `処理中: [${snap.current_line_id}] ${snap.current_speaker_name || snap.current_speaker_id} (${snap.current_engine}) — ${snap.current_text_preview || ""}`;
    } else {
      $("batchProgressDetail").textContent = snap.last_message || "待機中です。";
    }

    const subParts = [];
    if (snap.skipped_existing) subParts.push(`既存スキップ: ${snap.skipped_existing}行`);
    if (snap.skipped_unassigned) subParts.push(`未割当スキップ: ${snap.skipped_unassigned}行`);
    if (snap.tail_retry_lines) subParts.push(`語尾リトライ: ${snap.tail_retry_lines}行 (${snap.tail_retry_attempts || 0}回)`);
    if (snap.warning_count) subParts.push(`語尾注意: ${snap.warning_count}行`);
    if (snap.engine_timings && typeof snap.engine_timings === "object") {
      Object.entries(snap.engine_timings).forEach(([eid, t]) => {
        if (t && t.count) {
          subParts.push(`${engineLabel(eid)}: ${t.count}行 平均${Number(t.avg_sec_per_line).toFixed(2)}s (RTFx ${Number(t.rtfx).toFixed(1)}x)`);
        }
      });
    }
    $("batchProgressSubStats").textContent = subParts.join(" / ");

    if (Array.isArray(snap.errors) && snap.errors.length > 0) {
      renderJobErrors(snap.errors);
    }
    if (Array.isArray(snap.warnings)) {
      renderJobWarnings(snap.warnings);
    }

    if (
      (prevStatus === "running" || prevStatus === "cancelling") &&
      !isRunning &&
      batchState.project
    ) {
      loadProject(batchState.project.project_dir, { promptIfEmpty: false });
      shared().refreshStatus();
    }
  }

  function renderJobErrors(errors) {
    const box = $("batchErrorDetails");
    const list = $("batchErrorList");
    const esc = shared().escapeHtml;
    if (!errors || errors.length === 0) {
      box.classList.add("hidden");
      list.innerHTML = "";
      return;
    }
    box.classList.remove("hidden");
    list.innerHTML = errors
      .map(
        (e) => `
      <div class="batch-error-item">
        <strong>[${esc(e.line_id)}]</strong> ${esc(e.speaker_name || e.speaker_id)} (${esc(e.engine)})
        <div class="hint">${esc(e.error)}</div>
      </div>`
      )
      .join("");
  }

  function renderJobWarnings(warnings) {
    const box = $("batchWarningDetails");
    const list = $("batchWarningList");
    if (!box || !list) return;
    const esc = shared().escapeHtml;
    if (!warnings || warnings.length === 0) {
      box.classList.add("hidden");
      list.innerHTML = "";
      return;
    }
    box.classList.remove("hidden");
    list.innerHTML = warnings
      .map((w) => {
        const badges = [];
        if (w.tail_last_50ms_db !== undefined && w.tail_last_50ms_db !== null) {
          badges.push(`末尾50ms: ${esc(w.tail_last_50ms_db)}dB (リトライ ${esc(w.tail_retry_count || 0)}回)`);
        }
        if (w.long_dialogue_split) {
          badges.push(`長台詞非常分割 (${esc(w.sentence_count || "-")}分割)`);
        }
        const badgeText = badges.length > 0 ? ` — ${badges.join(" / ")}` : "";
        return `
      <div class="batch-warning-item">
        <strong>[${esc(w.line_id)}]</strong> ${esc(w.speaker_name || w.speaker_id)} (${esc(w.engine)})${badgeText}
        <div class="hint">${esc(w.reason || "")} / ${esc(w.text_preview || "")}</div>
      </div>`;
      })
      .join("");
  }

  function ensureJobEventsConnected() {
    if (batchState.eventSource) return;
    if (typeof EventSource === "undefined") {
      if (!batchState.pollTimer) {
        batchState.pollTimer = setInterval(async () => {
          try {
            const snap = await shared().apiJson("/api/batch/jobs/status");
            applyJobSnapshot(snap);
          } catch {
            // ignore
          }
        }, 1500);
      }
      return;
    }
    const es = new EventSource("/api/batch/jobs/events");
    es.onmessage = (ev) => {
      try {
        const snap = JSON.parse(ev.data);
        applyJobSnapshot(snap);
      } catch {
        // ignore
      }
    };
    es.onerror = () => {
      // EventSource automatically retries; keep snapshot updated if needed
    };
    batchState.eventSource = es;
  }

  function renderMergedFiles(files) {
    const list = $("batchMergedList");
    const esc = shared().escapeHtml;
    if (!files || files.length === 0) {
      list.innerHTML = `<p class="hint">結合済みファイルはまだありません。</p>`;
      return;
    }
    const pdir = batchState.project?.project_dir || "";
    list.innerHTML = "";
    files.forEach((f) => {
      const audioUrl =
        f.audio_url ||
        `/api/batch/merged-file?project_dir=${encodeURIComponent(pdir)}&filename=${encodeURIComponent(f.filename)}`;
      const div = document.createElement("div");
      div.className = "batch-merged-item";
      const metaParts = [formatBytes(f.size_bytes)];
      if (f.duration_sec !== undefined) metaParts.push(`${f.duration_sec}s`);
      if (f.line_count !== undefined) metaParts.push(`${f.line_count}行`);
      if (f.chapter) metaParts.push(f.chapter);
      div.innerHTML = `
        <div class="batch-merged-head">
          <strong>${esc(f.filename)}</strong>
          <span class="hint">${esc(metaParts.join(" / "))}</span>
        </div>
        <audio controls src="${audioUrl}&t=${Date.now()}" class="audio-player"></audio>
        <div class="batch-job-actions">
          <a class="btn btn-secondary btn-xs" href="${audioUrl}&download=1" download>⬇ ダウンロード</a>
          <span class="hint" style="word-break:break-all;">${esc(f.path)}</span>
        </div>
      `;
      list.appendChild(div);
    });
  }

  async function runMerge() {
    if (!batchState.project) return;
    showBatchError(null);
    if (batchState.dirtyCast) {
      const savedOk = await saveCastNow();
      if (!savedOk) return;
    }

    const scope = document.querySelector('input[name="mergeScope"]:checked')?.value || "all";
    const startLine = parseInt($("mergeStartLine").value || "1", 10);
    const endLine = parseInt($("mergeEndLine").value || "300", 10);
    const silenceSec = parseFloat($("mergeSilenceSec").value || "0.35");
    const outputFormat = $("mergeOutputFormat").value || "wav";
    const prefix = $("mergeFilenamePrefix").value.trim() || "merged";
    const splitBySourceFile = $("mergeSplitBySourceFile").checked;

    $("btnBatchMerge").disabled = true;
    $("batchMergeStatus").textContent = "結合処理中...";
    try {
      const res = await shared().apiJson("/api/batch/merge", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          scope,
          start_line: startLine,
          end_line: endLine,
          silence_sec: Number.isFinite(silenceSec) ? silenceSec : 0.35,
          output_format: outputFormat,
          split_by_source_file: splitBySourceFile,
          filename_prefix: prefix,
        }),
      });
      const speedMsg =
        res.speed_adjusted_lines > 0 ? ` / 速度調整適用: ${res.speed_adjusted_lines}行` : "";
      const missMsg =
        res.missing_lines_count > 0 ? ` / 未生成スキップ: ${res.missing_lines_count}行` : "";
      $("batchMergeStatus").textContent = `完了（結合 ${res.merged_lines}行${speedMsg}${missMsg}）`;
      renderMergedFiles(res.files || []);
    } catch (err) {
      $("batchMergeStatus").textContent = "";
      showBatchError(`WAV結合エラー: ${err.message}`);
    } finally {
      $("btnBatchMerge").disabled = false;
    }
  }

  async function browseProjectFolder() {
    showBatchError(null);
    const btn = $("btnBatchBrowseFolder");
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "選択中...";
    try {
      const res = await shared().apiJson("/api/batch/browse-folder", {
        method: "POST",
        body: JSON.stringify({
          initial_dir: $("batchProjectPathInput").value.trim() || null,
        }),
      });
      if (!res.cancelled && res.path) {
        $("batchProjectPathInput").value = res.path;
        await loadProject(res.path);
      }
    } catch (err) {
      showBatchError(`フォルダ参照エラー: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  function openStartModeModal() {
    if (!batchState.project) return;
    const p = batchState.project;
    const totalChars = batchState.characters.length;
    $("batchStartModeMessage").textContent =
      `「${p.project_id || p.project_dir}」（全 ${totalChars} キャラ）を読み込みました。現在、声の割当は 0 件です。既存プロジェクト（前巻・別編など）から名前が似ているキャラの声設定を引き継ぎますか？`;
    $("batchStartModeModal").classList.remove("hidden");
  }

  function closeStartModeModal() {
    $("batchStartModeModal").classList.add("hidden");
  }

  function closeInheritModal() {
    if (batchState.inheritBusy) return;
    $("batchInheritModal").classList.add("hidden");
  }

  function renderInheritSourceDropdown() {
    const sel = $("batchInheritSourceSelect");
    const sources = batchState.inheritSources || [];
    sel.innerHTML = `<option value="">（引き継ぎ元プロジェクトを選択）</option>`;
    sources.forEach((src) => {
      const opt = document.createElement("option");
      opt.value = src.project_dir;
      const castTag = src.cast_exists ? "cast有" : "cast未作成";
      opt.textContent = `${src.folder_name} (${src.project_id}) — 割当済 ${src.assigned_characters}/${src.total_characters}人 [${castTag}]`;
      sel.appendChild(opt);
    });
  }

  function updateInheritFooterCounts() {
    const preview = batchState.inheritPreview;
    const matches = preview?.matches || [];
    let approved = 0;
    let rejected = 0;
    let pending = 0;
    matches.forEach((m) => {
      const d = batchState.inheritDecisions[m.target_character_id] || "pending";
      if (d === "approved") approved += 1;
      else if (d === "rejected") rejected += 1;
      else pending += 1;
    });
    $("batchInheritDecisionStats").textContent =
      `承認: ${approved}件 / 拒否: ${rejected}件 / 未決定: ${pending}件`;
    const applyBtn = $("btnBatchInheritApply");
    applyBtn.textContent = `承認した ${approved} 件を反映`;
    applyBtn.disabled = batchState.inheritBusy || approved === 0;
  }

  function renderInheritMatches() {
    const list = $("batchInheritMatchList");
    const toolbar = $("batchInheritToolbar");
    const summaryEl = $("batchInheritSummary");
    const preview = batchState.inheritPreview;
    const esc = shared().escapeHtml;

    if (!preview) {
      toolbar.classList.add("hidden");
      summaryEl.textContent = "";
      list.innerHTML = `<p class="hint">引き継ぎ元プロジェクトを選択して「🔍 候補を照合」を押してください。</p>`;
      updateInheritFooterCounts();
      return;
    }

    summaryEl.textContent =
      `引き継ぎ元: ${preview.source_project_id}（割当済 ${preview.source_assigned_count}人） → 現在: ${preview.target_project_id}（未割当 ${preview.target_unassigned_count}人） / 候補あり ${preview.matched_count}件`;

    const matches = preview.matches || [];
    if (matches.length === 0) {
      toolbar.classList.add("hidden");
      list.innerHTML = `<p class="hint">名前が一致・類似する未割当キャラクターの候補は見つかりませんでした。</p>`;
      updateInheritFooterCounts();
      return;
    }

    toolbar.classList.remove("hidden");
    const prevScrollTop = list.scrollTop;
    list.innerHTML = "";

    matches.forEach((m) => {
      const tCid = m.target_character_id;
      const cands = m.candidates || [];
      let selIdx = Number(batchState.inheritSelections[tCid] ?? 0);
      if (!Number.isInteger(selIdx) || selIdx < 0 || selIdx >= cands.length) {
        selIdx = 0;
        batchState.inheritSelections[tCid] = 0;
      }
      const cand = cands[selIdx];
      const decision = batchState.inheritDecisions[tCid] || "pending";
      const rowStateClass =
        decision === "approved"
          ? "is-approved"
          : decision === "rejected"
          ? "is-rejected"
          : "";

      const row = document.createElement("div");
      row.className = `inherit-match-row ${rowStateClass}`;
      row.dataset.targetCharacterId = tCid;

      const scorePct = Math.round(Number(cand.score || 0) * 100);
      const matchBadgeClass = `match-badge-${cand.match_type || "fuzzy"}`;
      const vp = cand.voice_preview || {};

      let sourceControlHtml = "";
      if (cands.length > 1) {
        const opts = cands
          .map((c, idx) => {
            const pct = Math.round(Number(c.score || 0) * 100);
            return `<option value="${idx}" ${idx === selIdx ? "selected" : ""}>${esc(c.source_display_name)} (${esc(c.match_label)} ${pct}%)</option>`;
          })
          .join("");
        sourceControlHtml = `<select class="inherit-cand-select" title="候補を切り替え">${opts}</select>`;
      } else {
        sourceControlHtml = `<strong>${esc(cand.source_display_name)}</strong> <span class="batch-char-id">(${esc(cand.source_character_id)})</span>`;
      }

      const warnNotes = [];
      if (vp.file_exists === false) {
        warnNotes.push("⚠ 参照ファイルが元の場所に見つかりません");
      }
      if (vp.library_exists === false) {
        warnNotes.push("⚠ ライブラリ項目が見つかりません");
      }
      const warnHtml =
        warnNotes.length > 0
          ? `<span class="hint" style="color:var(--danger)">${esc(warnNotes.join(" / "))}</span>`
          : "";

      row.innerHTML = `
        <div class="inherit-row-top">
          <div class="inherit-pair">
            <div class="inherit-target-info">
              <strong>${esc(m.target_display_name)}</strong>
              <span class="batch-char-id">(${esc(tCid)})</span>
              <span class="tag-badge">${m.target_line_count}行</span>
            </div>
            <span class="inherit-arrow">⇔</span>
            <div class="inherit-source-info">
              ${sourceControlHtml}
              <span class="tag-badge ${esc(matchBadgeClass)}" title="${esc(cand.match_reason || "")}">${esc(cand.match_label)} ${scorePct}%</span>
            </div>
          </div>
          <div class="inherit-decision-btns">
            <button type="button" class="btn btn-secondary btn-xs btn-inherit-approve ${decision === "approved" ? "active" : ""}">✓ 承認</button>
            <button type="button" class="btn btn-ghost btn-xs btn-inherit-reject ${decision === "rejected" ? "active" : ""}">✕ 拒否</button>
          </div>
        </div>
        <div class="inherit-voice-preview">
          <span class="tag-badge tag-engine">${esc(vp.engine || "-")}</span>
          <span class="tag-badge">${esc(vp.voice_mode_label || vp.voice_mode || "-")}</span>
          <span class="inherit-voice-source">${esc(vp.source_summary || "-")}</span>
          ${warnHtml}
        </div>
      `;

      const candSel = row.querySelector(".inherit-cand-select");
      if (candSel) {
        candSel.addEventListener("change", (e) => {
          const nextIdx = parseInt(e.target.value || "0", 10);
          batchState.inheritSelections[tCid] = Number.isFinite(nextIdx) ? nextIdx : 0;
          batchState.inheritDecisions[tCid] = "pending";
          renderInheritMatches();
        });
      }

      row.querySelector(".btn-inherit-approve").addEventListener("click", () => {
        batchState.inheritDecisions[tCid] =
          batchState.inheritDecisions[tCid] === "approved" ? "pending" : "approved";
        renderInheritMatches();
      });

      row.querySelector(".btn-inherit-reject").addEventListener("click", () => {
        batchState.inheritDecisions[tCid] =
          batchState.inheritDecisions[tCid] === "rejected" ? "pending" : "rejected";
        renderInheritMatches();
      });

      list.appendChild(row);
    });

    list.scrollTop = prevScrollTop;
    updateInheritFooterCounts();
  }

  async function runInheritPreview(sourceDir) {
    if (!batchState.project) return;
    const rawDir = (sourceDir ?? $("batchInheritSourcePath").value).trim();
    if (!rawDir) {
      $("batchInheritFeedback").textContent = "引き継ぎ元プロジェクトフォルダを指定してください。";
      return;
    }
    $("batchInheritFeedback").textContent = "候補を照合中...";
    $("btnBatchInheritPreview").disabled = true;
    try {
      const res = await shared().apiJson("/api/batch/project/inherit-preview", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          source_project_dir: rawDir,
        }),
      });
      batchState.inheritSourceDir = res.source_project_dir;
      $("batchInheritSourcePath").value = res.source_project_dir;
      batchState.inheritPreview = res;
      batchState.inheritSelections = {};
      batchState.inheritDecisions = {};
      (res.matches || []).forEach((m) => {
        batchState.inheritSelections[m.target_character_id] = 0;
        batchState.inheritDecisions[m.target_character_id] = "pending";
      });
      $("batchInheritFeedback").textContent = "";
      renderInheritMatches();
    } catch (err) {
      batchState.inheritPreview = null;
      renderInheritMatches();
      $("batchInheritFeedback").textContent = `照合エラー: ${err.message}`;
    } finally {
      $("btnBatchInheritPreview").disabled = false;
    }
  }

  async function openInheritModal() {
    if (!batchState.project) return;
    if (batchState.dirtyCast) {
      const savedOk = await saveCastNow();
      if (!savedOk) return;
    }
    batchState.inheritPreview = null;
    batchState.inheritSourceDir = "";
    batchState.inheritSelections = {};
    batchState.inheritDecisions = {};
    $("batchInheritSourcePath").value = "";
    $("batchInheritFeedback").textContent = "";
    renderInheritMatches();
    $("batchInheritModal").classList.remove("hidden");

    try {
      const res = await shared().apiJson(
        `/api/batch/project/inherit-sources?exclude_dir=${encodeURIComponent(batchState.project.project_dir)}`
      );
      batchState.inheritSources = res.sources || [];
      renderInheritSourceDropdown();
      const firstAssigned = batchState.inheritSources.find(
        (s) => s.cast_exists && Number(s.assigned_characters || 0) > 0
      );
      if (firstAssigned) {
        $("batchInheritSourceSelect").value = firstAssigned.project_dir;
        $("batchInheritSourcePath").value = firstAssigned.project_dir;
        await runInheritPreview(firstAssigned.project_dir);
      }
    } catch (err) {
      $("batchInheritFeedback").textContent = `履歴取得エラー: ${err.message}`;
    }
  }

  async function browseInheritSourceFolder() {
    const btn = $("btnBatchInheritBrowse");
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "選択中...";
    try {
      const res = await shared().apiJson("/api/batch/browse-folder", {
        method: "POST",
        body: JSON.stringify({
          initial_dir:
            $("batchInheritSourcePath").value.trim() ||
            batchState.project?.project_dir ||
            null,
          title: "引き継ぎ元プロジェクトフォルダを選択（characters.json / lines.json）",
        }),
      });
      if (!res.cancelled && res.path) {
        $("batchInheritSourcePath").value = res.path;
        $("batchInheritSourceSelect").value = "";
        await runInheritPreview(res.path);
      }
    } catch (err) {
      $("batchInheritFeedback").textContent = `フォルダ参照エラー: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  function approveExactMatchesOnly() {
    const matches = batchState.inheritPreview?.matches || [];
    let count = 0;
    matches.forEach((m) => {
      const tCid = m.target_character_id;
      const cands = m.candidates || [];
      const selIdx = Number(batchState.inheritSelections[tCid] ?? 0);
      const cand = cands[selIdx] || cands[0];
      if (cand && cand.match_type === "exact") {
        batchState.inheritDecisions[tCid] = "approved";
        count += 1;
      }
    });
    renderInheritMatches();
    $("batchInheritFeedback").textContent =
      count > 0
        ? `完全一致の ${count} 件を承認しました。`
        : "完全一致の候補はありませんでした。";
  }

  async function applyApprovedInheritances() {
    if (!batchState.project || !batchState.inheritSourceDir || batchState.inheritBusy) return;
    const matches = batchState.inheritPreview?.matches || [];
    const approvals = [];
    matches.forEach((m) => {
      const tCid = m.target_character_id;
      if (batchState.inheritDecisions[tCid] !== "approved") return;
      const cands = m.candidates || [];
      const selIdx = Number(batchState.inheritSelections[tCid] ?? 0);
      const cand = cands[selIdx] || cands[0];
      if (!cand) return;
      approvals.push({
        target_character_id: tCid,
        source_character_id: cand.source_character_id,
      });
    });
    if (approvals.length === 0) return;

    batchState.inheritBusy = true;
    const applyBtn = $("btnBatchInheritApply");
    applyBtn.disabled = true;
    $("batchInheritFeedback").textContent = "引き継ぎ設定を反映・保存中...";

    try {
      const res = await shared().apiJson("/api/batch/project/inherit-apply", {
        method: "POST",
        body: JSON.stringify({
          project_dir: batchState.project.project_dir,
          source_project_dir: batchState.inheritSourceDir,
          approvals,
        }),
      });
      const updatedChars = res.characters || {};
      const warns = res.ref_wav_warnings || {};
      Object.entries(updatedChars).forEach(([cid, entry]) => {
        batchState.castMap[cid] = { ...entry };
      });
      batchState.characters.forEach((ch) => {
        const cid = ch.character_id;
        if (updatedChars[cid]) {
          ch.cast = { ...updatedChars[cid] };
          ch.assigned = isCastAssigned(ch.cast);
        }
        const w = warns[cid];
        ch.ref_wav_warning = w ? w.warning : null;
        ch.ref_wav_max_silence_sec = w ? w.max_internal_silence_sec : null;
      });
      batchState.dirtyCast = false;
      if (batchState.project?.stats) {
        batchState.project.stats.assigned_characters = res.assigned_characters;
      }
      if (res.applied_count > 0) {
        batchState.project.cast_exists = true;
        $("batchCastSaveStatus").textContent = "koe_seed_cast.json に保存済み ✓";
      }
      renderProjectSummary();
      renderCharacters();
      batchState.inheritBusy = false;
      closeInheritModal();
      const skipNote =
        res.skipped_count > 0 ? `（スキップ ${res.skipped_count} 件）` : "";
      showBatchInfo(
        `${res.applied_count} キャラクターの声設定を引き継ぎ、koe_seed_cast.json へ保存しました${skipNote}。`
      );
    } catch (err) {
      $("batchInheritFeedback").textContent = `反映エラー: ${err.message}`;
    } finally {
      batchState.inheritBusy = false;
      updateInheritFooterCounts();
    }
  }

  function wireBatchEvents() {
    document.querySelectorAll("#mainModeTabs .main-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchMainTab(btn.dataset.mainTab));
    });

    $("btnBatchBrowseFolder").addEventListener("click", browseProjectFolder);
    $("btnBatchLoadProject").addEventListener("click", () => loadProject());
    $("batchProjectPathInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        loadProject();
      }
    });
    $("btnBatchRefreshProject").addEventListener("click", () => {
      if (batchState.project) loadProject(batchState.project.project_dir, { promptIfEmpty: false });
    });
    $("btnBatchOpenInherit").addEventListener("click", openInheritModal);
    $("btnCloseStartMode").addEventListener("click", closeStartModeModal);
    $("btnStartModeNew").addEventListener("click", closeStartModeModal);
    $("btnStartModeInherit").addEventListener("click", () => {
      closeStartModeModal();
      openInheritModal();
    });
    $("batchStartModeModal").addEventListener("click", (e) => {
      if (e.target === $("batchStartModeModal")) closeStartModeModal();
    });

    $("btnCloseBatchInherit").addEventListener("click", closeInheritModal);
    $("btnBatchInheritCancel").addEventListener("click", closeInheritModal);
    $("batchInheritModal").addEventListener("click", (e) => {
      if (e.target === $("batchInheritModal")) closeInheritModal();
    });
    $("batchInheritSourceSelect").addEventListener("change", (e) => {
      if (e.target.value) {
        $("batchInheritSourcePath").value = e.target.value;
        runInheritPreview(e.target.value);
      }
    });
    $("batchInheritSourcePath").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runInheritPreview();
      }
    });
    $("btnBatchInheritBrowse").addEventListener("click", browseInheritSourceFolder);
    $("btnBatchInheritPreview").addEventListener("click", () => runInheritPreview());
    $("btnBatchInheritApproveExact").addEventListener("click", approveExactMatchesOnly);
    $("btnBatchInheritApply").addEventListener("click", applyApprovedInheritances);
    $("batchRecentSelect").addEventListener("change", (e) => {
      if (e.target.value) {
        $("batchProjectPathInput").value = e.target.value;
        loadProject(e.target.value);
      }
    });

    $("batchCharSearchInput").addEventListener("input", (e) => {
      batchState.charSearch = e.target.value;
      renderCharacters();
    });

    document.querySelectorAll("#batchCharFilterTabs .subtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        batchState.charFilter = btn.dataset.charFilter || "all";
        document.querySelectorAll("#batchCharFilterTabs .subtab").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        renderCharacters();
      });
    });

    $("btnBatchSelectVisibleChars").addEventListener("click", () => {
      getFilteredCharacters().forEach((ch) => batchState.selectedCharIds.add(ch.character_id));
      renderCharacters();
    });
    $("btnBatchClearSelectedChars").addEventListener("click", () => {
      batchState.selectedCharIds.clear();
      renderCharacters();
    });

    const tempInp = $("batchSrefGachaTemp");
    if (tempInp) {
      tempInp.value = batchState.gachaTemperature.toFixed(2);
      tempInp.addEventListener("change", () => {
        const val = getGachaTemperature();
        try {
          localStorage.setItem(GACHA_TEMP_STORAGE_KEY, val.toFixed(2));
        } catch {
          // ignore
        }
      });
    }
    const autoAudCb = $("batchGachaAutoAudition");
    if (autoAudCb) {
      autoAudCb.checked = batchState.gachaAutoAudition;
      autoAudCb.addEventListener("change", (e) => {
        batchState.gachaAutoAudition = Boolean(e.target.checked);
        try {
          localStorage.setItem(GACHA_AUTO_AUD_STORAGE_KEY, String(batchState.gachaAutoAudition));
        } catch {
          // ignore
        }
      });
    }

    $("btnBatchApplyBulkEngine").addEventListener("click", applyBulkEngineSwitch);
    $("btnBatchAssignRandomMobs").addEventListener("click", () => assignRandomSrefToUnassigned(5));
    $("btnBatchAssignRandomAll").addEventListener("click", () => assignRandomSrefToUnassigned(null));
    $("btnBatchSaveCast").addEventListener("click", () => saveCastNow());

    [
      "batchSrefStripBrackets",
      "batchSrefAutoCleanRef",
      "batchSrefSplitMode",
      "batchSrefSentencePause",
      "batchSrefStripPeriod",
      "batchV5AutoSplitMulti",
      "batchTailGuard",
      "batchDefaultDurScale",
    ].forEach((id) => {
      $(id).addEventListener("change", saveBatchSrefSettings);
    });

    if ($("batchPddCodecDecoder")) {
      $("batchPddCodecDecoder").addEventListener("change", saveBatchPddDecoderSetting);
    }
    [
      "batchPytorchModel",
      "batchPytorchDecoder",
      "batchPytorchPrecision",
      "batchPytorchSrefPrior",
      "batchPytorchLowVram",
    ].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", saveBatchPytorchSettings);
    });

    document.querySelectorAll('input[name="batchTargetMode"]').forEach((rb) => {
      rb.addEventListener("change", () => {
        const cur = document.querySelector('input[name="batchTargetMode"]:checked')?.value;
        $("batchRangeInputs").classList.toggle("hidden", cur !== "range");
      });
    });

    if ($("batchVoiceStableNarration")) {
      $("batchVoiceStableNarration").addEventListener("change", (e) => {
        batchState.voiceStable.narration = Boolean(e.target.checked);
        scheduleSaveCast();
      });
    }
    if ($("batchVoiceStableDialogue")) {
      $("batchVoiceStableDialogue").addEventListener("change", (e) => {
        batchState.voiceStable.dialogue = Boolean(e.target.checked);
        scheduleSaveCast();
      });
    }

    $("batchSkipExisting").addEventListener("change", (e) => {
      if (e.target.checked) $("batchOverwriteExisting").checked = false;
    });
    $("batchOverwriteExisting").addEventListener("change", (e) => {
      if (e.target.checked) $("batchSkipExisting").checked = false;
    });

    $("btnBatchStartJob").addEventListener("click", () => startBatchJob(null));
    $("btnBatchRetryErrors").addEventListener("click", () => startBatchJob("retry_errors"));
    $("btnBatchCancelJob").addEventListener("click", async () => {
      const snap = await shared().apiJson("/api/batch/jobs/cancel", { method: "POST" });
      applyJobSnapshot(snap);
    });

    document.querySelectorAll('input[name="mergeScope"]').forEach((rb) => {
      rb.addEventListener("change", () => {
        const cur = document.querySelector('input[name="mergeScope"]:checked')?.value;
        $("mergeRangeInputs").classList.toggle("hidden", cur !== "range");
      });
    });
    $("btnBatchMerge").addEventListener("click", runMerge);

    $("btnCloseBatchKeep").addEventListener("click", closeKeepModal);
    $("btnBatchKeepCancel").addEventListener("click", closeKeepModal);
    $("batchKeepModal").addEventListener("click", (e) => {
      if (e.target === $("batchKeepModal")) closeKeepModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (!$("batchKeepModal").classList.contains("hidden")) {
        closeKeepModal();
      } else if (!$("batchInheritModal").classList.contains("hidden")) {
        closeInheritModal();
      } else if (!$("batchStartModeModal").classList.contains("hidden")) {
        closeStartModeModal();
      }
    });
    $("batchKeepForm").addEventListener("submit", submitKeepModal);
  }

  document.addEventListener("DOMContentLoaded", wireBatchEvents);
})();
