/* koe-seed frontend application */
(function () {
  "use strict";

  const SREF_V4_MAX_WAV_SECONDS = 30.0;
  const SREF_V5_MAX_WAV_SECONDS = 120.0;
  const SREF_MAX_WAV_BYTES = 25 * 1024 * 1024;
  const PDD_ENGINES = new Set([
    "v5-pdd4-gpu",
    "v5-pdd4-cpu",
    "v5-pdd2-gpu",
    "v5-pdd2-cpu",
  ]);
  const CPU_ENGINES = new Set(["v5-pdd4-cpu", "v5-pdd2-cpu"]);
  const ALL_ENGINES = new Set([
    "v5-small",
    "v5-pytorch",
    "v4.1-sref",
    "v5-sref",
    "v5-pdd4-gpu",
    "v5-pdd4-cpu",
    "v5-pdd2-gpu",
    "v5-pdd2-cpu",
  ]);
  const PYTORCH_MODEL_META = {
    "v5-small": { label: "v5-Small (RF / 可変Step)", defaultSteps: 40, supportsVoiceCaption: true, supportsSteps: true, supportsCfg: true },
    "v5-small-mf": { label: "v5-Small-MF (MeanFlow / 4step既定)", defaultSteps: 4, supportsVoiceCaption: false, supportsSteps: true, supportsCfg: false },
    "v5-pdd-4step": { label: "PDD-4step (高速・固定4step)", defaultSteps: 4, supportsVoiceCaption: true, supportsSteps: false, supportsCfg: false },
    "v5-pdd-2step": { label: "PDD-2step (超高速・固定2step)", defaultSteps: 2, supportsVoiceCaption: true, supportsSteps: false, supportsCfg: false },
  };

  function isPytorchSelectorEngine(engine) {
    return engine === "v5-pytorch";
  }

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

  function supportsV5Tags(engine) {
    return engine === "v5-small" || engine === "v5-pytorch" || engine === "v5-sref" || isPddEngine(engine);
  }

  function configKeyForEngine(engine) {
    if (engine === "v5-small") return "v5";
    if (engine === "v5-pytorch") return "v5_pytorch";
    if (engine === "v4.1-sref") return "sref";
    if (engine === "v5-sref") return "v5_sref";
    if (engine === "v5-pdd4-gpu") return "v5_pdd4_gpu";
    if (engine === "v5-pdd4-cpu") return "v5_pdd4_cpu";
    if (engine === "v5-pdd2-gpu") return "v5_pdd2_gpu";
    if (engine === "v5-pdd2-cpu") return "v5_pdd2_cpu";
    return null;
  }

  function engineBadgeLabel(engine) {
    if (engine === "v5-small") return "v5-Small (PyTorch BF16)";
    if (engine === "v5-pytorch") {
      const m = $("pytorchModelSelect")?.value || state.pytorchModel || "v5-small";
      const d = $("pytorchDecoderSelect")?.value || state.pytorchDecoder || "fast-24k";
      const p = ($("pytorchPrecisionSelect")?.value || state.pytorchPrecision || "bf16").toUpperCase();
      return `PyTorch (${m} / ${d} / ${p})`;
    }
    if (engine === "v5-sref") return "v5-Sref (speech.cpp)";
    if (engine === "v5-pdd4-gpu") return "v5-pdd4 (GPU / Vulkan 4step)";
    if (engine === "v5-pdd4-cpu") return "v5-pdd4 (CPU 4step / VRAM 0)";
    if (engine === "v5-pdd2-gpu") return "v5-pdd2 (GPU / Vulkan 2step)";
    if (engine === "v5-pdd2-cpu") return "v5-pdd2 (CPU 2step / VRAM 0)";
    return "v4.1-Sref (speech.cpp)";
  }

  const state = {
    genderTab: "male", // "male" | "female" | "all" | "favorite"
    lastSpeechGender: "male", // "male" | "female"
    engine: "v5-small",
    voiceInputMode: "standard", // "standard" | "sref_direct" | "ref_file"
    pytorchModel: "v5-small",
    pytorchDecoder: "fast-24k",
    pytorchPrecision: "bf16",
    pytorchLowVram: false,
    pytorchSrefPrior: "p2_gmm_compat",
    pytorchAssets: null,
    pytorchDlTimer: null,
    refFile: null,
    refCacheReady: null,
    isGenerating: false,
    srefMode: "single", // "single" | "blend" | "gacha"
    config: null,
    monitoredProcessesDraft: [],
    currentGen: null,
    gachaAbort: null,
    blendRows: [
      { seed: 256, weight: 0.5 },
      { seed: 4096, weight: 0.5 },
    ],
    libraryItems: [],
    allLibraryItems: [],
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Helpers ----------
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!resp.ok) {
      const msg = data.detail || data.message || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function showError(msg) {
    const el = $("engineErrorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function randomIntSeed() {
    return Math.floor(Math.random() * 1000000) + 1;
  }

  function fallbackTextareaCopy(raw) {
    let ta = null;
    const prevActive = document.activeElement;
    try {
      ta = document.createElement("textarea");
      ta.value = raw;
      ta.setAttribute("aria-hidden", "true");
      ta.tabIndex = -1;
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "0";
      ta.style.width = "2px";
      ta.style.height = "2px";
      ta.style.padding = "0";
      ta.style.border = "0";
      ta.style.opacity = "0";
      ta.style.pointerEvents = "none";
      ta.style.fontSize = "16px";
      document.body.appendChild(ta);
      ta.focus({ preventScroll: true });
      ta.select();
      if (typeof ta.setSelectionRange === "function") {
        ta.setSelectionRange(0, raw.length);
      }
      return document.execCommand("copy") === true;
    } catch {
      return false;
    } finally {
      if (ta && ta.parentNode) {
        ta.parentNode.removeChild(ta);
      }
      try {
        window.getSelection?.()?.removeAllRanges?.();
      } catch {
        // ignore
      }
      try {
        if (prevActive && typeof prevActive.focus === "function" && prevActive !== document.body) {
          prevActive.focus({ preventScroll: true });
        }
      } catch {
        // ignore
      }
    }
  }

  function selectElementText(el) {
    if (!el) return;
    try {
      if (typeof el.select === "function") {
        el.focus?.({ preventScroll: true });
        el.select();
        return;
      }
      const range = document.createRange();
      range.selectNodeContents(el);
      const sel = window.getSelection?.();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
      el.focus?.({ preventScroll: true });
    } catch {
      // ignore
    }
  }

  async function copyTextWithFeedback(text, btnEl, opts = {}) {
    const raw = String(text ?? "");
    if (!raw) return false;
    let copied = false;
    const canUseAsyncClipboard =
      Boolean(window.isSecureContext) &&
      Boolean(navigator.clipboard) &&
      typeof navigator.clipboard.writeText === "function";

    if (!canUseAsyncClipboard) {
      // Run fallback synchronously before any await to preserve user-gesture activation in Firefox.
      copied = fallbackTextareaCopy(raw);
    } else {
      let writePromise;
      try {
        writePromise = navigator.clipboard.writeText(raw);
      } catch {
        writePromise = Promise.reject(new Error("clipboard.writeText threw"));
      }
      let timeoutId = null;
      try {
        const timeoutPromise = new Promise((_, reject) => {
          timeoutId = setTimeout(() => reject(new Error("clipboard timeout")), 500);
        });
        await Promise.race([writePromise, timeoutPromise]);
        copied = true;
      } catch {
        copied = false;
      } finally {
        if (timeoutId !== null) clearTimeout(timeoutId);
      }
      if (!copied) {
        copied = fallbackTextareaCopy(raw);
      }
    }

    if (btnEl) {
      if (!btnEl.dataset.origLabel) {
        btnEl.dataset.origLabel = btnEl.textContent;
      }
      if (btnEl._copyTimer) {
        clearTimeout(btnEl._copyTimer);
      }
      if (copied) {
        btnEl.classList.remove("is-copy-error");
        btnEl.classList.add("is-copied");
        btnEl.textContent = opts.copiedLabel || "✓ コピー済";
        btnEl._copyTimer = setTimeout(() => {
          btnEl.textContent = btnEl.dataset.origLabel || "📋 コピー";
          btnEl.classList.remove("is-copied");
          btnEl._copyTimer = null;
        }, 1500);
      } else {
        btnEl.classList.remove("is-copied");
        btnEl.classList.add("is-copy-error");
        btnEl.textContent = opts.errorLabel || "⚠ コピー失敗";
        btnEl._copyTimer = setTimeout(() => {
          btnEl.textContent = btnEl.dataset.origLabel || "📋 コピー";
          btnEl.classList.remove("is-copy-error");
          btnEl._copyTimer = null;
        }, 2500);
      }
    }

    if (!copied) {
      if (opts.fallbackSelectEl) {
        selectElementText(opts.fallbackSelectEl);
      }
      if (typeof opts.onError === "function") {
        opts.onError("クリップボードへのコピーに失敗しました。枠内を選択して Ctrl+C でコピーしてください。");
      }
    }
    return copied;
  }

  async function openStudioWithReference(refData) {
    if (!refData) return;
    await setLoadedReference(refData);
    if (typeof window.KoeSeedSwitchMainTab === "function") {
      window.KoeSeedSwitchMainTab("studio");
    }
    $("refFileVoicePanel")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ---------- Gender & Engine Tabs ----------
  function syncGenderUi() {
    document.querySelectorAll("#genderTabs .tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.gender === state.genderTab);
    });
    if (state.genderTab === "male" || state.genderTab === "female") {
      state.lastSpeechGender = state.genderTab;
    }
    if (state.voiceInputMode !== "ref_file") {
      $("voiceTargetLabel").textContent =
        state.lastSpeechGender === "male" ? "土台: 男性" : "土台: 女性";
    }
    if (state.genderTab === "male" || state.genderTab === "female") {
      $("saveGender").value = state.genderTab;
    }
  }

  function detectClientRefGeneration(ref) {
    if (!ref) return null;
    const rawGen = String(ref.model_generation || "").trim().toLowerCase();
    if (rawGen.includes("v5")) return "v5";
    if (rawGen.includes("v4")) return "v4.1";
    const vm = String(ref.voice_model || "").trim().toLowerCase();
    if (vm.includes("v5")) return "v5";
    if (vm.includes("v4")) return "v4.1";
    const fname = String(ref.filename || "").trim().toLowerCase();
    if (/(?:^|[^a-z0-9])v5(?:[^0-9]|$)/.test(fname)) return "v5";
    if (/(?:^|[^a-z0-9])v4(?:\.\d+)?(?:[^0-9]|$)/.test(fname)) return "v4.1";
    return null;
  }

  function expectedGenForEngine(engine) {
    if (engine === "v5-small" || engine === "v5-pytorch" || engine === "v5-sref" || isPddEngine(engine)) return "v5";
    if (engine === "v4.1-sref") return "v4.1";
    return null;
  }

  function getRefCompatibilityIssue() {
    if (state.voiceInputMode !== "ref_file" || !state.refFile) {
      return null;
    }
    const kind = state.refFile.kind;
    if (state.engine === "v5-small" || state.engine === "v5-pytorch") {
      const label = state.engine === "v5-pytorch" ? "PyTorch (CUDA)" : "v5-Small (PyTorch)";
      if (kind === "voice_gguf") {
        return {
          blocked: true,
          suggestV5: false,
          message:
            `${label} モードは .voice.gguf に非対応です。v5-Sref / v4.1-Sref に切り替えるか、.speaker.safetensors / .wav を使用してください。`,
        };
      }
      if (kind === "speaker_embed") {
        const detected = detectClientRefGeneration(state.refFile);
        if (detected && detected !== "v5") {
          return {
            blocked: false,
            suggestV5: false,
            message: `⚠ 世代違いの可能性があります（検出: ${detected} 系用 / 選択中: ${label}）。`,
          };
        }
      }
      return null;
    }

    const engLabel = engineBadgeLabel(state.engine);
    const expectedGen = expectedGenForEngine(state.engine);
    if (kind === "speaker_embed") {
      if (typeof state.refFile.speaker_dim === "number" && state.refFile.speaker_dim !== 768) {
        return {
          blocked: true,
          suggestV5: false,
          message: `この .speaker.safetensors の埋め込み次元（dim=${state.refFile.speaker_dim}）は ${engLabel}（要求 dim=768）と一致しません。`,
        };
      }
      const detected = detectClientRefGeneration(state.refFile);
      if (detected && expectedGen && detected !== expectedGen) {
        return {
          blocked: false,
          suggestV5: false,
          message: `⚠ 世代違いの可能性があります（検出: ${detected} 系用 / 選択中: ${engLabel}）。別世代の .speaker.safetensors は正常に発話できない場合があります。`,
        };
      }
      return null;
    }
    if (kind === "voice_gguf") {
      const detected = detectClientRefGeneration(state.refFile);
      if (detected && expectedGen && detected !== expectedGen) {
        return {
          blocked: false,
          suggestV5: false,
          message: `⚠ この .voice.gguf は ${detected} 系モデル向けとして作成されており、${engLabel} ではモデル不一致エラーになる可能性があります。`,
        };
      }
      return null;
    }
    if (kind === "wav") {
      const dur = state.refFile.duration_sec;
      const sizeBytes = state.refFile.size_bytes;
      const maxSec = state.engine === "v4.1-sref" ? SREF_V4_MAX_WAV_SECONDS : SREF_V5_MAX_WAV_SECONDS;
      const reasons = [];
      if (typeof dur === "number" && dur > maxSec) {
        reasons.push(`長さ ${dur.toFixed(1)}秒（上限 ${maxSec.toFixed(1)}秒）`);
      }
      if (typeof sizeBytes === "number" && sizeBytes > SREF_MAX_WAV_BYTES) {
        const mb = (sizeBytes / (1024 * 1024)).toFixed(1);
        reasons.push(`容量 ${mb}MB（上限 25MB）`);
      }
      if (reasons.length > 0) {
        return {
          blocked: true,
          suggestV5: true,
          message: `このWAVは speech.cpp (${engLabel}) の上限を超えています（${reasons.join(" / ")}）。${Math.round(maxSec)}秒・25MB以内のWAVを使用するか、v5-Small モードへ切り替えてください。`,
        };
      }
      if ((state.engine === "v5-sref" || isPddEngine(state.engine)) && typeof dur === "number" && dur > SREF_V4_MAX_WAV_SECONDS) {
        return {
          blocked: false,
          suggestV5: false,
          message: `このWAVは ${dur.toFixed(1)}秒（30秒超）です。${engLabel} では上限（120秒・25MB）内のためそのまま生成できます（推奨は5〜30秒前後）。`,
        };
      }
    }
    return null;
  }

  function renderRefFileCard() {
    const ref = state.refFile;
    const loadedCard = $("refLoadedCard");
    const audioWrap = $("refAudioPreviewWrap");
    const audioEl = $("refAudioPreview");
    const silenceWarnEl = $("refSilenceWarning");
    const cacheBadgeEl = $("refCacheStatusBadge");

    if (!ref) {
      loadedCard.classList.add("hidden");
      audioWrap.classList.add("hidden");
      audioEl.removeAttribute("src");
      if (silenceWarnEl) {
        silenceWarnEl.classList.add("hidden");
        silenceWarnEl.textContent = "";
      }
      if (cacheBadgeEl) {
        cacheBadgeEl.classList.add("hidden");
        cacheBadgeEl.textContent = "";
      }
      return;
    }

    loadedCard.classList.remove("hidden");
    $("refKindBadge").textContent =
      ref.kind === "wav" ? "WAV" : ref.kind === "voice_gguf" ? "Voice GGUF" : "Speaker Embed";
    $("refSourceBadge").textContent = ref.source === "library" ? "声ライブラリ" : "アップロード";
    $("refFileName").textContent = ref.filename || "-";

    if (ref.kind === "wav") {
      const mb = typeof ref.size_bytes === "number" ? (ref.size_bytes / (1024 * 1024)).toFixed(2) : "?";
      $("refFileMeta").textContent =
        `${ref.duration_sec}s / ${ref.sample_rate}Hz / ${ref.channels}ch / ${mb}MB`;
      if (silenceWarnEl) {
        if (ref.silence_warning) {
          silenceWarnEl.textContent = `⚠ ${ref.silence_warning}`;
          silenceWarnEl.classList.remove("hidden");
        } else {
          silenceWarnEl.classList.add("hidden");
          silenceWarnEl.textContent = "";
        }
      }
      if (ref.audio_url) {
        audioWrap.classList.remove("hidden");
        audioEl.src = `${ref.audio_url}?t=${Date.now()}`;
        audioEl.load();
      } else {
        audioWrap.classList.add("hidden");
      }
    } else if (ref.kind === "voice_gguf") {
      const shapePart =
        typeof ref.num_tokens === "number"
          ? `tokens=${ref.num_tokens} / dim=${ref.speaker_dim}`
          : `frames=${ref.latent_frames ?? "-"} / dim=${ref.latent_dim ?? "-"}`;
      const genPart = ref.model_generation ? ` / gen=${ref.model_generation}` : "";
      $("refFileMeta").textContent = `source=${ref.voice_source || "-"} / ${shapePart}${genPart}`;
      if (silenceWarnEl) {
        silenceWarnEl.classList.add("hidden");
        silenceWarnEl.textContent = "";
      }
      audioWrap.classList.add("hidden");
      audioEl.removeAttribute("src");
    } else {
      const genPart = ref.model_generation ? ` / gen=${ref.model_generation}` : "";
      $("refFileMeta").textContent =
        `tokens=${ref.num_tokens} / dim=${ref.speaker_dim} / dtype=${ref.dtype || "-"}${genPart}`;
      if (silenceWarnEl) {
        silenceWarnEl.classList.add("hidden");
        silenceWarnEl.textContent = "";
      }
      audioWrap.classList.add("hidden");
      audioEl.removeAttribute("src");
    }
    refreshRefCacheStatus();
  }

  let refCacheReqSeq = 0;
  async function refreshRefCacheStatus() {
    const cacheBadgeEl = $("refCacheStatusBadge");
    if (!cacheBadgeEl) return;
    const ref = state.refFile;
    if (!ref || ref.kind !== "speaker_embed") {
      state.refCacheReady = null;
      cacheBadgeEl.classList.add("hidden");
      cacheBadgeEl.textContent = "";
      return;
    }
    if (state.engine === "v5-small" || state.engine === "v5-pytorch") {
      state.refCacheReady = true;
      cacheBadgeEl.textContent = "PyTorch 直接読込（変換不要）";
      cacheBadgeEl.classList.remove("hidden");
      return;
    }
    const seq = ++refCacheReqSeq;
    const engineSnapshot = state.engine;
    try {
      const info = await apiJson(
        `/api/references/voice-cache-status?engine=${encodeURIComponent(engineSnapshot)}&ref_id=${encodeURIComponent(ref.ref_id)}`
      );
      if (seq !== refCacheReqSeq || state.refFile?.ref_id !== ref.ref_id || state.engine !== engineSnapshot) {
        return;
      }
      state.refCacheReady = Boolean(info.cached);
      const bucket = info.cache_bucket || engineSnapshot;
      cacheBadgeEl.textContent = info.cached
        ? `変換キャッシュ済 (${bucket})`
        : `初回生成時に自動変換 (${bucket})`;
      cacheBadgeEl.classList.remove("hidden");
    } catch {
      if (seq !== refCacheReqSeq) return;
      state.refCacheReady = null;
      cacheBadgeEl.classList.add("hidden");
      cacheBadgeEl.textContent = "";
    }
  }

  function syncVoiceModeUi() {
    const isV5 = state.engine === "v5-small";
    const isPt = isPytorchSelectorEngine(state.engine);
    const ptMeta = PYTORCH_MODEL_META[state.pytorchModel] || PYTORCH_MODEL_META["v5-small"];
    const isV5Sref = state.engine === "v5-sref";
    const isPdd = isPddEngine(state.engine);
    const hasVoiceCaption = supportsVoiceCaption(state.engine);
    const hasV5Tags = supportsV5Tags(state.engine);

    const srefDirectTab = $("tabVoiceSrefDirect");
    if (srefDirectTab) srefDirectTab.classList.toggle("hidden", !isPt);

    if (!isPt && state.voiceInputMode === "sref_direct") {
      state.voiceInputMode = "standard";
    }
    if (isPt && !ptMeta.supportsVoiceCaption && state.voiceInputMode === "standard") {
      state.voiceInputMode = "sref_direct";
    }
    const stdTab = $("tabVoiceStandard");
    if (stdTab) {
      stdTab.disabled = isPt && !ptMeta.supportsVoiceCaption;
      stdTab.title = isPt && !ptMeta.supportsVoiceCaption
        ? "v5-Small-MF は学習時に Voice Caption を使用していないため非対応です"
        : "";
    }

    const isRef = state.voiceInputMode === "ref_file";
    const isPtSref = isPt && state.voiceInputMode === "sref_direct";

    document.querySelectorAll("#voiceInputModeTabs .subtab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.voiceMode === state.voiceInputMode);
    });
    $("tabVoiceStandard").textContent = hasVoiceCaption
      ? (isPt && !ptMeta.supportsVoiceCaption ? "Voice Caption（MF非対応）" : "Voice Caption 指定")
      : "Sref 指定（シード / ブレンド / ガチャ）";

    const showVcPanel = hasVoiceCaption && !isRef && !isPtSref;
    const showSrefPanel = (!hasVoiceCaption && !isRef) || isPtSref;
    $("v5VoicePanel").classList.toggle("hidden", !showVcPanel);
    $("srefVoicePanel").classList.toggle("hidden", !showSrefPanel);
    $("refFileVoicePanel").classList.toggle("hidden", !isRef);
    const ptSrefCtrls = $("pytorchSrefControls");
    if (ptSrefCtrls) ptSrefCtrls.classList.toggle("hidden", !isPtSref);

    if (isRef) {
      $("voiceTargetLabel").textContent = "参照ファイル固定";
    } else if (isPtSref) {
      $("voiceTargetLabel").textContent = "sref (32×768 直結)";
    } else {
      $("voiceTargetLabel").textContent =
        state.lastSpeechGender === "male" ? "土台: 男性" : "土台: 女性";
    }

    $("voiceHint").textContent = isRef
      ? "参照用の .wav / .speaker.safetensors / .voice.gguf（または右のライブラリ「🎙 参照にセット」）で声質を固定し、下の Style やセリフを変えて生成できます。"
      : isPtSref
      ? "sref: シードやブレンドから WAV を経由せずに (32,768) 話者埋め込みを生成し、選択中の PyTorch モデルへ直結します。"
      : isPt
      ? `PyTorch (CUDA) / ${ptMeta.label}: Voice Caption・sref: 直結・WAV / .speaker.safetensors に対応しています。`
      : isPdd
      ? "Voice Caption（言葉での声指定）または「ファイル参照」タブ（WAV / .speaker.safetensors / .voice.gguf）の両方に対応しています。"
      : isV5
      ? "性別タブと属性チップから Voice Caption の下書きを自動合成できます（直接編集も可能）。"
      : isV5Sref
      ? "v5-Sref のシード値（sref:9001）やブレンド、連続ガチャで声質を指定します（v5タグ・Style併用可）。"
      : "シード値（sref:12345）やブレンド、連続ガチャで声質を指定します。";

    $("refEngineNotice").textContent = isPt
      ? "PyTorch (CUDA) モード: .wav（ボイスクローン）と .speaker.safetensors（Speaker Inversion）に対応しています（.voice.gguf は非対応）。"
      : isV5
      ? "v5-Small モード: .wav（ボイスクローン）と .speaker.safetensors（Speaker Inversion）に対応しています。"
      : isPdd
      ? `${engineBadgeLabel(state.engine)}: .wav（120秒以内・25MB以内）、.speaker.safetensors（自動変換キャッシュ対応）、.voice.gguf に対応しています（左タブで Voice Caption 指定も可）。`
      : isV5Sref
      ? "v5-Sref (speech.cpp) モード: .wav（120秒以内・25MB以内）、.speaker.safetensors（自動変換キャッシュ対応）、.voice.gguf に対応しています。"
      : "v4.1-Sref (speech.cpp) モード: .wav（30秒以内・25MB以内）、.speaker.safetensors（v4.1系用・自動変換キャッシュ対応）、.voice.gguf に対応しています。";

    const showSteps = isPt ? ptMeta.supportsSteps : !isPdd;
    const showCfg = isPt ? ptMeta.supportsCfg : !isPdd;
    document.querySelectorAll(".steps-param").forEach((el) => {
      el.classList.toggle("hidden", !showSteps);
    });
    document.querySelectorAll(".cfg-param").forEach((el) => {
      el.classList.toggle("hidden", !showCfg);
    });
    document.querySelectorAll(".pdd-only-param").forEach((el) => {
      el.classList.toggle("hidden", !isPdd);
    });
    document.querySelectorAll(".v5-only-param").forEach((el) => {
      el.classList.toggle("hidden", !((isV5 || (isPt && ptMeta.supportsCfg))));
    });
    document.querySelectorAll(".v5-tag-param").forEach((el) => {
      el.classList.toggle("hidden", !hasV5Tags || isPdd || (isPt && !ptMeta.supportsCfg));
    });
    document.querySelectorAll(".v5-caption-only-param").forEach((el) => {
      el.classList.toggle("hidden", !(((isV5 || (isPt && ptMeta.supportsCfg)) && !isRef && !isPtSref && !isPdd)));
    });
    document.querySelectorAll(".ref-or-sref-param").forEach((el) => {
      el.classList.toggle("hidden", ((isV5 && !isRef) || (isPt && (!ptMeta.supportsCfg || (!isRef && !isPtSref))) || isPdd));
    });
    const noteEl = $("srefCrossEngineNote");
    if (noteEl) {
      noteEl.textContent = isPtSref
        ? "※ speech.cpp互換 P2_gmm (MT19937_64) 選択時は v5-Sref のシード・ブレンドと同じ声を再現します。"
        : "※ 同じシード番号でも v4.1-Sref と v5-Sref では別の声になります。";
    }

    const compat = getRefCompatibilityIssue();
    if (compat) {
      $("refCompatWarningText").textContent = compat.message;
      $("refCompatWarning").classList.remove("hidden");
      $("btnSwitchToV5FromRef").classList.toggle("hidden", !Boolean(compat.suggestV5));
    } else {
      $("refCompatWarning").classList.add("hidden");
      $("refCompatWarningText").textContent = "";
    }

    renderRefFileCard();
    $("btnGenerate").disabled = state.isGenerating || Boolean(compat && compat.blocked);
  }

  function syncEngineUi() {
    const isV5 = state.engine === "v5-small";
    const isPt = isPytorchSelectorEngine(state.engine);
    const isSref = isSrefEngine(state.engine);
    const isPdd = isPddEngine(state.engine);
    const hasV5Tags = supportsV5Tags(state.engine);
    document.querySelectorAll("#engineSwitch .engine-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.engine === state.engine);
    });
    const ptBar = $("pytorchSelectorBar");
    if (ptBar) ptBar.classList.toggle("hidden", !isPt);
    $("activeEngineBadge").textContent = engineBadgeLabel(state.engine);
    $("v5InlineTagRow").classList.toggle("hidden", !hasV5Tags);
    $("styleHeading").textContent = isV5 || isPt
      ? "2. Style（演技枠・Style Caption）"
      : "2. Style（演技枠・--instructions）";
    const vsCb = $("paramVoiceStable");
    if (vsCb) {
      vsCb.disabled = !isSref || isPt;
    }
    const vsNote = $("voiceStableEngineNote");
    if (vsNote) {
      vsNote.classList.toggle("hidden", isSref && !isPt);
    }
    const decSel = $("paramCodecDecoder");
    if (decSel && isPdd && state.config) {
      const cfgKey = configKeyForEngine(state.engine);
      const cfgVal = cfgKey ? state.config[cfgKey]?.codec_decoder : null;
      if (cfgVal) decSel.value = cfgVal;
    }
    if (isPt) {
      refreshPytorchAssets();
    }
    syncVoiceModeUi();
  }

  async function clearReferenceFile(skipServerDelete = false) {
    const prevId = state.refFile?.ref_id;
    state.refFile = null;
    renderRefFileCard();
    syncVoiceModeUi();
    if (!skipServerDelete && prevId) {
      try {
        await apiJson(`/api/references/${encodeURIComponent(prevId)}`, { method: "DELETE" });
      } catch {
        // ignore cleanup errors
      }
    }
  }

  async function setLoadedReference(refData) {
    const prevId = state.refFile?.ref_id;
    state.refFile = refData;
    state.voiceInputMode = "ref_file";
    syncVoiceModeUi();
    if (prevId && prevId !== refData?.ref_id) {
      try {
        await apiJson(`/api/references/${encodeURIComponent(prevId)}`, { method: "DELETE" });
      } catch {
        // ignore cleanup errors
      }
    }
  }

  async function uploadReferenceFile(file) {
    if (!file) return;
    showError(null);
    const lower = (file.name || "").toLowerCase();
    if (
      !lower.endsWith(".wav") &&
      !lower.endsWith(".speaker.safetensors") &&
      !lower.endsWith(".voice.gguf")
    ) {
      showError(
        "対応している参照ファイル形式は .wav / .speaker.safetensors / .voice.gguf のみです。"
      );
      return;
    }

    try {
      const resp = await fetch(
        `/api/references/upload?filename=${encodeURIComponent(file.name)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        }
      );
      const text = await resp.text();
      let data = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        data = { detail: text };
      }
      if (!resp.ok) {
        throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
      }
      await setLoadedReference(data);
    } catch (err) {
      showError(`参照ファイル読み込みエラー: ${err.message}`);
    }
  }

  async function browseLocalReferenceFile() {
    showError(null);
    const btn = $("btnBrowseLocalRefFile");
    const origText = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "選択中...";
    }
    try {
      const pick = await apiJson("/api/batch/browse-file", {
        method: "POST",
        body: JSON.stringify({ engine: state.engine }),
      });
      if (!pick.cancelled && pick.path) {
        const refData = await apiJson("/api/references/from-local-path", {
          method: "POST",
          body: JSON.stringify({ path: pick.path }),
        });
        await setLoadedReference(refData);
      }
    } catch (err) {
      showError(`ローカル参照ファイル読み込みエラー: ${err.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = origText;
      }
    }
  }

  async function setReferenceFromLibrary(itemId) {
    showError(null);
    try {
      const data = await apiJson(`/api/references/from-library/${encodeURIComponent(itemId)}`, {
        method: "POST",
      });
      await setLoadedReference(data);
      $("refFileVoicePanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      showError(`ライブラリからの参照セットに失敗しました: ${err.message}`);
    }
  }

  async function restoreReferenceFromItem(itemId) {
    const data = await apiJson(`/api/references/restore-from-item/${encodeURIComponent(itemId)}`, {
      method: "POST",
    });
    await setLoadedReference(data);
  }

  // ---------- v5 Voice Caption Chips ----------
  function buildVoiceCaptionFromChips() {
    const baseGender = state.lastSpeechGender === "female" ? "女性" : "男性";
    const selected = { pitch: [], age: [], timbre: [], vibe: [] };
    document.querySelectorAll("#v5ChipGroups .chips").forEach((groupEl) => {
      const group = groupEl.dataset.group;
      groupEl.querySelectorAll(".chip.selected").forEach((chip) => {
        selected[group].push(chip.dataset.text);
      });
    });

    const parts = [];
    if (selected.timbre.length > 0) {
      parts.push(selected.timbre.join("、"));
    }
    if (selected.pitch.length > 0) {
      parts.push(`${selected.pitch[0]}を持つ`);
    }
    if (selected.vibe.length > 0) {
      parts.push(selected.vibe.join("、"));
    }

    const agePrefix = selected.age.length > 0 ? selected.age[0] : "";
    const core = `${agePrefix}${baseGender}の声。`;
    if (parts.length === 0) {
      return `明瞭で自然な${core}`;
    }
    return `${parts.join("、")}${core}`;
  }

  function bindVoiceChips() {
    document.querySelectorAll("#v5ChipGroups .chips").forEach((groupEl) => {
      const mode = groupEl.dataset.mode;
      groupEl.querySelectorAll(".chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const wasSelected = chip.classList.contains("selected");
          if (mode === "single") {
            groupEl.querySelectorAll(".chip").forEach((c) => c.classList.remove("selected"));
            if (!wasSelected) chip.classList.add("selected");
          } else {
            chip.classList.toggle("selected");
          }
          $("voiceCaptionInput").value = buildVoiceCaptionFromChips();
        });
      });
    });

    $("btnRebuildCaption").addEventListener("click", () => {
      $("voiceCaptionInput").value = buildVoiceCaptionFromChips();
    });

    $("btnClearChips").addEventListener("click", () => {
      document.querySelectorAll("#v5ChipGroups .chip.selected").forEach((c) => {
        c.classList.remove("selected");
      });
    });
  }

  // ---------- Sref UI (Single / Blend / Gacha) ----------
  function buildSrefString() {
    if (state.srefMode === "single") {
      const parsed = parseInt($("srefSingleSeed").value || "12345", 10);
      const seed = Number.isFinite(parsed) ? Math.max(0, parsed) : 0;
      const t = parseFloat($("srefSingleTemp").value || "1.0");
      return Math.abs(t - 1.0) > 1e-4 ? `sref:${seed}?t=${t.toFixed(2)}` : `sref:${seed}`;
    }
    if (state.srefMode === "blend") {
      const valid = state.blendRows.filter((r) => Number.isFinite(Number(r.seed)));
      if (valid.length === 0) return "";
      const body = valid
        .map((r) => `${Math.max(0, Math.round(Number(r.seed)))}:${Number(r.weight).toFixed(2)}`)
        .join(",");
      const t = parseFloat($("srefBlendTemp").value || "1.0");
      return Math.abs(t - 1.0) > 1e-4 ? `sref:${body}?t=${t.toFixed(2)}` : `sref:${body}`;
    }
    return $("srefFinalInput").value.trim();
  }

  function syncSrefPreview() {
    if (state.srefMode !== "gacha") {
      $("srefFinalInput").value = buildSrefString();
    }
  }

  function updateBlendWeightSumUi() {
    const badge = $("blendWeightSumBadge");
    if (!badge) return;
    let wSum = 0.0;
    let absSum = 0.0;
    for (const row of state.blendRows) {
      const w = Number(row?.weight);
      if (!Number.isFinite(w)) continue;
      wSum += w;
      absSum += Math.abs(w);
    }
    const invalid = absSum <= 0.0 || Math.abs(wSum) <= 1e-6 * absSum;
    badge.textContent = invalid
      ? `合計: ${wSum.toFixed(2)} ⚠ 0付近は不可`
      : `合計: ${wSum.toFixed(2)}`;
    badge.classList.toggle("is-invalid", invalid);
  }

  function renderBlendRows() {
    const container = $("blendRows");
    container.innerHTML = "";
    state.blendRows.forEach((row, idx) => {
      const div = document.createElement("div");
      div.className = "blend-row";
      const curW = Number.isFinite(Number(row.weight)) ? Number(row.weight) : 0.5;
      const clampedSlider = Math.max(-1.0, Math.min(2.0, curW));
      div.innerHTML = `
        <input type="number" class="blend-seed" min="0" step="1" value="${escapeHtml(row.seed)}" />
        <button type="button" class="btn btn-ghost btn-xs blend-rand" title="ランダムシード">🎲</button>
        <input type="range" class="blend-slider" min="-1.0" max="2.0" step="0.05" value="${clampedSlider.toFixed(2)}" />
        <input type="number" class="blend-weight" min="-1.0" max="2.0" step="0.05" value="${curW.toFixed(2)}" />
        <button type="button" class="btn btn-ghost btn-xs blend-del" title="削除">✕</button>
      `;
      const seedEl = div.querySelector(".blend-seed");
      const randEl = div.querySelector(".blend-rand");
      const sliderEl = div.querySelector(".blend-slider");
      const weightEl = div.querySelector(".blend-weight");
      const delEl = div.querySelector(".blend-del");

      seedEl.addEventListener("input", () => {
        state.blendRows[idx].seed = parseInt(seedEl.value || "0", 10) || 0;
        syncSrefPreview();
      });
      randEl.addEventListener("click", () => {
        const s = randomIntSeed();
        state.blendRows[idx].seed = s;
        seedEl.value = s;
        syncSrefPreview();
      });
      sliderEl.addEventListener("input", () => {
        const w = parseFloat(sliderEl.value);
        state.blendRows[idx].weight = w;
        weightEl.value = w.toFixed(2);
        syncSrefPreview();
        updateBlendWeightSumUi();
      });
      weightEl.addEventListener("input", () => {
        const raw = weightEl.value.trim();
        if (raw === "" || raw === "-" || raw === "." || raw === "-.") return;
        const w = parseFloat(raw);
        if (!Number.isFinite(w)) return;
        state.blendRows[idx].weight = w;
        if (w >= -1.0 && w <= 2.0) sliderEl.value = w.toFixed(2);
        syncSrefPreview();
        updateBlendWeightSumUi();
      });
      weightEl.addEventListener("change", () => {
        let w = parseFloat(weightEl.value);
        if (!Number.isFinite(w)) w = 0.5;
        w = Math.max(-1.0, Math.min(2.0, Number(w.toFixed(2))));
        state.blendRows[idx].weight = w;
        weightEl.value = w.toFixed(2);
        sliderEl.value = w.toFixed(2);
        syncSrefPreview();
        updateBlendWeightSumUi();
      });
      delEl.addEventListener("click", () => {
        if (state.blendRows.length <= 1) return;
        state.blendRows.splice(idx, 1);
        renderBlendRows();
        syncSrefPreview();
      });
      container.appendChild(div);
    });
    updateBlendWeightSumUi();
  }

  function parseSrefString(srefStr) {
    const raw = String(srefStr || "").trim();
    if (!raw.toLowerCase().startsWith("sref:")) {
      return { entries: [], temp: 1.0 };
    }
    const bodyAndQuery = raw.slice(5);
    const [bodyPart, queryPart] = bodyAndQuery.split("?");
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
      if (!Number.isFinite(seed)) continue;
      const weight = weightStr !== undefined ? parseFloat(weightStr) : 1.0;
      entries.push({ seed, weight: Number.isFinite(weight) ? weight : 0.5 });
    }
    return { entries, temp };
  }

  function validateSrefForGenerate(srefStr) {
    const raw = String(srefStr || "").trim();
    if (!raw) {
      return "sref シードまたはブレンドを指定してください（例: sref:12345）。";
    }
    const parsed = parseSrefString(raw);
    if (parsed.entries.length === 0) {
      return "有効な sref シードまたはブレンドを指定してください（例: sref:12345）。";
    }
    let wSum = 0.0;
    let absSum = 0.0;
    for (const entry of parsed.entries) {
      if (!Number.isFinite(entry.weight)) {
        return "sref ブレンド重みは有限の数値である必要があります。";
      }
      wSum += entry.weight;
      absSum += Math.abs(entry.weight);
    }
    if (!Number.isFinite(wSum) || !Number.isFinite(absSum) || absSum <= 0.0 || Math.abs(wSum) <= 1e-6 * absSum) {
      return "ブレンド重みの合計が 0（または 0 に近すぎます）。合計が 0 以外（推奨 1.00 前後）になるよう調整してください。";
    }
    return null;
  }

  function addSeedsToBlend(seeds, targetEngine = null) {
    if (isSrefEngine(targetEngine)) {
      state.engine = targetEngine;
    } else if (!isSrefEngine(state.engine)) {
      state.engine = "v4.1-sref";
    }
    state.voiceInputMode = "standard";
    state.srefMode = "blend";
    syncEngineUi();
    syncSrefModeTabs();
    for (const item of seeds) {
      const cleaned = parseInt(typeof item === "object" ? item.seed : item, 10);
      if (!Number.isFinite(cleaned)) continue;
      const w = typeof item === "object" && Number.isFinite(item.weight) ? item.weight : 0.5;
      if (state.blendRows.length < 8) {
        state.blendRows.push({ seed: cleaned, weight: w });
      } else {
        state.blendRows[state.blendRows.length - 1] = { seed: cleaned, weight: w };
      }
    }
    renderBlendRows();
    syncSrefPreview();
    $("srefVoicePanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function addSeedToBlend(seedInt) {
    addSeedsToBlend([{ seed: seedInt, weight: 0.5 }]);
  }

  function extractSeedsFromSref(srefStr) {
    return parseSrefString(srefStr).entries;
  }

  function syncSrefModeTabs() {
    document.querySelectorAll("#srefModeTabs .subtab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.srefMode === state.srefMode);
    });
    $("srefSinglePane").classList.toggle("hidden", state.srefMode !== "single");
    $("srefBlendPane").classList.toggle("hidden", state.srefMode !== "blend");
    $("srefGachaPane").classList.toggle("hidden", state.srefMode !== "gacha");
    $("srefPreviewBox").classList.toggle("hidden", state.srefMode === "gacha");
  }

  // ---------- VRAM Conflict Guard ----------
  async function ensureVramReadyBeforeInference() {
    const check = await apiJson("/api/system/vram-check");
    if (!check.has_conflict || !check.processes || check.processes.length === 0) {
      return true;
    }
    const modal = $("vramConflictModal");
    const names = [...new Set(check.processes.map((p) => p.name))].join(", ");
    $("vramModalMessage").textContent =
      `audio.cpp 関連のプロセス（${names}）が起動しています。VRAM確保のために終了してから生成しますか？`;
    $("vramModalProcList").innerHTML = check.processes
      .map(
        (p) =>
          `<li><strong>${escapeHtml(p.name)}</strong> (PID: ${p.pid}) ${escapeHtml(p.cmdline || "")}</li>`
      )
      .join("");

    modal.classList.remove("hidden");

    return new Promise((resolve) => {
      const cleanup = () => {
        modal.classList.add("hidden");
        $("btnVramKillAndRun").onclick = null;
        $("btnVramIgnoreAndRun").onclick = null;
        $("btnVramCancel").onclick = null;
      };

      $("btnVramKillAndRun").onclick = async () => {
        $("btnVramKillAndRun").disabled = true;
        try {
          const pids = check.processes.map((p) => p.pid);
          await apiJson("/api/system/kill-processes", {
            method: "POST",
            body: JSON.stringify({ pids }),
          });
          cleanup();
          resolve(true);
        } catch (err) {
          showError(`プロセス終了に失敗しました: ${err.message}`);
          cleanup();
          resolve(false);
        } finally {
          $("btnVramKillAndRun").disabled = false;
        }
      };

      $("btnVramIgnoreAndRun").onclick = () => {
        cleanup();
        resolve(true);
      };

      $("btnVramCancel").onclick = () => {
        cleanup();
        resolve(false);
      };
    });
  }

  // ---------- Generation ----------
  function safeNumber(raw, fallback) {
    const n = Number(raw);
    return Number.isFinite(n) ? n : fallback;
  }

  function collectParams() {
    const seedRaw = $("paramSeed").value.trim();
    const parsedSeed = seedRaw === "" ? null : parseInt(seedRaw, 10);
    const durRaw = $("paramDurationScale").value.trim();
    const isRef = state.voiceInputMode === "ref_file";
    if (isPytorchSelectorEngine(state.engine)) {
      const ptMeta = PYTORCH_MODEL_META[state.pytorchModel] || PYTORCH_MODEL_META["v5-small"];
      const params = {
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
        pytorch_model: state.pytorchModel,
        pytorch_decoder: state.pytorchDecoder,
        model_precision: state.pytorchPrecision,
        low_vram: Boolean(state.pytorchLowVram),
        sref_prior: state.pytorchSrefPrior,
      };
      if (durRaw !== "") {
        params.duration_scale = safeNumber(durRaw, 1.0);
      }
      if (ptMeta.supportsSteps) {
        params.num_steps = Math.max(1, Math.round(safeNumber($("paramSteps").value || String(ptMeta.defaultSteps), ptMeta.defaultSteps)));
      }
      if (ptMeta.supportsCfg) {
        params.cfg_scale_text = safeNumber($("paramCfgText").value || "3.0", 3.0);
        if (!isRef && state.voiceInputMode !== "sref_direct") {
          params.cfg_scale_voice = safeNumber($("paramCfgVoice").value || "3.0", 3.0);
        } else {
          params.cfg_scale_speaker = safeNumber($("paramCfgSpeaker").value || "5.0", 5.0);
        }
        params.cfg_scale_style = safeNumber($("paramCfgStyle").value || "5.0", 5.0);
        params.cfg_scale_tag = safeNumber($("paramCfgTag").value || "2.0", 2.0);
      }
      return params;
    }
    if (isPddEngine(state.engine)) {
      const params = {
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
        codec_decoder: $("paramCodecDecoder")?.value || "w384-48k",
      };
      if (durRaw !== "") {
        params.duration_scale = safeNumber(durRaw, 1.0);
      }
      return params;
    }
    const params = {
      seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
      num_steps: Math.max(1, Math.round(safeNumber($("paramSteps").value || "40", 40))),
      cfg_scale_text: safeNumber($("paramCfgText").value || "3.0", 3.0),
    };
    if (durRaw !== "") {
      params.duration_scale = safeNumber(durRaw, 1.0);
    }
    const hasStyle = $("styleCaptionInput").value.trim() !== "";
    if (state.engine === "v5-small") {
      if (!isRef) {
        params.cfg_scale_voice = safeNumber($("paramCfgVoice").value || "3.0", 3.0);
      } else {
        params.cfg_scale_speaker = safeNumber($("paramCfgSpeaker").value || "5.0", 5.0);
      }
      params.cfg_scale_style = safeNumber($("paramCfgStyle").value || "5.0", 5.0);
      params.cfg_scale_tag = safeNumber($("paramCfgTag").value || "2.0", 2.0);
    } else if (state.engine === "v5-sref") {
      params.cfg_scale_speaker = safeNumber($("paramCfgSpeaker").value || "5.0", 5.0);
      if (hasStyle) {
        params.cfg_scale_style = safeNumber($("paramCfgStyle").value || "5.0", 5.0);
      }
      params.cfg_scale_tag = safeNumber($("paramCfgTag").value || "5.0", 5.0);
    } else {
      params.cfg_scale_speaker = safeNumber($("paramCfgSpeaker").value || "5.0", 5.0);
      if (hasStyle) {
        params.cfg_scale_style = safeNumber($("paramCfgStyle").value || "5.0", 5.0);
      }
    }
    if (isSrefEngine(state.engine) && $("paramVoiceStable")?.checked) {
      params.voice_stable = true;
    }
    return params;
  }

  function showGenerationResult(data) {
    state.currentGen = data;
    $("resultCard").classList.remove("hidden");
    const audioUrl = `${data.audio_url}?t=${Date.now()}`;
    const audioEl = $("resultAudio");
    audioEl.src = audioUrl;
    audioEl.load();
    $("resultDownloadLink").href = data.audio_url;
    $("resultDownloadLink").download = `koe_${data.generation_id}.wav`;
    const refNote = data.ref_filename ? ` | 参照: ${data.ref_filename}` : "";
    const vsNote = data.used_params?.voice_stable ? " | 声質安定ON" : "";
    const ptNote = data.used_params?.pytorch_model
      ? ` | ${data.used_params.pytorch_model}/${data.used_params.pytorch_decoder || ""} ${String(data.used_params.model_precision || "").toUpperCase()}${data.used_params.low_vram ? " low_vram" : ""}`
      : "";
    const srefPriorNote = data.used_params?.sref_prior ? ` | prior=${data.used_params.sref_prior}` : "";
    const peakNote = data.used_params?.peak_attenuated ? ` | Peak抑制→${data.used_params.peak_after_db}dB` : "";
    const decNote = data.used_params?.codec_decoder ? ` | Decoder: ${data.used_params.codec_decoder}` : "";
    const devNote = data.used_params?.device ? ` (${data.used_params.device})` : "";
    const embedNote =
      data.ref_kind === "speaker_embed" && typeof data.used_params?.voice_gguf_cache_hit === "boolean"
        ? data.used_params.voice_gguf_cache_hit
          ? " | Embedキャッシュ済"
          : " | Embed新規変換"
        : "";
    const rtfx = data.elapsed_sec > 0 ? (data.duration_sec / data.elapsed_sec).toFixed(2) : "-";
    $("resultMeta").textContent =
      `Engine: ${data.engine}${devNote}${ptNote}${decNote}${srefPriorNote}${refNote}${vsNote}${embedNote}${peakNote} | 時間: ${data.duration_sec}s | 推論: ${data.elapsed_sec}s (RTFx ${rtfx}x) | ${data.sample_rate}Hz`;
    $("saveFeedback").textContent = "";
    if (!$("saveName").value.trim()) {
      if (data.ref_filename) {
        const stem = data.ref_filename.replace(/\.(speaker\.safetensors|voice\.gguf|wav)$/i, "");
        $("saveName").value = `${stem}_clone`;
      } else if (isSrefEngine(data.engine) && data.sref) {
        const prefix = data.engine === "v5-sref" ? "v5_" : "";
        $("saveName").value = `${prefix}${data.sref.replace(/[:?,=]/g, "_")}`;
      } else {
        $("saveName").value = "新規ボイス";
      }
    }
    refreshStatus();
  }

  async function runSingleGenerate() {
    showError(null);
    const isRef = state.voiceInputMode === "ref_file";
    const isPt = isPytorchSelectorEngine(state.engine);
    const isPtSref = isPt && state.voiceInputMode === "sref_direct";
    if (isRef) {
      if (!state.refFile) {
        showError("参照ファイル（.wav / .speaker.safetensors / .voice.gguf）または声ライブラリの「🎙 参照にセット」を指定してください。");
        return;
      }
      const compat = getRefCompatibilityIssue();
      if (compat && compat.blocked) {
        showError(compat.message);
        return;
      }
    } else if (isPtSref || (!isPt && isSrefEngine(state.engine))) {
      const srefErr = validateSrefForGenerate($("srefFinalInput").value.trim());
      if (srefErr) {
        showError(srefErr);
        return;
      }
    } else if (isPddEngine(state.engine)) {
      if (!$("voiceCaptionInput").value.trim()) {
        showError("Voice Caption（言葉での声指定）を入力するか、「ファイル参照」タブから参照音声を指定してください。");
        return;
      }
    }

    const proceed = isCpuEngine(state.engine) ? true : await ensureVramReadyBeforeInference();
    if (!proceed) return;

    const spinner = $("generateSpinner");
    const defaultSpinnerText = "推論中...（初回はモデル読込に時間がかかります）";
    state.isGenerating = true;
    syncVoiceModeUi();
    if (isRef && state.refFile?.kind === "speaker_embed" && state.engine !== "v5-small" && !isPt) {
      spinner.textContent = state.refCacheReady
        ? "推論中...（Embedキャッシュ使用）"
        : `.speaker.safetensors を ${engineBadgeLabel(state.engine)} 用 .voice.gguf へ初回変換して推論中...`;
    } else {
      spinner.textContent = defaultSpinnerText;
    }
    spinner.classList.remove("hidden");

    try {
      const useVc = (isPt ? state.voiceInputMode === "standard" : supportsVoiceCaption(state.engine)) && !isRef;
      const useSref = isPtSref || (!isPt && isSrefEngine(state.engine) && !isRef);
      const payload = {
        engine: state.engine,
        text: $("ttsTextInput").value,
        voice_caption: useVc ? $("voiceCaptionInput").value : null,
        style_caption: $("styleCaptionInput").value,
        sref: useSref ? $("srefFinalInput").value.trim() : null,
        ref_id: isRef && state.refFile ? state.refFile.ref_id : null,
        params: collectParams(),
      };
      const res = await apiJson("/api/generate", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      showGenerationResult(res);
      refreshRefCacheStatus();
    } catch (err) {
      showError(`音声生成エラー: ${err.message}`);
    } finally {
      state.isGenerating = false;
      spinner.textContent = defaultSpinnerText;
      spinner.classList.add("hidden");
      syncVoiceModeUi();
      refreshStatus();
    }
  }

  // ---------- Gacha ----------
  async function runGacha() {
    showError(null);
    const proceed = await ensureVramReadyBeforeInference();
    if (!proceed) return;

    const count = Math.max(1, Math.min(20, parseInt($("gachaCount").value || "5", 10)));
    const startSeed = Math.max(0, parseInt($("gachaStartSeed").value || "100", 10));
    const mode = $("gachaMode").value;
    const temp = parseFloat($("gachaTemp").value || "1.0");
    const seeds = [];
    for (let i = 0; i < count; i++) {
      seeds.push(mode === "random" ? randomIntSeed() : startSeed + i);
    }

    const controller = new AbortController();
    state.gachaAbort = controller;
    $("btnStartGacha").disabled = true;
    $("btnStopGacha").classList.remove("hidden");
    $("gachaResults").innerHTML = "";
    $("gachaProgressText").textContent = `0 / ${count} 件生成中...`;

    try {
      const resp = await fetch("/api/generate/gacha", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          engine: isSrefEngine(state.engine) ? state.engine : "v4.1-sref",
          text: $("ttsTextInput").value,
          style_caption: $("styleCaptionInput").value,
          seeds,
          temperature: temp,
          params: collectParams(),
        }),
      });
      if (!resp.ok || !resp.body) {
        const errText = await resp.text();
        throw new Error(errText || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.type === "item") {
            $("gachaProgressText").textContent = `${ev.index + 1} / ${ev.total} 件完了`;
            appendGachaCard(ev);
          } else if (ev.type === "error") {
            $("gachaProgressText").textContent = `${ev.index + 1} / ${ev.total} エラー`;
            showError(`ガチャ生成エラー (${ev.sref}): ${ev.detail}`);
          } else if (ev.type === "done") {
            $("gachaProgressText").textContent = `完了（${ev.total} 件）`;
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        $("gachaProgressText").textContent = "停止しました";
      } else {
        showError(`ガチャ生成エラー: ${err.message}`);
      }
    } finally {
      state.gachaAbort = null;
      $("btnStartGacha").disabled = false;
      $("btnStopGacha").classList.add("hidden");
      refreshStatus();
    }
  }

  function appendGachaCard(ev) {
    const card = document.createElement("div");
    card.className = "gacha-item";
    card.innerHTML = `
      <div class="gacha-item-head">
        <strong>${escapeHtml(ev.sref)}</strong>
        <span class="hint">${ev.duration_sec}s / 推論 ${ev.elapsed_sec}s</span>
      </div>
      <audio controls src="${ev.audio_url}" class="audio-player"></audio>
      <div class="gacha-item-actions">
        <button type="button" class="btn btn-secondary btn-xs btn-adopt">このシードを採用</button>
        <button type="button" class="btn btn-ghost btn-xs btn-add-blend">＋ブレンドに追加</button>
        <button type="button" class="btn btn-success btn-xs btn-quick-save">💾 ライブラリ保存</button>
      </div>
    `;
    card.querySelector(".btn-adopt").addEventListener("click", () => {
      state.srefMode = "single";
      syncSrefModeTabs();
      $("srefSingleSeed").value = ev.seed;
      $("srefFinalInput").value = ev.sref;
      showGenerationResult(ev);
    });
    card.querySelector(".btn-add-blend").addEventListener("click", () => {
      addSeedToBlend(ev.seed);
    });
    card.querySelector(".btn-quick-save").addEventListener("click", () => {
      $("saveName").value = `sref_${ev.seed}`;
      showGenerationResult(ev);
      $("resultCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    $("gachaResults").appendChild(card);
  }

  // ---------- Library ----------
  async function loadAllLibrary() {
    const data = await apiJson("/api/library?gender=all");
    state.allLibraryItems = data.items || [];
    return state.allLibraryItems;
  }

  async function loadLibrary() {
    const q = $("librarySearchInput").value.trim();
    const params = new URLSearchParams();
    if (state.genderTab === "favorite") {
      params.set("gender", "all");
      params.set("favorite", "true");
    } else {
      params.set("gender", state.genderTab);
    }
    if (q) params.set("q", q);

    const isUnfilteredAll = state.genderTab === "all" && !q;
    if (isUnfilteredAll) {
      const data = await apiJson(`/api/library?${params.toString()}`);
      state.libraryItems = data.items || [];
      state.allLibraryItems = state.libraryItems;
    } else {
      const [data, allData] = await Promise.all([
        apiJson(`/api/library?${params.toString()}`),
        apiJson("/api/library?gender=all"),
      ]);
      state.libraryItems = data.items || [];
      state.allLibraryItems = allData.items || [];
    }
    renderLibrary();
  }

  function renderLibrary() {
    const list = $("libraryList");
    const items = state.libraryItems;
    $("libraryCountBadge").textContent = `${items.length} 件`;
    if (items.length === 0) {
      list.innerHTML = `<div class="card"><p class="hint">該当する声はまだありません。左のスタジオで音声を生成して保存できます。</p></div>`;
      return;
    }

    list.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "lib-card";
      const genderLabel =
        item.gender === "male" ? "男性" : item.gender === "female" ? "女性" : "その他";
      const genderClass =
        item.gender === "male" ? "tag-male" : item.gender === "female" ? "tag-female" : "";
      const voiceSummary = item.saved_as_wav_ref
        ? `保存WAV参照${item.source_sref ? ` (元: ${item.source_sref})` : ""}`
        : item.saved_as_speaker_embed
        ? `Embed保存 (${item.ref_filename || "-"})${item.source_sref ? ` (元: ${item.source_sref})` : ""}`
        : item.ref_kind === "wav"
        ? `参照WAV: ${item.ref_filename || "-"}`
        : item.ref_kind === "speaker_embed"
        ? `参照Embed: ${item.ref_filename || "-"}`
        : item.ref_kind === "voice_gguf"
        ? `参照Voice GGUF: ${item.ref_filename || "-"}`
        : isSrefEngine(item.engine)
        ? `sref: ${item.sref || "-"}`
        : `Voice: ${item.voice_caption || "（未指定）"}`;
      const refKindBadge = item.saved_as_wav_ref
        ? "WAV版"
        : item.ref_kind === "wav"
        ? "参照WAV"
        : item.ref_kind === "voice_gguf"
        ? "参照Voice"
        : "参照Embed";
      const showRefBadge = Boolean(item.ref_kind || item.saved_as_wav_ref);
      const styleSummary = item.style_caption ? ` | Style: ${item.style_caption}` : "";
      const srefEntries =
        isSrefEngine(item.engine) && item.sref ? extractSeedsFromSref(item.sref) : [];
      const canOpenVoiceMake =
        item.engine === "v5-sref" &&
        Boolean(item.voice_make_state || item.sref || item.source_sref);

      card.innerHTML = `
        <div class="lib-card-top">
          <div>
            <div class="lib-title">${escapeHtml(item.name)}</div>
            <div class="lib-badges">
              <span class="tag-badge ${genderClass}">${genderLabel}</span>
              <span class="tag-badge tag-engine">${escapeHtml(item.engine)}</span>
              ${showRefBadge ? `<span class="tag-badge">${refKindBadge}</span>` : ""}
              ${item.voice_make_state ? `<span class="tag-badge tag-vm">🎛 声メイク可</span>` : ""}
              <span class="tag-badge">${item.duration_sec}s / ${item.sample_rate}Hz</span>
            </div>
          </div>
          <button type="button" class="fav-btn ${item.favorite ? "active" : ""}" title="お気に入り切替">★</button>
        </div>
        <div class="lib-meta">${escapeHtml(voiceSummary + styleSummary)}</div>
        ${item.memo ? `<div class="lib-meta">メモ: ${escapeHtml(item.memo)}</div>` : ""}
        <audio controls src="${item.audio_url}" class="audio-player"></audio>
        <div class="lib-actions">
          <button type="button" class="btn btn-secondary btn-xs btn-use-as-ref">🎙 参照にセット</button>
          ${item.ref_kind === "speaker_embed" && !item.saved_as_wav_ref ? `<button type="button" class="btn btn-secondary btn-xs btn-use-embed-ref" title="現在のエンジン（PDD4/PDD2含む）を維持したまま原本 .speaker.safetensors を参照にセット">🧬 Embedを参照にセット</button>` : ""}
          ${canOpenVoiceMake ? `<button type="button" class="btn btn-secondary btn-xs btn-open-voicemake" title="声メイクタブに読み込んで微調整">🎛 声メイク</button>` : ""}
          <button type="button" class="btn btn-secondary btn-xs btn-apply">設定を再現</button>
          ${srefEntries.length > 0 ? `<button type="button" class="btn btn-ghost btn-xs btn-lib-blend">＋ブレンドに追加</button>` : ""}
          <button type="button" class="btn btn-ghost btn-xs btn-copy-path">WAVパスコピー</button>
          <a class="btn btn-ghost btn-xs" href="${item.audio_url}?download=1" download>⬇ WAV</a>
          <button type="button" class="btn btn-ghost btn-xs btn-edit">編集</button>
          <button type="button" class="btn btn-ghost btn-xs btn-del">削除</button>
        </div>
      `;

      card.querySelector(".fav-btn").addEventListener("click", async () => {
        await apiJson(`/api/library/${item.id}`, {
          method: "PATCH",
          body: JSON.stringify({ favorite: !item.favorite }),
        });
        await loadLibrary();
      });

      card.querySelector(".btn-use-as-ref").addEventListener("click", () => {
        setReferenceFromLibrary(item.id);
      });

      const useEmbedBtn = card.querySelector(".btn-use-embed-ref");
      if (useEmbedBtn) {
        useEmbedBtn.addEventListener("click", async () => {
          showError(null);
          try {
            await restoreReferenceFromItem(item.id);
            $("refFileVoicePanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
          } catch (err) {
            showError(`Embedの復元に失敗しました: ${err.message}`);
          }
        });
      }

      const openVmBtn = card.querySelector(".btn-open-voicemake");
      if (openVmBtn) {
        openVmBtn.addEventListener("click", () => {
          window.KoeSeedVoiceMake?.loadFromLibraryItem(item, { switchTab: true });
        });
      }

      card.querySelector(".btn-apply").addEventListener("click", async () => {
        showError(null);
        state.engine = ALL_ENGINES.has(item.engine) ? item.engine : "v5-small";
        $("styleCaptionInput").value = item.style_caption || "";
        if (item.text) $("ttsTextInput").value = item.text;
        if (item.params && item.params.cfg_scale_tag !== undefined) {
          $("paramCfgTag").value = item.params.cfg_scale_tag;
        }
        if (item.params && item.params.codec_decoder && $("paramCodecDecoder")) {
          $("paramCodecDecoder").value = item.params.codec_decoder;
        }
        if (item.gender === "male" || item.gender === "female") {
          state.genderTab = item.gender;
          syncGenderUi();
        }

        if (item.saved_as_wav_ref) {
          state.voiceInputMode = "ref_file";
          syncEngineUi();
          await setReferenceFromLibrary(item.id);
          return;
        }

        if (
          item.ref_kind === "wav" ||
          item.ref_kind === "speaker_embed" ||
          item.ref_kind === "voice_gguf"
        ) {
          state.voiceInputMode = "ref_file";
          syncEngineUi();
          try {
            await restoreReferenceFromItem(item.id);
            $("refFileVoicePanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
          } catch (err) {
            showError(`参照ファイルの復元に失敗しました: ${err.message}`);
          }
          return;
        }

        state.voiceInputMode = "standard";
        syncEngineUi();
        if (supportsVoiceCaption(state.engine)) {
          $("voiceCaptionInput").value = item.voice_caption || "";
        } else {
          const srefStr = item.sref || "sref:12345";
          const parsed = parseSrefString(srefStr);
          if (parsed.entries.length > 1) {
            state.srefMode = "blend";
            state.blendRows = parsed.entries;
            $("srefBlendTemp").value = parsed.temp.toFixed(2);
            $("srefBlendTempVal").textContent = parsed.temp.toFixed(2);
            syncSrefModeTabs();
            renderBlendRows();
          } else {
            state.srefMode = "single";
            syncSrefModeTabs();
            if (parsed.entries.length === 1) {
              $("srefSingleSeed").value = parsed.entries[0].seed;
            }
            $("srefSingleTemp").value = parsed.temp.toFixed(2);
            $("srefSingleTempVal").textContent = parsed.temp.toFixed(2);
          }
          $("srefFinalInput").value = srefStr;
        }
      });

      const blendBtn = card.querySelector(".btn-lib-blend");
      if (blendBtn && srefEntries.length > 0) {
        blendBtn.addEventListener("click", () => addSeedsToBlend(srefEntries, item.engine));
      }

      const copyPathBtn = card.querySelector(".btn-copy-path");
      copyPathBtn.addEventListener("click", () => {
        if (blendBtn) blendBtn.blur();
        copyTextWithFeedback(item.wav_path, copyPathBtn, {
          copiedLabel: "コピー済み ✓",
          onError: (msg) => showError(msg),
        });
      });

      card.querySelector(".btn-edit").addEventListener("click", () => {
        $("editItemId").value = item.id;
        $("editName").value = item.name;
        $("editGender").value = item.gender;
        $("editMemo").value = item.memo || "";
        $("editModal").classList.remove("hidden");
      });

      card.querySelector(".btn-del").addEventListener("click", async () => {
        if (!confirm(`「${item.name}」のWAVと設定JSONを削除しますか？`)) return;
        await apiJson(`/api/library/${item.id}`, { method: "DELETE" });
        await loadLibrary();
      });

      list.appendChild(card);
    });
  }

  // ---------- Status & Settings Modal ----------
  async function refreshStatus() {
    try {
      const st = await apiJson("/api/system/status");
      if (st.gpu && st.gpu.available) {
        $("gpuStatusPill").textContent =
          `VRAM: ${st.gpu.memory_used_mb} / ${st.gpu.memory_total_mb} MiB`;
      } else {
        $("gpuStatusPill").textContent = "VRAM: N/A";
      }
      const conv = st.engine_status?.conversion;
      const active = st.engine_status?.active_engine;
      if (conv && conv.active) {
        $("engineStatusPill").textContent = `Embed変換中: ${conv.engine} (${conv.filename || ""})`;
      } else {
        $("engineStatusPill").textContent = active ? `ロード中: ${active}` : "Model: 未ロード";
      }

      const cur = st.engine_status?.engines?.[state.engine];
      if (cur && !cur.installed && cur.install_error) {
        showError(`エンジン未導入 (${state.engine}): ${cur.install_error}`);
      }
    } catch {
      // ignore transient poll errors
    }
  }

  function renderMonitoredProcesses() {
    const container = $("monitoredProcessList");
    container.innerHTML = "";
    state.monitoredProcessesDraft.forEach((procName, idx) => {
      const span = document.createElement("span");
      span.className = "monitored-chip";
      span.innerHTML = `${escapeHtml(procName)} <button type="button" title="削除">✕</button>`;
      span.querySelector("button").addEventListener("click", () => {
        state.monitoredProcessesDraft.splice(idx, 1);
        renderMonitoredProcesses();
        refreshGpuProcesses();
      });
      container.appendChild(span);
    });
  }

  async function refreshGpuProcesses() {
    const box = $("gpuProcessList");
    box.innerHTML = `<span class="hint">取得中...</span>`;
    try {
      const data = await apiJson("/api/system/gpu-processes");
      const procs = data.processes || [];
      if (procs.length === 0) {
        box.innerHTML = `<span class="hint">現在VRAMを占有しているプロセスは検出されませんでした。</span>`;
        return;
      }
      box.innerHTML = "";
      procs.forEach((p) => {
        const nameLower = (p.name || "").toLowerCase();
        const inDraft = state.monitoredProcessesDraft.some(
          (m) => m.toLowerCase() === nameLower || m.toLowerCase() === nameLower.replace(/\.exe$/, "")
        );
        const row = document.createElement("div");
        row.className = "gpu-proc-row";
        const vramText = p.used_vram_mb != null ? `${p.used_vram_mb} MiB` : "使用中";
        row.innerHTML = `
          <div>
            <strong>${escapeHtml(p.name)}</strong> (PID: ${p.pid})
            <span class="hint">· ${vramText} · ${escapeHtml(p.kind || "")}${p.is_self ? " · 自アプリ" : ""}</span>
          </div>
        `;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-xs " + (inDraft ? "btn-ghost" : "btn-secondary");
        if (p.is_self) {
          btn.textContent = "自アプリ(除外)";
          btn.disabled = true;
        } else if (inDraft) {
          btn.textContent = "監視中";
          btn.disabled = true;
        } else {
          btn.textContent = "＋監視対象に追加";
          btn.addEventListener("click", () => {
            if (!state.monitoredProcessesDraft.includes(p.name)) {
              state.monitoredProcessesDraft.push(p.name);
              renderMonitoredProcesses();
              refreshGpuProcesses();
            }
          });
        }
        row.appendChild(btn);
        box.appendChild(row);
      });
    } catch (err) {
      box.innerHTML = `<span class="hint">取得エラー: ${escapeHtml(err.message)}</span>`;
    }
  }

  function resolveSrefSplitMode(srefCfg) {
    const mode = srefCfg?.split_mode;
    if (mode === "off" || mode === "sentence" || mode === "long_110") return mode;
    return srefCfg?.client_sentence_split ? "sentence" : "off";
  }

  // ---------- PyTorch Assets & Sref Export ----------
  async function refreshPytorchAssets() {
    try {
      const data = await apiJson("/api/pytorch/assets");
      state.pytorchAssets = data;
      renderPytorchAssetStatus(data);
      renderSettingsPytorchAssets(data);
      const dl = data.download;
      if (dl && dl.status === "downloading" && !state.pytorchDlTimer) {
        state.pytorchDlTimer = setInterval(async () => {
          await refreshPytorchAssets();
          const st = state.pytorchAssets?.download?.status;
          if (st !== "downloading") {
            clearInterval(state.pytorchDlTimer);
            state.pytorchDlTimer = null;
          }
        }, 2000);
      }
    } catch {
      // ignore transient error
    }
  }

  function renderPytorchAssetStatus(data) {
    const textEl = $("pytorchAssetStatusText");
    const dlBtn = $("btnPytorchDownloadSelected");
    if (!textEl || !data) return;

    const mSel = $("pytorchModelSelect");
    const dSel = $("pytorchDecoderSelect");
    if (mSel && Array.isArray(data.models)) {
      Array.from(mSel.options).forEach((opt) => {
        const m = data.models.find((x) => x.id === opt.value);
        if (m) opt.textContent = `${m.cached ? "✓" : "⬇"} ${m.label}`;
      });
    }
    if (dSel && Array.isArray(data.decoders)) {
      Array.from(dSel.options).forEach((opt) => {
        const d = data.decoders.find((x) => x.id === opt.value);
        if (d) opt.textContent = `${d.cached ? "✓" : "⬇"} ${d.label}`;
      });
    }

    const dl = data.download || {};
    if (dl.status === "downloading") {
      textEl.textContent = `ダウンロード中: ${dl.message || dl.current_asset || ""}`;
      if (dlBtn) dlBtn.classList.add("hidden");
      return;
    }
    if (dl.status === "error") {
      textEl.textContent = `取得エラー: ${dl.error || dl.message}`;
    }

    const curModel = (data.models || []).find((m) => m.id === state.pytorchModel);
    const curDec = (data.decoders || []).find((d) => d.id === state.pytorchDecoder);
    const srefOk = Boolean(data.sref_v5?.cached);
    const missing = [];
    if (curModel && !curModel.cached) missing.push(`${curModel.id} (~${(curModel.approx_mb / 1024).toFixed(1)}GB)`);
    if (curDec && !curDec.cached) missing.push(`${curDec.id} (~${curDec.approx_mb}MB)`);
    if (!srefOk) missing.push(`sref_v5重み (~${data.sref_v5?.approx_mb || 102}MB)`);

    if (missing.length === 0) {
      textEl.textContent = `✓ キャッシュ済（${state.pytorchModel} / ${state.pytorchDecoder} / sref_v5）`;
      if (dlBtn) dlBtn.classList.add("hidden");
    } else {
      textEl.textContent = `未取得: ${missing.join(" / ")}`;
      if (dlBtn) {
        dlBtn.classList.remove("hidden");
        dlBtn.textContent = curModel && !curModel.cached
          ? `⬇ ${curModel.id} を取得`
          : curDec && !curDec.cached
          ? `⬇ ${curDec.id} を取得`
          : "⬇ sref_v5 重みを取得";
      }
    }
  }

  function renderSettingsPytorchAssets(data) {
    const box = $("cfgPytorchAssetList");
    if (!box || !data) return;
    const rows = [];
    (data.models || []).forEach((m) => {
      rows.push({ kind: "model", id: m.id, label: m.label, approx: `~${(m.approx_mb / 1024).toFixed(1)} GB`, cached: m.cached });
    });
    (data.decoders || []).forEach((d) => {
      rows.push({ kind: "decoder", id: d.id, label: d.label, approx: `~${d.approx_mb} MB`, cached: d.cached });
    });
    if (data.sref_v5) {
      rows.push({ kind: "sref", id: "sref_v5", label: "sref_v5 重み (P2_gmm + P3c + decoder_only)", approx: `~${data.sref_v5.approx_mb} MB`, cached: data.sref_v5.cached });
    }
    const dlBusy = data.download?.status === "downloading";
    box.innerHTML = "";
    rows.forEach((r) => {
      const div = document.createElement("div");
      div.className = "gpu-proc-row";
      div.innerHTML = `
        <div>
          <strong>${r.cached ? "✓" : "⬇"} ${escapeHtml(r.label)}</strong>
          <span class="hint">· ${escapeHtml(r.approx)}</span>
        </div>
      `;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-xs " + (r.cached ? "btn-ghost" : "btn-secondary");
      if (r.cached) {
        btn.textContent = "取得済";
        btn.disabled = true;
      } else {
        btn.textContent = dlBusy ? "処理中..." : "ダウンロード";
        btn.disabled = dlBusy;
        btn.addEventListener("click", async () => {
          await apiJson("/api/pytorch/download", {
            method: "POST",
            body: JSON.stringify({ kind: r.kind, asset_id: r.kind === "sref" ? null : r.id }),
          });
          await refreshPytorchAssets();
        });
      }
      div.appendChild(btn);
      box.appendChild(div);
    });
  }

  async function exportPytorchSref(setAsRef) {
    showError(null);
    const srefStr = $("srefFinalInput").value.trim();
    const srefErr = validateSrefForGenerate(srefStr);
    if (srefErr) {
      showError(srefErr);
      return;
    }
    const statusEl = $("pytorchSrefExportStatus");
    if (statusEl) statusEl.textContent = "sref → (32, 768) .speaker.safetensors を生成中（CPU）...";
    try {
      const res = await apiJson("/api/pytorch/sref/export", {
        method: "POST",
        body: JSON.stringify({
          sref: srefStr,
          prior_mode: state.pytorchSrefPrior,
          set_as_ref: Boolean(setAsRef),
        }),
      });
      if (setAsRef && res.ref) {
        await setLoadedReference(res.ref);
        if (statusEl) statusEl.textContent = `✓ ${res.filename} を参照ファイルにセットしました。`;
      } else if (res.download_url) {
        const a = document.createElement("a");
        a.href = res.download_url;
        a.download = res.filename || "sref.speaker.safetensors";
        document.body.appendChild(a);
        a.click();
        a.remove();
        if (statusEl) statusEl.textContent = `✓ ${res.filename} を保存しました（${res.num_tokens}×${res.speaker_dim} float32）。`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `エラー: ${err.message}`;
      showError(`.speaker.safetensors 出力エラー: ${err.message}`);
    }
  }

  async function openSettingsModal() {
    const cfg = await apiJson("/api/config");
    state.config = cfg;
    state.monitoredProcessesDraft = [...(cfg.vram_conflict_processes || [])];
    $("cfgAutoUnload").checked = !!cfg.auto_unload_on_switch;
    $("cfgWaitSec").value = cfg.vram_release_wait_sec ?? 0.8;
    const ptCfg = cfg.v5_pytorch || {};
    if ($("cfgPytorchModel")) $("cfgPytorchModel").value = ptCfg.model_id || "v5-small";
    if ($("cfgPytorchDecoder")) $("cfgPytorchDecoder").value = ptCfg.codec_decoder || "fast-24k";
    if ($("cfgPytorchPrecision")) $("cfgPytorchPrecision").value = ptCfg.model_precision || "bf16";
    if ($("cfgPytorchSrefPrior")) $("cfgPytorchSrefPrior").value = ptCfg.sref_prior || "p2_gmm_compat";
    if ($("cfgPytorchLowVram")) $("cfgPytorchLowVram").checked = Boolean(ptCfg.low_vram);
    if ($("cfgPytorchPeakHeadroom")) $("cfgPytorchPeakHeadroom").value = Number(ptCfg.peak_headroom_db ?? -1.0).toFixed(1);
    const srefCfg = cfg.sref || {};
    $("cfgSrefStripBrackets").checked = srefCfg.strip_outer_brackets !== false;
    $("cfgSrefAutoCleanRef").checked = srefCfg.auto_clean_ref_wav !== false;
    $("cfgSrefSplitMode").value = resolveSrefSplitMode(srefCfg);
    $("cfgSrefSentencePause").value = srefCfg.sentence_pause_sec ?? 0.30;
    $("cfgSrefStripPeriod").checked = Boolean(srefCfg.strip_trailing_period);
    $("cfgSrefDefaultDurScale").value = Number(srefCfg.default_duration_scale ?? 1.05).toFixed(2);
    $("cfgSrefTailGuard").checked = srefCfg.tail_guard_enabled !== false;
    $("cfgSrefKeepTail").checked = Boolean(srefCfg.keep_tail);
    const v5SrefCfg = cfg.v5_sref || {};
    $("cfgV5SrefStripBrackets").checked = v5SrefCfg.strip_outer_brackets !== false;
    $("cfgV5SrefAutoCleanRef").checked = v5SrefCfg.auto_clean_ref_wav !== false;
    $("cfgV5SrefAutoSplitMulti").checked = v5SrefCfg.auto_split_multi_sentence !== false;
    $("cfgV5SrefClientSplit").checked = Boolean(v5SrefCfg.client_sentence_split);
    $("cfgV5SrefDefaultDurScale").value = Number(v5SrefCfg.default_duration_scale ?? 1.05).toFixed(2);
    $("cfgV5SrefTailGuard").checked = v5SrefCfg.tail_guard_enabled !== false;
    $("cfgV5SrefKeepTail").checked = Boolean(v5SrefCfg.keep_tail);
    const pddCfg = cfg.v5_pdd4_gpu || {};
    if ($("cfgPddCodecDecoder")) {
      $("cfgPddCodecDecoder").value = pddCfg.codec_decoder || "w384-48k";
    }
    if ($("cfgPddDefaultDurScale")) {
      $("cfgPddDefaultDurScale").value = Number(pddCfg.default_duration_scale ?? 1.05).toFixed(2);
    }
    if ($("cfgPddAutoSplitMulti")) {
      $("cfgPddAutoSplitMulti").checked = pddCfg.auto_split_multi_sentence !== false;
    }
    if ($("cfgPddTailGuard")) {
      $("cfgPddTailGuard").checked = pddCfg.tail_guard_enabled !== false;
    }
    $("settingsFeedback").textContent = "";
    renderMonitoredProcesses();
    $("settingsModal").classList.remove("hidden");
    refreshGpuProcesses();
    refreshPytorchAssets();
  }

  // ---------- Event Wiring ----------
  async function init() {
    try {
      const cfg = await apiJson("/api/config");
      state.config = cfg;
      if (ALL_ENGINES.has(cfg.default_engine)) {
        state.engine = cfg.default_engine;
      } else {
        state.engine = "v5-small";
      }
      const ptCfg = cfg.v5_pytorch || {};
      state.pytorchModel = ptCfg.model_id || "v5-small";
      state.pytorchDecoder = ptCfg.codec_decoder || "fast-24k";
      state.pytorchPrecision = ptCfg.model_precision || "bf16";
      state.pytorchLowVram = Boolean(ptCfg.low_vram);
      state.pytorchSrefPrior = ptCfg.sref_prior || "p2_gmm_compat";
      if ($("pytorchModelSelect")) $("pytorchModelSelect").value = state.pytorchModel;
      if ($("pytorchDecoderSelect")) $("pytorchDecoderSelect").value = state.pytorchDecoder;
      if ($("pytorchPrecisionSelect")) $("pytorchPrecisionSelect").value = state.pytorchPrecision;
      if ($("pytorchLowVram")) $("pytorchLowVram").checked = state.pytorchLowVram;
      if ($("pytorchSrefPriorSelect")) $("pytorchSrefPriorSelect").value = state.pytorchSrefPrior;
    } catch {
      // keep defaults
    }

    syncGenderUi();
    syncEngineUi();
    syncSrefModeTabs();
    renderBlendRows();
    syncSrefPreview();
    $("voiceCaptionInput").value = buildVoiceCaptionFromChips();

    document.querySelectorAll("#genderTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.genderTab = btn.dataset.gender;
        syncGenderUi();
        if (state.genderTab === "male" || state.genderTab === "female") {
          $("voiceCaptionInput").value = buildVoiceCaptionFromChips();
        }
        loadLibrary();
      });
    });

    document.querySelectorAll("#engineSwitch .engine-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextEngine = btn.dataset.engine;
        state.engine = nextEngine;
        if (nextEngine === "v5-sref" && Number($("paramCfgTag").value) === 2.0) {
          $("paramCfgTag").value = "5.0";
        } else if (nextEngine === "v5-small" && Number($("paramCfgTag").value) === 5.0) {
          $("paramCfgTag").value = "2.0";
        }
        showError(null);
        syncEngineUi();
        refreshStatus();
      });
    });

    bindVoiceChips();

    // PyTorch selector bar controls
    const ptModelSel = $("pytorchModelSelect");
    if (ptModelSel) {
      ptModelSel.addEventListener("change", () => {
        state.pytorchModel = ptModelSel.value;
        const meta = PYTORCH_MODEL_META[state.pytorchModel];
        if (meta && meta.supportsSteps) $("paramSteps").value = String(meta.defaultSteps);
        syncEngineUi();
      });
    }
    const ptDecSel = $("pytorchDecoderSelect");
    if (ptDecSel) {
      ptDecSel.addEventListener("change", () => {
        state.pytorchDecoder = ptDecSel.value;
        syncEngineUi();
      });
    }
    const ptPrecSel = $("pytorchPrecisionSelect");
    if (ptPrecSel) {
      ptPrecSel.addEventListener("change", () => {
        state.pytorchPrecision = ptPrecSel.value;
        $("activeEngineBadge").textContent = engineBadgeLabel(state.engine);
      });
    }
    const ptLowVramCb = $("pytorchLowVram");
    if (ptLowVramCb) {
      ptLowVramCb.addEventListener("change", () => {
        state.pytorchLowVram = Boolean(ptLowVramCb.checked);
      });
    }
    const ptSrefPriorSel = $("pytorchSrefPriorSelect");
    if (ptSrefPriorSel) {
      ptSrefPriorSel.addEventListener("change", () => {
        state.pytorchSrefPrior = ptSrefPriorSel.value;
      });
    }
    const btnPtDl = $("btnPytorchDownloadSelected");
    if (btnPtDl) {
      btnPtDl.addEventListener("click", async () => {
        const data = state.pytorchAssets;
        const curModel = (data?.models || []).find((m) => m.id === state.pytorchModel);
        const curDec = (data?.decoders || []).find((d) => d.id === state.pytorchDecoder);
        let kind = "sref";
        let asset_id = null;
        if (curModel && !curModel.cached) {
          kind = "model";
          asset_id = curModel.id;
        } else if (curDec && !curDec.cached) {
          kind = "decoder";
          asset_id = curDec.id;
        }
        await apiJson("/api/pytorch/download", {
          method: "POST",
          body: JSON.stringify({ kind, asset_id }),
        });
        await refreshPytorchAssets();
      });
    }
    const btnRefPtAssets = $("btnRefreshPytorchAssets");
    if (btnRefPtAssets) {
      btnRefPtAssets.addEventListener("click", refreshPytorchAssets);
    }
    const btnExportSref = $("btnExportSrefEmbed");
    if (btnExportSref) {
      btnExportSref.addEventListener("click", () => exportPytorchSref(false));
    }
    const btnSetSrefRef = $("btnSetSrefAsRef");
    if (btnSetSrefRef) {
      btnSetSrefRef.addEventListener("click", () => exportPytorchSref(true));
    }

    // Voice input mode tabs & reference file upload
    document.querySelectorAll("#voiceInputModeTabs .subtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.voiceInputMode = btn.dataset.voiceMode || "standard";
        showError(null);
        syncVoiceModeUi();
      });
    });

    const refDropzone = $("refDropzone");
    const refFileInput = $("refFileInput");
    $("btnPickRefFile").addEventListener("click", (e) => {
      e.stopPropagation();
      refFileInput.click();
    });
    const browseLocalRefBtn = $("btnBrowseLocalRefFile");
    if (browseLocalRefBtn) {
      browseLocalRefBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        browseLocalReferenceFile();
      });
    }
    refDropzone.addEventListener("click", () => refFileInput.click());
    refDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        refFileInput.click();
      }
    });
    refFileInput.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) uploadReferenceFile(f);
      e.target.value = "";
    });
    ["dragenter", "dragover"].forEach((evName) => {
      refDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        refDropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      refDropzone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        refDropzone.classList.remove("dragover");
      });
    });
    refDropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) uploadReferenceFile(f);
    });
    $("btnClearRefFile").addEventListener("click", () => clearReferenceFile());
    $("btnSwitchToV5FromRef").addEventListener("click", () => {
      state.engine = "v5-small";
      showError(null);
      syncEngineUi();
      refreshStatus();
    });

    // Style presets
    document.querySelectorAll("#stylePresets .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("styleCaptionInput").value = btn.dataset.style;
      });
    });
    $("btnClearStyle").addEventListener("click", () => {
      $("styleCaptionInput").value = "";
    });

    // Text presets & v5 tags
    const studioCopyBtn = $("btnStudioCopyText");
    if (studioCopyBtn) {
      studioCopyBtn.addEventListener("click", () => {
        copyTextWithFeedback($("ttsTextInput").value, studioCopyBtn);
      });
    }
    document.querySelectorAll(".preset-text-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("ttsTextInput").value = btn.dataset.text;
      });
    });
    document.querySelectorAll("#v5InlineTagRow .chip-tag").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ta = $("ttsTextInput");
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

    // Sref controls
    document.querySelectorAll("#srefModeTabs .subtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.srefMode = btn.dataset.srefMode;
        syncSrefModeTabs();
        syncSrefPreview();
      });
    });
    $("srefSingleSeed").addEventListener("input", syncSrefPreview);
    $("btnRandomSeed").addEventListener("click", () => {
      $("srefSingleSeed").value = randomIntSeed();
      syncSrefPreview();
    });
    $("srefSingleTemp").addEventListener("input", () => {
      $("srefSingleTempVal").textContent = Number($("srefSingleTemp").value).toFixed(2);
      syncSrefPreview();
    });
    $("srefBlendTemp").addEventListener("input", () => {
      $("srefBlendTempVal").textContent = Number($("srefBlendTemp").value).toFixed(2);
      syncSrefPreview();
    });
    $("gachaTemp").addEventListener("input", () => {
      $("gachaTempVal").textContent = Number($("gachaTemp").value).toFixed(2);
    });
    $("btnAddBlendRow").addEventListener("click", () => {
      if (state.blendRows.length >= 8) return;
      state.blendRows.push({ seed: randomIntSeed(), weight: 0.5 });
      renderBlendRows();
      syncSrefPreview();
    });
    $("btnNormalizeBlend").addEventListener("click", () => {
      const n = state.blendRows.length || 1;
      const w = Number((1.0 / n).toFixed(2));
      state.blendRows.forEach((r) => (r.weight = w));
      renderBlendRows();
      syncSrefPreview();
    });

    // Generate & Gacha
    $("btnGenerate").addEventListener("click", runSingleGenerate);
    $("btnStartGacha").addEventListener("click", runGacha);
    $("btnStopGacha").addEventListener("click", () => {
      if (state.gachaAbort) state.gachaAbort.abort();
    });

    // Save to library
    $("saveLibraryForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.currentGen) return;
      try {
        const res = await apiJson("/api/library", {
          method: "POST",
          body: JSON.stringify({
            generation_id: state.currentGen.generation_id,
            name: $("saveName").value,
            gender: $("saveGender").value,
            favorite: $("saveFavorite").checked,
            memo: $("saveMemo").value,
          }),
        });
        $("saveFeedback").textContent = `保存完了: ${res.item.wav_file}`;
        await loadLibrary();
      } catch (err) {
        showError(`ライブラリ保存エラー: ${err.message}`);
      }
    });

    // Library search & refresh
    $("librarySearchInput").addEventListener("input", () => loadLibrary());
    $("btnRefreshLibrary").addEventListener("click", () => loadLibrary());

    // Unload VRAM
    $("btnUnloadVram").addEventListener("click", async () => {
      await apiJson("/api/engines/unload", { method: "POST" });
      await refreshStatus();
    });

    // Settings modal
    $("btnOpenSettings").addEventListener("click", openSettingsModal);
    $("btnCloseSettings").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
    $("btnCancelSettings").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
    $("btnRefreshGpuProcs").addEventListener("click", refreshGpuProcesses);
    $("btnAddMonitoredProcess").addEventListener("click", () => {
      const val = $("newMonitoredProcess").value.trim();
      if (!val) return;
      if (!state.monitoredProcessesDraft.includes(val)) {
        state.monitoredProcessesDraft.push(val);
        renderMonitoredProcesses();
        refreshGpuProcesses();
      }
      $("newMonitoredProcess").value = "";
    });
    $("btnSaveSettings").addEventListener("click", async () => {
      try {
        const pauseVal = parseFloat($("cfgSrefSentencePause").value || "0.30");
        const srefDurVal = parseFloat($("cfgSrefDefaultDurScale").value || "1.05");
        const v5DurVal = parseFloat($("cfgV5SrefDefaultDurScale").value || "1.05");
        const pddDurVal = parseFloat($("cfgPddDefaultDurScale")?.value || "1.05");
        const clampDur = (v) => (Number.isFinite(v) ? Math.max(1.0, Math.min(1.15, Number(v.toFixed(2)))) : 1.05);
        const srefSplitMode = $("cfgSrefSplitMode").value || "off";
        const pddDecoder = $("cfgPddCodecDecoder")?.value || "w384-48k";
        const pddAutoSplit = $("cfgPddAutoSplitMulti") ? $("cfgPddAutoSplitMulti").checked : true;
        const pddTailGuard = $("cfgPddTailGuard") ? $("cfgPddTailGuard").checked : true;
        const pddPatch = {
          codec_decoder: pddDecoder,
          default_duration_scale: clampDur(pddDurVal),
          auto_split_multi_sentence: pddAutoSplit,
          tail_guard_enabled: pddTailGuard,
        };
        const updated = await apiJson("/api/config", {
          method: "PATCH",
          body: JSON.stringify({
            vram_conflict_processes: state.monitoredProcessesDraft,
            auto_unload_on_switch: $("cfgAutoUnload").checked,
            vram_release_wait_sec: parseFloat($("cfgWaitSec").value || "0.8"),
            sref: {
              strip_outer_brackets: $("cfgSrefStripBrackets").checked,
              auto_clean_ref_wav: $("cfgSrefAutoCleanRef").checked,
              split_mode: srefSplitMode,
              client_sentence_split: srefSplitMode === "sentence",
              sentence_pause_sec: Number.isFinite(pauseVal) ? Math.max(0, Math.min(2.0, pauseVal)) : 0.30,
              strip_trailing_period: $("cfgSrefStripPeriod").checked,
              default_duration_scale: clampDur(srefDurVal),
              tail_guard_enabled: $("cfgSrefTailGuard").checked,
              keep_tail: $("cfgSrefKeepTail").checked,
            },
            v5_sref: {
              strip_outer_brackets: $("cfgV5SrefStripBrackets").checked,
              auto_clean_ref_wav: $("cfgV5SrefAutoCleanRef").checked,
              auto_split_multi_sentence: $("cfgV5SrefAutoSplitMulti").checked,
              client_sentence_split: $("cfgV5SrefClientSplit").checked,
              default_duration_scale: clampDur(v5DurVal),
              tail_guard_enabled: $("cfgV5SrefTailGuard").checked,
              keep_tail: $("cfgV5SrefKeepTail").checked,
            },
            v5_pytorch: {
              model_id: $("cfgPytorchModel")?.value || "v5-small",
              codec_decoder: $("cfgPytorchDecoder")?.value || "fast-24k",
              model_precision: $("cfgPytorchPrecision")?.value || "bf16",
              sref_prior: $("cfgPytorchSrefPrior")?.value || "p2_gmm_compat",
              low_vram: Boolean($("cfgPytorchLowVram")?.checked),
              peak_headroom_db: Number.isFinite(parseFloat($("cfgPytorchPeakHeadroom")?.value))
                ? Math.max(-6.0, Math.min(0.0, parseFloat($("cfgPytorchPeakHeadroom").value)))
                : -1.0,
            },
            v5_pdd4_gpu: pddPatch,
            v5_pdd4_cpu: pddPatch,
            v5_pdd2_gpu: pddPatch,
            v5_pdd2_cpu: pddPatch,
          }),
        });
        state.config = updated;
        if (updated.v5_pytorch) {
          state.pytorchModel = updated.v5_pytorch.model_id;
          state.pytorchDecoder = updated.v5_pytorch.codec_decoder;
          state.pytorchPrecision = updated.v5_pytorch.model_precision;
          state.pytorchLowVram = Boolean(updated.v5_pytorch.low_vram);
          state.pytorchSrefPrior = updated.v5_pytorch.sref_prior;
          if ($("pytorchModelSelect")) $("pytorchModelSelect").value = state.pytorchModel;
          if ($("pytorchDecoderSelect")) $("pytorchDecoderSelect").value = state.pytorchDecoder;
          if ($("pytorchPrecisionSelect")) $("pytorchPrecisionSelect").value = state.pytorchPrecision;
          if ($("pytorchLowVram")) $("pytorchLowVram").checked = state.pytorchLowVram;
          if ($("pytorchSrefPriorSelect")) $("pytorchSrefPriorSelect").value = state.pytorchSrefPrior;
        }
        if ($("paramCodecDecoder") && isPddEngine(state.engine)) {
          $("paramCodecDecoder").value = pddDecoder;
        }
        if (typeof window.KoeSeedBatchSyncConfig === "function") {
          window.KoeSeedBatchSyncConfig(updated);
        }
        $("settingsFeedback").textContent = "config.json に保存しました ✓";
        setTimeout(() => $("settingsModal").classList.add("hidden"), 500);
      } catch (err) {
        $("settingsFeedback").textContent = `保存エラー: ${err.message}`;
      }
    });

    // Edit modal
    $("btnCloseEdit").addEventListener("click", () => $("editModal").classList.add("hidden"));
    $("btnCancelEdit").addEventListener("click", () => $("editModal").classList.add("hidden"));
    $("btnSaveEdit").addEventListener("click", async () => {
      const id = $("editItemId").value;
      await apiJson(`/api/library/${id}`, {
        method: "PATCH",
        body: JSON.stringify({
          name: $("editName").value,
          gender: $("editGender").value,
          memo: $("editMemo").value,
        }),
      });
      $("editModal").classList.add("hidden");
      await loadLibrary();
    });

    await refreshStatus();
    await loadLibrary();
    setInterval(refreshStatus, 8000);
  }

  window.KoeSeedShared = {
    apiJson,
    escapeHtml,
    randomIntSeed,
    copyTextWithFeedback,
    openStudioWithReference,
    ensureVramReadyBeforeInference,
    refreshStatus,
    loadLibrary,
    loadAllLibrary,
    getLibraryItems: () => state.allLibraryItems || [],
  };

  document.addEventListener("DOMContentLoaded", init);
})();
