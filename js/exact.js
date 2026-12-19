/* ==========================================================================
   Craftclue — Handcrafted Living Word Game
   Server-Protected Mode (when served via server.py):
     - Secret answers & full 70,075+ clue pool stay 100% server-side!
     - Returning visitors remembered via signed cookie / hashed IP + Login!
   Standalone Mode (when opened directly as index.html via file://):
     - Plays smoothly offline with local clues & saved browser history!
   ========================================================================== */
(function (global) {
  "use strict";

  const Words = global.Tokenle.words;
  const Eval = global.Tokenle.evaluator;

  const STORAGE_KEY = "craftclue_studio_v5";

  const THEMES = [
    { id: "paper", label: "Sunlit Paper", meta: "#f5efe3" },
    { id: "espresso", label: "Warm Espresso", meta: "#1a1512" },
    { id: "arcade", label: "Twilight Plum", meta: "#221833" }
  ];

  const DOMAINS = [
    { id: "all", color: "#c8553d", name: "All Fields (World Mix)", short: "All Fields" },
    { id: "ai", color: "#3d6b4f", name: "AI & Machine Learning", short: "AI & ML" },
    { id: "python", color: "#47789e", name: "Python & Software", short: "Python" },
    { id: "cyber", color: "#5e548e", name: "Cybersecurity & Net", short: "Cyber" },
    { id: "physics", color: "#c98a1f", name: "Physics & Optics", short: "Physics" },
    { id: "chemistry", color: "#2d8c7f", name: "Chemistry & Elements", short: "Chemistry" },
    { id: "space", color: "#495a8f", name: "Astronomy & Space", short: "Space" },
    { id: "biology", color: "#598944", name: "Biology & Ecology", short: "Biology" },
    { id: "medical", color: "#b5525c", name: "Medicine & Anatomy", short: "Medical" },
    { id: "math", color: "#7f5b44", name: "Math & Logic", short: "Math" },
    { id: "engineering", color: "#68737d", name: "Engineering & Robotics", short: "Engineering" },
    { id: "finance", color: "#3d7a5a", name: "Finance & Economics", short: "Finance" },
    { id: "law", color: "#8c6d46", name: "Law & Civics", short: "Law & Civics" },
    { id: "history", color: "#9c5f3f", name: "World History", short: "History" },
    { id: "geo", color: "#3b7e8c", name: "Geography & Nations", short: "Geography" },
    { id: "psych", color: "#8b5c7e", name: "Psychology & Mind", short: "Psychology" },
    { id: "literature", color: "#7a4e48", name: "Literature & Language", short: "Literature" },
    { id: "arts", color: "#c8553d", name: "Visual Arts & Design", short: "Arts" },
    { id: "music", color: "#b8742a", name: "Music & Sound", short: "Music" },
    { id: "sports", color: "#4a7a42", name: "Sports & Games", short: "Sports" },
    { id: "food", color: "#c46b38", name: "Food & Everyday Life", short: "Food & Life" }
  ];

  const DOMAIN_MAP = {};
  DOMAINS.forEach(function (d) { DOMAIN_MAP[d.id] = d; });

  const LENGTH_OPTIONS = [
    { id: "4", label: "4", sub: "short" },
    { id: "5", label: "5", sub: "classic" },
    { id: "6", label: "6", sub: "medium" },
    { id: "7", label: "7", sub: "long" },
    { id: "8", label: "8", sub: "expert" },
    { id: "random", label: "Any", sub: "4–8 mix" }
  ];

  const GAME_MODES = [
    { id: "clue", title: "Clue Mode", desc: "Read a question above the grid." },
    { id: "pure", title: "Pure Grid", desc: "Hide clue until you ask for it." },
    { id: "smart", title: "Smart Coach", desc: "Adapts to your weakest fields." },
    { id: "speed", title: "90s Blitz", desc: "Solve as many before time runs out." }
  ];

  /* ---------------- Local Dataset (only populated in offline file:// mode) ---------------- */
  const TAG_REMAP = { science: ["physics", "chemistry", "space", "biology"], arts: ["arts"] };
  function normalizeDomain(rawDom, word) {
    if (DOMAIN_MAP[rawDom] && rawDom !== "all") return rawDom;
    if (rawDom === "science") {
      if (["ORBIT", "SOLAR", "LUNAR", "STARS", "COMET", "EARTH", "VENUS", "PLUTO", "SPACE"].indexOf(word) !== -1) return "space";
      if (["ATOMS", "ARGON", "XENON", "BORON", "ACIDS", "BASES", "METAL", "STEEL", "OZONE"].indexOf(word) !== -1) return "chemistry";
      return "physics";
    }
    return "geo";
  }

  function expandTags(primary, rawTags, word) {
    const out = new Set([primary]);
    (Array.isArray(rawTags) ? rawTags : []).forEach(function (t) {
      if (DOMAIN_MAP[t] && t !== "all") out.add(t);
      else if (TAG_REMAP[t]) TAG_REMAP[t].forEach(function (m) { out.add(m); });
    });
    if (["PIANO", "TEMPO", "SONGS", "OPERA", "VOICE", "AUDIO", "SOUND"].indexOf(word) !== -1) out.add("music");
    if (["SPORT", "MATCH", "GOALS", "ARENA", "TRACK", "PITCH", "MEDAL", "PRIZE", "RIVAL", "SQUAD", "COACH", "CHESS"].indexOf(word) !== -1) out.add("sports");
    if (["BREAD", "APPLE", "MANGO", "HONEY", "SPICE", "PASTA", "PIZZA"].indexOf(word) !== -1) out.add("food");
    if (["NOVEL", "PROSE", "VERSE", "RHYME", "DRAMA", "STAGE"].indexOf(word) !== -1) out.add("literature");
    if (["COURT", "JUDGE", "TRIAL", "JUROR", "CRIME", "THEFT", "FRAUD", "RULES", "RIGHT", "CIVIC", "VOTES", "CANON", "EDICT"].indexOf(word) !== -1) out.add("law");
    if (["STACK", "QUEUE", "CACHE", "FETCH", "DEBUG", "BUILD"].indexOf(word) !== -1) out.add("cyber");
    if (["SOLVE", "MODEL", "TRAIN"].indexOf(word) !== -1) out.add("ai");
    return Array.from(out);
  }

  const DATASET = [];
  const WORD_INDEX = new Map();
  const VALID_5_SET = new Set();

  if (Words && Words.VALID_WORD_SET) {
    Words.VALID_WORD_SET.forEach(function (w) { if (/^[A-Z]{5}$/.test(w)) VALID_5_SET.add(w); });
  }

  function ingestRows(rows) {
    if (!Array.isArray(rows)) return 0;
    let added = 0;
    for (let idx = 0; idx < rows.length; idx++) {
      const item = rows[idx];
      const word = String((item && item.word) || "").toUpperCase().trim();
      if (!/^[A-Z]{4,8}$/.test(word)) continue;
      if (word.length === 5) VALID_5_SET.add(word);
      if (WORD_INDEX.has(word) || !item.q || item.q === "invalid") continue;
      const dom = normalizeDomain(item.domain, word);
      const vowels = (word.match(/[AEIOU]/g) || []).length;
      const autoHint = word.length + " letters, " + vowels + " vowel" + (vowels === 1 ? "" : "s") + ", starts with \"" + word[0] + "\".";
      const est = Number(item.est);
      const entry = {
        word: word,
        len: word.length,
        domain: dom,
        tags: expandTags(dom, item.tags, word),
        difficulty: item.difficulty === 3 ? 3 : item.difficulty === 2 ? 2 : 1,
        est: !isNaN(est) && est >= 1 && est <= 6 ? est : (1.8 + 0.85 * ((item.difficulty || 1) - 1) + 0.25 * (word.length - 4)),
        q: String(item.q),
        def: String(item.def || ""),
        hint: String(item.hint || autoHint),
        code: item.code ? String(item.code) : ""
      };
      WORD_INDEX.set(word, entry);
      DATASET.push(entry);
      added++;
    }
    return added;
  }

  ingestRows(
    []
      .concat(Array.isArray(global.TOKENLE_DATASET_A) ? global.TOKENLE_DATASET_A : [])
      .concat(Array.isArray(global.TOKENLE_DATASET_B) ? global.TOKENLE_DATASET_B : [])
      .concat(Array.isArray(global.TOKENLE_DATASET_C) ? global.TOKENLE_DATASET_C : [])
      .concat(Array.isArray(global.TOKENLE_DATASET_D) ? global.TOKENLE_DATASET_D : [])
      .concat(Array.isArray(global.TOKENLE_DATASET_WIKI) ? global.TOKENLE_DATASET_WIKI : [])
      .concat(Array.isArray(global.TOKENLE_DATASET_MASSIVE) ? global.TOKENLE_DATASET_MASSIVE : [])
  );

  // Pre-index offline counts for instant UI updates
  function getFilteredPool(domainId, lengthOpt) {
    let pool = DATASET;
    if (domainId && domainId !== "all") pool = pool.filter(function (d) { return d.tags.indexOf(domainId) !== -1; });
    if (lengthOpt && lengthOpt !== "random") {
      const tLen = Number(lengthOpt);
      const byLen = pool.filter(function (d) { return d.len === tLen; });
      if (byLen.length) return byLen;
    }
    return pool.length ? pool : DATASET;
  }

  function exactMatchCount(domainId, lengthOpt) {
    const srcCounts = ui.serverMode ? ui.serverCounts : (ui.pagesCounts || ui.serverCounts);
    if (srcCounts && srcCounts[domainId]) {
      return srcCounts[domainId][lengthOpt] || 0;
    }
    return DATASET.filter(function (d) {
      const domOk = !domainId || domainId === "all" || d.tags.indexOf(domainId) !== -1;
      const lenOk = !lengthOpt || lengthOpt === "random" || d.len === Number(lengthOpt);
      return domOk && lenOk;
    }).length;
  }

  function totalClueLabel() {
    const tot = ui.serverMode ? ui.serverTotal : (ui.pagesTotal || DATASET.length);
    return (tot || DATASET.length).toLocaleString();
  }

  /* ---------------- Icons ---------------- */
  function svg(paths, size) {
    const s = size || 17;
    return '<svg width="' + s + '" height="' + s + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths + "</svg>";
  }
  const I = {
    menu: function () { return svg('<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="15" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/>', 17); },
    close: function () { return svg('<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>', 18); },
    chart: function () { return svg('<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>', 16); },
    refresh: function () { return svg('<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>', 15); },
    back: function () { return svg('<path d="M21 4H8l-7 8 7 8h13a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2z"/><line x1="18" y1="9" x2="12" y2="15"/><line x1="12" y1="9" x2="18" y2="15"/>', 18); },
    copy: function () { return svg('<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>', 15); },
    check: function () { return svg('<polyline points="20 6 9 17 4 12"/>', 15); },
    soundOn: function () { return svg('<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>', 15); },
    soundOff: function () { return svg('<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/>', 15); }
  };

  const KEY_ROWS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["ENTER", "Z", "X", "C", "V", "B", "N", "M", "BACK"]
  ];

  /* ---------------- Persistent State (with light obfuscated localStorage envelope) ---------------- */
  function defaultBetaMap(val) {
    const out = {};
    DOMAINS.forEach(function (d) { if (d.id !== "all") out[d.id] = val; });
    return out;
  }

  function defaultSaved() {
    return {
      theme: "paper",
      domain: "all",
      lengthOpt: "5",
      mode: "clue",
      strict5: true,
      colorblind: false,
      sound: true,
      stats: {
        played: 0, won: 0, streak: 0, maxStreak: 0,
        dist: [0, 0, 0, 0, 0, 0],
        unlocked: [],
        domainAlpha: defaultBetaMap(1.0),
        domainBeta: defaultBetaMap(1.0),
        domainAttempts: defaultBetaMap(0)
      },
      history: []
    };
  }

  function encodeLocal(obj) {
    try { return btoa(unescape(encodeURIComponent(JSON.stringify(obj)))); }
    catch (_e) { return JSON.stringify(obj); }
  }
  function decodeLocal(str) {
    try { return JSON.parse(decodeURIComponent(escape(atob(str)))); }
    catch (_e) {
      try { return JSON.parse(str); } catch (_e2) { return null; }
    }
  }

  function loadSaved() {
    try {
      const raw = global.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const p = decodeLocal(raw);
        const b = defaultSaved();
        if (p && typeof p === "object") {
          b.theme = ["paper", "espresso", "arcade"].indexOf(p.theme) !== -1 ? p.theme : "paper";
          b.domain = DOMAIN_MAP[p.domain] ? p.domain : "all";
          b.lengthOpt = ["4", "5", "6", "7", "8", "random"].indexOf(String(p.lengthOpt)) !== -1 ? String(p.lengthOpt) : "5";
          b.mode = ["clue", "pure", "smart", "speed"].indexOf(p.mode) !== -1 ? p.mode : "clue";
          b.strict5 = p.strict5 !== false;
          b.colorblind = Boolean(p.colorblind);
          b.sound = p.sound !== false;
          if (p.stats) Object.assign(b.stats, p.stats);
          if (Array.isArray(p.history)) b.history = p.history.slice(0, 30);
        }
        return b;
      }
    } catch (_e) { /* ignore */ }
    return defaultSaved();
  }

  function saveState() {
    try {
      global.localStorage.setItem(STORAGE_KEY, encodeLocal(saved));
      if (!ui.serverMode && ui.user && !ui.user.isGuest && ui.user.username) {
        const usersRaw = global.localStorage.getItem("craftclue_users_v1");
        const users = usersRaw ? decodeLocal(usersRaw) || {} : {};
        if (users[ui.user.username]) {
          users[ui.user.username].saved = saved;
          global.localStorage.setItem("craftclue_users_v1", encodeLocal(users));
        }
      }
    } catch (_e) { /* ignore */ }
  }

  async function hashLocalPass(salt, password) {
    const raw = salt + "::" + password;
    if (global.crypto && global.crypto.subtle) {
      const buf = new TextEncoder().encode(raw);
      const digest = await global.crypto.subtle.digest("SHA-256", buf);
      return Array.from(new Uint8Array(digest)).map(function (b) { return b.toString(16).padStart(2, "0"); }).join("");
    }
    let h = 2166136261;
    for (let i = 0; i < raw.length; i++) { h ^= raw.charCodeAt(i); h = Math.imul(h, 16777619); }
    return (h >>> 0).toString(16);
  }

  function restoreLocalSession() {
    try {
      const activeUser = global.localStorage.getItem("craftclue_active_user_v1");
      if (activeUser && /^[a-zA-Z0-9_]{3,24}$/.test(activeUser)) {
        const users = decodeLocal(global.localStorage.getItem("craftclue_users_v1") || "") || {};
        if (users[activeUser]) {
          ui.user = { username: activeUser, isGuest: false };
          if (users[activeUser].saved) { saved = Object.assign(defaultSaved(), users[activeUser].saved); }
        }
      }
    } catch (_e) { /* ignore */ }
  }

  let saved = loadSaved();
  restoreLocalSession();

  /* ---------------- Transient UI State ---------------- */
  const ui = {
    screen: "intro",
    serverMode: false,
    serverTotal: 0,
    serverCounts: null,
    user: { username: "Guest", isGuest: true },
    authTab: "login", // "login" | "register"
    authError: "",
    current: null, // In serverMode: NO answer word present until won/lost!
    roundId: null,
    modelReason: "",
    guesses: [],
    evalRows: [], // server-computed evals per row
    keyStates: {},
    revealedHint: "",
    revealedFirstLetter: "",
    revealedAnswer: "",
    revealedDef: "",
    currentGuess: "",
    status: "playing",
    isRevealing: false,
    hintStep: 0,
    pureRevealed: false,
    drawerOpen: false,
    modalMode: null, // null | "stats" | "auth"
    modalTab: "result", // "result" | "domains" | "history"
    copied: false,
    resetArmed: false,
    winRowIndex: -1,
    recentWords: [],
    speed: { active: false, left: 90, solved: 0, timerId: null, nextId: null }
  };

  /* ---------------- Soft Wooden Web Audio ---------------- */
  let audioCtx = null;
  function tone(freq, dur, type, vol) {
    if (!saved.sound) return;
    try {
      const Ctx = global.AudioContext || global.webkitAudioContext;
      if (!Ctx) return;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended") audioCtx.resume();
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = type || "sine";
      osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
      gain.gain.setValueAtTime(vol || 0.03, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + dur);
      osc.connect(gain); gain.connect(audioCtx.destination);
      osc.start(); osc.stop(audioCtx.currentTime + dur);
    } catch (_e) { /* silent */ }
  }
  const sfx = {
    key: function () { tone(290 + Math.random() * 55, 0.045, "triangle", 0.026); },
    del: function () { tone(210, 0.05, "triangle", 0.024); },
    click: function () { tone(360, 0.04, "sine", 0.022); },
    flip: function (kind) {
      if (kind === "correct") tone(523.25, 0.13, "sine", 0.038);
      else if (kind === "present") tone(392.0, 0.10, "sine", 0.028);
      else tone(196.0, 0.08, "triangle", 0.02);
    },
    err: function () { tone(155, 0.11, "triangle", 0.04); setTimeout(function () { tone(128, 0.15, "triangle", 0.035); }, 80); },
    win: function () { [392, 493.88, 587.33, 783.99].forEach(function (f, i) { setTimeout(function () { tone(f, 0.24, "sine", 0.04); }, i * 85); }); },
    lose: function () { tone(293.66, 0.18, "triangle", 0.035); setTimeout(function () { tone(220.0, 0.30, "triangle", 0.032); }, 150); }
  };

  /* ---------------- Living Background Canvas (pauses when tab hidden!) ---------------- */
  const $bgCanvas = document.getElementById("bg-canvas");
  const $fxCanvas = document.getElementById("fx-canvas");
  const bgCtx = $bgCanvas ? $bgCanvas.getContext("2d") : null;
  const fxCtx = $fxCanvas ? $fxCanvas.getContext("2d") : null;
  const reducedMotion = function () { return global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches; };

  const bgState = { w: 1280, h: 800, mx: 0, my: 0, tiles: [], motes: [], fx: [], pulse: 0, rafId: null };

  function getCssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (v && v.trim()) || fallback;
  }

  function resizeCanvases() {
    const dpr = Math.min(global.devicePixelRatio || 1, 2);
    bgState.w = global.innerWidth; bgState.h = global.innerHeight;
    if ($bgCanvas) { $bgCanvas.width = Math.floor(bgState.w * dpr); $bgCanvas.height = Math.floor(bgState.h * dpr); if (bgCtx) bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    if ($fxCanvas) { $fxCanvas.width = Math.floor(bgState.w * dpr); $fxCanvas.height = Math.floor(bgState.h * dpr); if (fxCtx) fxCtx.setTransform(dpr, 0, 0, dpr, 0, 0); }
  }

  function initLivingBg() {
    resizeCanvases();
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    bgState.tiles = Array.from({ length: 16 }, function (_, idx) {
      return {
        x: Math.random() * bgState.w, y: Math.random() * bgState.h,
        vx: (Math.random() - 0.5) * 0.2, vy: -0.14 - Math.random() * 0.24,
        size: 28 + Math.random() * 42, rot: Math.random() * Math.PI * 2,
        vr: (Math.random() - 0.5) * 0.004, depth: 0.35 + (idx % 3) * 0.35,
        letter: alphabet[Math.floor(Math.random() * alphabet.length)]
      };
    });
    bgState.motes = Array.from({ length: 22 }, function (_, idx) {
      return { x: Math.random() * bgState.w, y: Math.random() * bgState.h, r: 2 + Math.random() * 4, vx: (Math.random() - 0.5) * 0.14, vy: -0.08 - Math.random() * 0.18, colorIdx: idx % 3, phase: Math.random() * Math.PI * 2 };
    });

    let t = 0;
    function tick() {
      if (document.hidden) { bgState.rafId = null; return; }
      t += 0.016;
      if (bgCtx) {
        bgCtx.clearRect(0, 0, bgState.w, bgState.h);
        const tf = getCssVar("--canvas-tile", "rgba(128,110,86,0.09)");
        const ts = getCssVar("--canvas-tile-stroke", "rgba(93,84,72,0.13)");
        const tt = getCssVar("--canvas-tile-text", "rgba(61,52,41,0.14)");
        const mc = [getCssVar("--canvas-mote-a", "rgba(200,85,61,0.18)"), getCssVar("--canvas-mote-b", "rgba(61,107,79,0.18)"), getCssVar("--canvas-mote-c", "rgba(217,155,38,0.22)")];

        if (bgState.pulse > 0.01) {
          bgCtx.save(); bgCtx.beginPath();
          bgCtx.arc(bgState.w * 0.5, bgState.h * 0.45, (1 - bgState.pulse) * Math.max(bgState.w, bgState.h) * 0.72, 0, Math.PI * 2);
          bgCtx.strokeStyle = mc[1]; bgCtx.globalAlpha = bgState.pulse * 0.65; bgCtx.lineWidth = 16 * bgState.pulse; bgCtx.stroke(); bgCtx.restore();
          bgState.pulse *= 0.94;
        }
        bgState.motes.forEach(function (m) {
          if (!reducedMotion()) {
            m.x += m.vx + Math.sin(t + m.phase) * 0.09; m.y += m.vy;
            if (m.y < -20) { m.y = bgState.h + 20; m.x = Math.random() * bgState.w; }
          }
          bgCtx.beginPath(); bgCtx.arc(m.x + bgState.mx * 10, m.y + bgState.my * 10, m.r, 0, Math.PI * 2); bgCtx.fillStyle = mc[m.colorIdx]; bgCtx.fill();
        });
        bgState.tiles.forEach(function (tile) {
          if (!reducedMotion()) {
            tile.x += tile.vx; tile.y += tile.vy; tile.rot += tile.vr;
            if (tile.y < -90) { tile.y = bgState.h + 70; tile.x = Math.random() * bgState.w; }
            if (tile.x < -90) tile.x = bgState.w + 70; if (tile.x > bgState.w + 90) tile.x = -70;
          }
          const px = tile.x + bgState.mx * 24 * tile.depth, py = tile.y + bgState.my * 18 * tile.depth, s = tile.size, r = s * 0.18;
          bgCtx.save(); bgCtx.translate(px, py); bgCtx.rotate(tile.rot);
          bgCtx.beginPath(); bgCtx.moveTo(-s / 2 + r, -s / 2);
          bgCtx.arcTo(s / 2, -s / 2, s / 2, s / 2, r); bgCtx.arcTo(s / 2, s / 2, -s / 2, s / 2, r);
          bgCtx.arcTo(-s / 2, s / 2, -s / 2, -s / 2, r); bgCtx.arcTo(-s / 2, -s / 2, s / 2, -s / 2, r); bgCtx.closePath();
          bgCtx.fillStyle = tf; bgCtx.fill(); bgCtx.strokeStyle = ts; bgCtx.lineWidth = 1.25; bgCtx.stroke();
          bgCtx.fillStyle = tt; bgCtx.font = "800 " + Math.round(s * 0.46) + "px Fraunces, Georgia, serif"; bgCtx.textAlign = "center"; bgCtx.textBaseline = "middle";
          bgCtx.fillText(tile.letter, 0, 1); bgCtx.restore();
        });
      }
      if (fxCtx && bgState.fx.length > 0) {
        fxCtx.clearRect(0, 0, bgState.w, bgState.h);
        const keep = [];
        for (let i = 0; i < bgState.fx.length; i++) {
          const p = bgState.fx[i]; p.x += p.vx; p.y += p.vy; p.vy += p.g; p.vx *= 0.985; p.rot += p.vr; p.life -= p.decay;
          if (p.life <= 0) continue;
          keep.push(p);
          fxCtx.save(); fxCtx.globalAlpha = Math.max(0, p.life); fxCtx.translate(p.x, p.y); fxCtx.rotate(p.rot); fxCtx.fillStyle = p.color;
          if (p.round) { fxCtx.beginPath(); fxCtx.arc(0, 0, p.size * 0.5, 0, Math.PI * 2); fxCtx.fill(); }
          else fxCtx.fillRect(-p.size / 2, -p.size * 0.3, p.size, p.size * 0.6);
          fxCtx.restore();
        }
        bgState.fx = keep;
        if (!keep.length) fxCtx.clearRect(0, 0, bgState.w, bgState.h);
      }
      if (!reducedMotion()) bgState.rafId = requestAnimationFrame(tick);
    }

    bgState.rafId = requestAnimationFrame(tick);
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && !bgState.rafId && !reducedMotion()) bgState.rafId = requestAnimationFrame(tick);
    });
    global.addEventListener("resize", resizeCanvases);
    global.addEventListener("pointermove", function (e) {
      bgState.mx = (e.clientX / Math.max(1, bgState.w)) - 0.5;
      bgState.my = (e.clientY / Math.max(1, bgState.h)) - 0.5;
    }, { passive: true });
  }

  function spawnTileSpark(tileEl) {
    if (!tileEl || reducedMotion()) return;
    const rect = tileEl.getBoundingClientRect();
    const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2;
    const c1 = getCssVar("--accent", "#c8553d"), c2 = getCssVar("--present", "#dfa02c");
    for (let i = 0; i < 6; i++) {
      const ang = (Math.PI * 2 * i) / 6 + Math.random() * 0.5, spd = 1.6 + Math.random() * 2.1;
      bgState.fx.push({ x: cx, y: cy, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd - 0.8, g: 0.14, size: 5 + Math.random() * 2.5, rot: 0, vr: 0.12, color: i % 2 === 0 ? c1 : c2, life: 0.9, decay: 0.045, round: true });
    }
  }

  function launchConfetti() {
    bgState.pulse = 1.0;
    if (reducedMotion()) return;
    const palette = [getCssVar("--correct", "#3d6b4f"), getCssVar("--present", "#dfa02c"), getCssVar("--accent", "#c8553d"), getCssVar("--text", "#1f1b16")];
    for (let i = 0; i < 70; i++) {
      const left = i % 2 === 0;
      bgState.fx.push({ x: bgState.w * (left ? 0.35 : 0.65) + (Math.random() - 0.5) * 140, y: bgState.h * 0.42, vx: (Math.random() - 0.5) * 13, vy: -7 - Math.random() * 9, g: 0.28, size: 7 + Math.random() * 6, rot: Math.random() * 6, vr: (Math.random() - 0.5) * 0.28, color: palette[i % palette.length], life: 1.0, decay: 0.012 + Math.random() * 0.006, round: false });
    }
  }

  /* ---------------- DOM ---------------- */
  const $intro = document.getElementById("intro-screen");
  const $shell = document.getElementById("game-shell");
  const $topbar = document.getElementById("topbar");
  const $clue = document.getElementById("clue-card");
  const $board = document.getElementById("board");
  const $keyboard = document.getElementById("keyboard");
  const $drawer = document.getElementById("drawer");
  const $drawerBackdrop = document.getElementById("drawer-backdrop");
  const $modalBackdrop = document.getElementById("modal-backdrop");
  const $modalCard = document.getElementById("modal-card");
  const $toastContainer = document.getElementById("toast-container");

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", saved.theme);
    document.documentElement.setAttribute("data-colorblind", saved.colorblind ? "true" : "false");
    const tObj = THEMES.find(function (t) { return t.id === saved.theme; }) || THEMES[0];
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", tObj.meta);
  }

  function themeDotsMarkup() {
    return '<div class="theme-dots" role="group" aria-label="Theme">' +
      THEMES.map(function (t) {
        return '<button class="theme-dot' + (saved.theme === t.id ? " active" : "") + '" data-action="set-theme" data-t="' + t.id + '" title="' + t.label + '" aria-label="' + t.label + ' theme"></button>';
      }).join("") + "</div>";
  }

  function showToast(msg) {
    const el = document.createElement("div");
    el.className = "toast"; el.textContent = msg;
    $toastContainer.appendChild(el);
    setTimeout(function () { el.classList.add("out"); setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 200); }, 1850);
  }

  function escapeHtml(str) {
    return String(str == null ? "" : str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function maskSpoiler(text, word) {
    if (!word) return String(text || "");
    return String(text || "").replace(new RegExp(word, "gi"), "_".repeat(word.length));
  }

  /* ---------------- Server Sync (Protected API, zero exposed answers!) ---------------- */
  function syncSummaryFromServer(data) {
    if (!data) return;
    if (data.user) ui.user = data.user;
    if (data.stats) {
      saved.stats.played = Number(data.stats.played) || 0;
      saved.stats.won = Number(data.stats.won) || 0;
      saved.stats.streak = Number(data.stats.streak) || 0;
      saved.stats.maxStreak = Number(data.stats.maxStreak) || 0;
      if (Array.isArray(data.stats.dist)) saved.stats.dist = data.stats.dist;
      if (data.stats.domains) {
        Object.keys(data.stats.domains).forEach(function (k) {
          saved.stats.domainAttempts[k] = data.stats.domains[k].attempts || 0;
          const m = Number(data.stats.domains[k].mastery);
          if (!isNaN(m)) { saved.stats.domainAlpha[k] = m * 10; saved.stats.domainBeta[k] = (1 - m) * 10; }
        });
      }
    }
    if (Array.isArray(data.history)) saved.history = data.history;
    if (data.totalClues) ui.serverTotal = data.totalClues;
  }

  async function fetchOneChunk(chunkObj) {
    if (!chunkObj || ui.serverMode) return 0;
    if (!ui.loadedChunks) ui.loadedChunks = new Set();
    if (ui.loadedChunks.has(chunkObj.file)) return 0;
    ui.loadedChunks.add(chunkObj.file);
    try {
      const chRes = await fetch("data/web_chunks/" + chunkObj.file + "?v=20261220b", { cache: "force-cache" });
      if (!chRes.ok) return 0;
      const enc = new Uint8Array(await chRes.arrayBuffer());
      let s = 0x5F3759DF >>> 0;
      const comp = new Uint8Array(enc.length);
      for (let i = 0; i < enc.length; i++) {
        s = (s + 0x6D2B79F5) >>> 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s) >>> 0;
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0;
        const k = ((t ^ (t >>> 14)) >>> (8 * (i & 3))) & 0xFF;
        comp[i] = enc[i] ^ k;
      }
      const ds = new global.DecompressionStream("deflate");
      const writer = ds.writable.getWriter();
      writer.write(comp);
      writer.close();
      const jsonBuf = await new Response(ds.readable).arrayBuffer();
      const txt = new TextDecoder().decode(jsonBuf);
      // Keep browser memory bounded under ~90k active entries while rotating across 4.38M chunks
      if (DATASET.length > 85000) {
        const dropCount = DATASET.length - 60000;
        const dropped = DATASET.splice(600, dropCount);
        dropped.forEach(function (item) { WORD_INDEX.delete(item.word); });
      }
      if (txt.charCodeAt(0) === 91) {
        return ingestRows(JSON.parse(txt));
      }
      const lines = txt.split("\n"), parsed = [];
      for (let i = 0; i < lines.length; i++) {
        const p = lines[i].split("\t");
        if (p.length >= 5) parsed.push({ word: p[0], domain: p[1], difficulty: Number(p[2]), est: Number(p[3]), q: p[4] });
      }
      return ingestRows(parsed);
    } catch (_e) { return 0; }
  }

  async function ensureChunkFor(domainId, lengthOpt) {
    if (ui.serverMode || !ui.pagesManifest || !/^https?:$/i.test(global.location.protocol)) return;
    if (typeof global.DecompressionStream !== "function") return;
    const chunks = ui.pagesManifest.chunks || [];
    if (!chunks.length) return;
    if (!ui.loadedChunks) ui.loadedChunks = new Set();
    const dom = !domainId ? "all" : domainId;
    const tLen = lengthOpt && lengthOpt !== "random" ? Number(lengthOpt) : 0;
    const matching = chunks.filter(function (c) {
      const domOk = dom === "all" || c.domain === dom;
      const lenOk = tLen === 0 || (Array.isArray(c.lens) && c.lens.indexOf(tLen) !== -1);
      return domOk && lenOk && !ui.loadedChunks.has(c.file);
    });
    const pool = matching.length ? matching : chunks.filter(function (c) { return !ui.loadedChunks.has(c.file); });
    if (!pool.length) return;
    const pick = pool[Math.floor(Math.random() * pool.length)];
    const added = await fetchOneChunk(pick);
    if (added > 0 && ui.screen === "intro") renderIntro();
  }

  async function loadWebChunks() {
    if (ui.serverMode || !/^https?:$/i.test(global.location.protocol)) return;
    if (typeof global.DecompressionStream !== "function") return;
    try {
      const mRes = await fetch("data/web_chunks/manifest.json?v=20261220b", { cache: "no-store" });
      if (!mRes.ok) return;
      const mf = await mRes.json();
      ui.pagesManifest = mf;
      ui.pagesTotal = Number(mf.total) || 0;
      ui.pagesCounts = mf.counts || null;
      if (ui.screen === "intro") renderIntro();
      // Pre-warm a diverse sample across domains (starting with the active field + random fields)
      await ensureChunkFor(saved.domain, saved.lengthOpt);
      for (let i = 0; i < 4; i++) {
        if (ui.serverMode) return;
        await ensureChunkFor("all", saved.lengthOpt);
      }
    } catch (_e) { /* keep running with starter pack cleanly */ }
  }

  function probeServer() {
    if (!/^https?:$/i.test(global.location.protocol)) return;
    Promise.all([
      fetch("/api/meta", { cache: "no-store" }).then(function (r) { return r.ok ? r.json() : null; }),
      fetch("/api/me", { cache: "no-store" }).then(function (r) { return r.ok ? r.json() : null; })
    ]).then(function (res) {
      if (res[0] && res[0].counts) {
        ui.serverMode = true;
        ui.serverTotal = res[0].totalClues || 0;
        ui.serverCounts = res[0].counts;
      } else {
        loadWebChunks();
      }
      if (res[1]) syncSummaryFromServer(res[1]);
      if (ui.screen === "intro") renderIntro();
      else renderGame();
    }).catch(function () { loadWebChunks(); });
  }

  /* ---------------- Local Fallback Picker ---------------- */
  function domainMastery(domId) {
    const a = Number(saved.stats.domainAlpha[domId]) || 1.0;
    const b = Number(saved.stats.domainBeta[domId]) || 1.0;
    return a / (a + b);
  }

  function pickLocalWord() {
    const pool = getFilteredPool(saved.domain, saved.lengthOpt);
    const recentSet = new Set(ui.recentWords.slice(-20));
    const candidates = pool.filter(function (w) { return !recentSet.has(w.word); });
    const src = candidates.length ? candidates : pool;
    const fallback = { word: "CRAFT", len: 5, domain: "arts", difficulty: 1, q: "Skillful handmade art or discipline.", def: "skillful handmade work.", hint: "5 letters, starts with C." };
    if (!src.length) return { entry: fallback, reason: "" };

    if (saved.mode !== "smart") {
      return { entry: src[Math.floor(Math.random() * src.length)], reason: "" };
    }

    // Adaptive Beta-Posterior selector matching server.py
    let best = src[0], bestScore = -1e9, bestEst = 3.0;
    const k = Math.min(32, src.length);
    for (let i = 0; i < k; i++) {
      const item = src[Math.floor(Math.random() * src.length)];
      const m = domainMastery(item.domain);
      const plays = Number(saved.stats.domainAttempts[item.domain]) || 0;
      const estG = Number(item.est) || (1.8 + 0.85 * ((item.difficulty || 1) - 1) + 0.25 * (item.len - 4));
      const targetG = 2.0 + 2.5 * m;
      const weakness = saved.domain === "all" ? (1.0 - m) * 1.4 : 0.0;
      const explore = 0.5 * (1.0 / Math.sqrt(plays + 1));
      const score = weakness + explore + (1.0 - 0.3 * Math.abs(estG - targetG)) + Math.random() * 0.35;
      if (score > bestScore) { bestScore = score; best = item; bestEst = estG; }
    }
    const domMeta = DOMAIN_MAP[best.domain] || DOMAINS[0];
    const pct = Math.round(domainMastery(best.domain) * 100);
    return {
      entry: best,
      reason: "Matched to your " + pct + "% comfort level in " + domMeta.name + " (est. " + bestEst.toFixed(1) + " tries)."
    };
  }

  function recordLocalOutcome(entry, won, attempts) {
    const s = saved.stats;
    s.played += 1;
    if (won) {
      s.won += 1; s.streak += 1; s.maxStreak = Math.max(s.maxStreak, s.streak);
      if (attempts >= 1 && attempts <= 6) s.dist[attempts - 1] += 1;
    } else s.streak = 0;
    if (s.unlocked.indexOf(entry.word) === -1) s.unlocked.push(entry.word);
    s.domainAttempts[entry.domain] = (s.domainAttempts[entry.domain] || 0) + 1;
    if (won) s.domainAlpha[entry.domain] = (Number(s.domainAlpha[entry.domain]) || 1) + 1;
    else s.domainBeta[entry.domain] = (Number(s.domainBeta[entry.domain]) || 1) + 1;
    saved.history.unshift({ word: entry.word, len: entry.len, domain: entry.domain, won: won, attempts: attempts, playedAt: Math.floor(Date.now() / 1000) });
    saved.history = saved.history.slice(0, 30);
    saveState();
  }

  function loadNextWord(showNote) {
    const resetRound = function (entry, reason, rid) {
      ui.current = entry; ui.roundId = rid || null; ui.modelReason = reason || "";
      ui.guesses = []; ui.evalRows = []; ui.keyStates = {};
      ui.revealedHint = ""; ui.revealedFirstLetter = ""; ui.revealedAnswer = ""; ui.revealedDef = "";
      ui.currentGuess = ""; ui.status = "playing"; ui.isRevealing = false;
      ui.hintStep = 0; ui.pureRevealed = false; ui.copied = false; ui.winRowIndex = -1;
      if (entry.word) { ui.recentWords.push(entry.word); if (ui.recentWords.length > 40) ui.recentWords.shift(); }
      renderGame();
      if (showNote) showToast(entry.len + " letters · " + (DOMAIN_MAP[entry.domain] ? DOMAIN_MAP[entry.domain].short : "World"));
    };

    if (ui.serverMode) {
      fetch("/api/round/new?domain=" + encodeURIComponent(saved.domain) + "&length=" + encodeURIComponent(saved.lengthOpt) + "&mode=" + encodeURIComponent(saved.mode), { cache: "no-store" })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) {
          if (d && d.roundId) resetRound(d, d.reason || "", d.roundId);
          else { const p = pickLocalWord(); resetRound(p.entry, p.reason, null); }
        })
        .catch(function () { const p = pickLocalWord(); resetRound(p.entry, p.reason, null); });
      return;
    }
    const curPool = getFilteredPool(saved.domain, saved.lengthOpt);
    if (curPool.length < 250 || Math.random() < 0.2) {
      ensureChunkFor(saved.domain, saved.lengthOpt).then(function () {
        const p2 = pickLocalWord();
        if (curPool.length < 150) resetRound(p2.entry, p2.reason, null);
      });
      if (curPool.length >= 1) {
        const p = pickLocalWord();
        resetRound(p.entry, p.reason, null);
      }
      return;
    }
    const p = pickLocalWord();
    resetRound(p.entry, p.reason, null);
  }

  /* ---------------- Speed Timer ---------------- */
  function clearSpeedNext() { if (ui.speed.nextId) { clearTimeout(ui.speed.nextId); ui.speed.nextId = null; } }
  function stopSpeedTimer() { clearSpeedNext(); if (ui.speed.timerId) { clearInterval(ui.speed.timerId); ui.speed.timerId = null; } ui.speed.active = false; }
  function startSpeedTimer() {
    stopSpeedTimer(); ui.speed.active = true; ui.speed.left = 90; ui.speed.solved = 0;
    if (ui.screen === "game") renderTopbar();
    ui.speed.timerId = setInterval(function () {
      ui.speed.left -= 1;
      if (ui.speed.left <= 0) {
        ui.speed.left = 0; stopSpeedTimer(); ui.status = "timeout"; renderTopbar(); openStatsModal("result");
        showToast("Time's up! Solved " + ui.speed.solved + " words."); return;
      }
      renderTopbar();
    }, 1000);
  }

  /* ---------------- Screen Switching ---------------- */
  function showIntro() {
    stopSpeedTimer(); closeDrawer(); closeModal();
    ui.screen = "intro"; $shell.classList.add("hidden"); $intro.classList.remove("hidden");
    renderIntro(); global.scrollTo(0, 0);
  }

  function startGameFromSetup() {
    sfx.click(); ui.screen = "game";
    $intro.classList.add("hidden"); $shell.classList.remove("hidden");
    if (saved.mode === "speed") startSpeedTimer(); else stopSpeedTimer();
    loadNextWord(true); global.scrollTo(0, 0);
  }

  /* ---------------- Render: Intro & Setup (Zero Wikipedia/GPU footer text!) ---------------- */
  function renderIntro() {
    const row1 = [
      { ch: "C", cls: "a", d: 0, tilt: "-8deg", rest: "-1.5deg" },
      { ch: "R", cls: "c", d: 80, tilt: "6deg", rest: "1.1deg" },
      { ch: "A", cls: "", d: 160, tilt: "-5deg", rest: "-0.9deg" },
      { ch: "F", cls: "p", d: 240, tilt: "7deg", rest: "1.3deg" },
      { ch: "T", cls: "c", d: 320, tilt: "-6deg", rest: "-1.0deg" }
    ];
    const row2 = [
      { ch: "C", cls: "c", d: 180, tilt: "-6deg", rest: "1.2deg" },
      { ch: "L", cls: "p", d: 260, tilt: "5deg", rest: "-1.2deg" },
      { ch: "U", cls: "", d: 340, tilt: "-5deg", rest: "0.7deg" },
      { ch: "E", cls: "a", d: 420, tilt: "6deg", rest: "-1.0deg" }
    ];
    const tileHtml = function (t) { return '<div class="intro-tile ' + t.cls + '" style="--d:' + t.d + "ms;--tilt:" + t.tilt + ";--rest:" + t.rest + '">' + t.ch + "</div>"; };

    const matchCount = exactMatchCount(saved.domain, saved.lengthOpt);
    const activeDom = DOMAIN_MAP[saved.domain] || DOMAINS[0];
    const activeMode = GAME_MODES.find(function (m) { return m.id === saved.mode; }) || GAME_MODES[0];
    const lenLabel = saved.lengthOpt === "random" ? "Any length (4–8)" : saved.lengthOpt + " letters";

    const lenHtml = LENGTH_OPTIONS.map(function (o) {
      const cnt = exactMatchCount(saved.domain, o.id);
      return '<button class="len-pill' + (saved.lengthOpt === o.id ? " active" : "") + '" data-action="setup-len" data-len="' + o.id + '">' +
        "<div>" + o.label + "</div><span>" + (cnt > 0 ? cnt.toLocaleString() : o.sub) + "</span></button>";
    }).join("");

    const fieldHtml = DOMAINS.map(function (d) {
      const isAll = d.id === "all";
      const cnt = exactMatchCount(d.id, "random");
      return '<button class="field-pill' + (isAll ? " all-pill" : "") + (saved.domain === d.id ? " active" : "") + '" data-action="setup-domain" data-domain="' + d.id + '">' +
        '<span class="field-pill-left"><span class="field-swatch" style="background:' + d.color + '"></span>' +
        '<span class="field-name-text">' + escapeHtml(isAll ? "All Fields — Random World Mix" : d.short) + "</span></span>" +
        '<span class="field-count">' + cnt.toLocaleString() + "</span></button>";
    }).join("");

    const modeHtml = GAME_MODES.map(function (m) {
      return '<button class="setup-mode-btn' + (saved.mode === m.id ? " active" : "") + '" data-action="setup-mode" data-mode="' + m.id + '">' +
        '<div class="setup-mode-title">' + escapeHtml(m.title) + '</div><div class="setup-mode-desc">' + escapeHtml(m.desc) + "</div></button>";
    }).join("");

    const acctLabel = ui.user.isGuest ? "Sign In" : escapeHtml(ui.user.username);

    $intro.innerHTML =
      '<div class="intro-masthead">' +
        '<span class="masthead-kicker">Craftclue · ' + totalClueLabel() + ' Clues</span>' +
        '<div style="display:flex;align-items:center;gap:8px">' +
          '<button class="account-btn" data-action="open-auth">' + acctLabel + "</button>" +
          themeDotsMarkup() +
        "</div>" +
      "</div>" +

      '<div class="intro-hero">' +
        '<div class="intro-logo" aria-label="CRAFTCLUE">' +
          '<div class="intro-tile-row">' + row1.map(tileHtml).join("") + "</div>" +
          '<div class="intro-tile-row">' + row2.map(tileHtml).join("") + "</div>" +
        "</div>" +
        '<h1 class="intro-headline">Six tries. One clue. <em>Every corner of human knowledge.</em></h1>' +
        '<p class="intro-sub">A warm, tactile word game for scientists, coders, doctors, artists, dreamers, and curious minds. Choose your word length and field below — tiles flip to show how close you are.</p>' +
        '<div class="intro-stamp-row">' +
          '<span class="stamp-tag"><span class="stamp-dot c"></span> Exact spot</span>' +
          '<span class="stamp-tag"><span class="stamp-dot p"></span> Wrong spot</span>' +
          '<span class="stamp-tag"><span class="stamp-dot a"></span> Not in word</span>' +
          '<span class="stamp-tag"><strong>' + (DOMAINS.length - 1) + '</strong> fields · <strong>4–8</strong> letters</span>' +
        "</div>" +
      "</div>" +

      '<div class="setup-card">' +
        '<div><p class="setup-label"><span>Word Length</span><span class="setup-label-accent">' + lenLabel + '</span></p><div class="len-grid">' + lenHtml + "</div></div>" +
        '<div><p class="setup-label"><span>Pick a Field or Mix Everything</span><span class="setup-label-accent">' + matchCount.toLocaleString() + ' ready</span></p><div class="field-grid">' + fieldHtml + "</div></div>" +
        '<div><p class="setup-label"><span>Play Style</span></p><div class="setup-mode-grid">' + modeHtml + "</div></div>" +
        '<div class="start-row">' +
          '<button class="start-btn" data-action="start-game">Play Now &rarr;</button>' +
          '<div class="start-summary">Queued: <strong>' + escapeHtml(lenLabel) + "</strong> · <strong>" + escapeHtml(activeDom.short) + "</strong> · <strong>" + escapeHtml(activeMode.title) + "</strong></div>" +
        "</div>" +
      "</div>";
  }

  /* ---------------- Render: Arena ---------------- */
  function renderTopbar() {
    const activeDom = DOMAIN_MAP[saved.domain] || DOMAINS[0];
    const lenBadge = saved.lengthOpt === "random" ? "Any" : saved.lengthOpt + "L";
    const timerChip = saved.mode === "speed" ? '<span class="stat-chip timer' + (ui.speed.left <= 15 ? " low" : "") + '">' + ui.speed.left + "s</span>" : "";

    $topbar.innerHTML =
      '<div class="topbar-left">' +
        '<button class="menu-btn" data-action="open-drawer" aria-label="Open menu">' + I.menu() + '<span class="menu-label">Menu</span></button>' +
        '<button class="active-bg-pill" data-action="open-drawer"><span class="field-swatch" style="background:' + activeDom.color + '"></span><span>' + escapeHtml(activeDom.short) + " · " + lenBadge + "</span></button>" +
      "</div>" +
      '<div class="topbar-right">' +
        timerChip +
        '<span class="stat-chip">' + saved.stats.streak + " streak</span>" +
        '<button class="top-icon-btn" data-action="toggle-sound" aria-label="Toggle sound">' + (saved.sound ? I.soundOn() : I.soundOff()) + "</button>" +
        '<button class="top-icon-btn" data-action="open-stats" aria-label="Stats and history">' + I.chart() + "</button>" +
        '<button class="top-icon-btn" data-action="skip-word" aria-label="New question">' + I.refresh() + "</button>" +
      "</div>";
  }

  function renderClue() {
    const entry = ui.current;
    if (!entry) return;
    const dom = DOMAIN_MAP[entry.domain] || DOMAINS[0];
    const attemptPct = Math.round(((ui.status === "won" ? ui.guesses.length : Math.min(6, ui.guesses.length + 1)) / 6) * 100);
    const diffName = entry.difficulty === 3 ? "Tricky" : entry.difficulty === 2 ? "Moderate" : "Approachable";

    if (saved.mode === "pure" && !ui.pureRevealed && ui.status === "playing") {
      $clue.innerHTML =
        '<div class="clue-progress-track"><div class="clue-progress-fill" style="width:' + attemptPct + '%"></div></div>' +
        '<div class="clue-top" style="justify-content:center;margin-bottom:8px"><span class="clue-meta"><span class="field-swatch" style="background:' + dom.color + '"></span>' + escapeHtml(dom.short) + " · " + entry.len + " letters</span></div>" +
        '<button class="pure-clue-btn" data-action="reveal-pure">Reveal Question Clue</button>';
      return;
    }

    const hintBtnText = ui.hintStep === 0 ? "Need a hint?" : ui.hintStep === 1 ? "First letter" : "";
    const safeQ = escapeHtml(ui.serverMode ? entry.q : maskSpoiler(entry.q, entry.word));
    const codeHtml = entry.code ? '<pre class="clue-code">' + escapeHtml(ui.serverMode ? entry.code : maskSpoiler(entry.code, entry.word)) + "</pre>" : "";

    let extraHtml = "";
    if (ui.hintStep >= 1) {
      const hintTxt = ui.serverMode ? ui.revealedHint : maskSpoiler(entry.hint, entry.word);
      const letterCh = ui.serverMode ? ui.revealedFirstLetter : (entry.word ? entry.word[0] : "");
      const letterBit = ui.hintStep >= 2 && letterCh ? " — begins with <strong>" + letterCh + "</strong>" : "";
      extraHtml = '<p class="clue-extra">' + escapeHtml(hintTxt) + letterBit + "</p>";
    }

    const reasonHtml = saved.mode === "smart" && ui.modelReason ? '<p class="clue-reason">' + escapeHtml(ui.modelReason) + "</p>" : "";

    $clue.innerHTML =
      '<div class="clue-progress-track"><div class="clue-progress-fill" style="width:' + attemptPct + '%"></div></div>' +
      '<div class="clue-top">' +
        '<span class="clue-meta"><span class="field-swatch" style="background:' + dom.color + '"></span>' + escapeHtml(dom.short) + " · " + entry.len + " letters · " + diffName + "</span>" +
        (ui.status === "playing" && ui.hintStep < 2 ? '<button class="clue-hint-btn" data-action="hint">' + hintBtnText + "</button>" : "") +
      "</div>" +
      '<p class="clue-question">' + safeQ + "</p>" + codeHtml + extraHtml + reasonHtml;
  }

  function renderBoard() {
    if (!ui.current) return;
    const len = ui.current.len;
    $board.style.setProperty("--cols", String(len));
    $board.setAttribute("data-cols", String(len));

    let html = "";
    for (let r = 0; r < 6; r++) {
      const submitted = r < ui.guesses.length;
      const isCurrent = ui.status === "playing" && r === ui.guesses.length;
      const rowWord = submitted ? ui.guesses[r] : isCurrent ? ui.currentGuess : "";
      const evals = submitted ? (ui.evalRows[r] || (ui.current.word ? Eval.evaluateGuess(rowWord, ui.current.word) : null)) : null;
      const winRow = ui.status === "won" && ui.winRowIndex === r;

      let tilesHtml = "";
      for (let c = 0; c < len; c++) {
        const ch = rowWord[c] || "";
        const stCls = evals ? evals[c] : ch ? "tbd" : "";
        const winCls = winRow ? " win-bounce" : "";
        const delayStyle = winRow ? ' style="animation-delay:' + c * 65 + 'ms"' : "";
        tilesHtml += '<div class="tile ' + stCls + winCls + '"' + delayStyle + ' role="img" aria-label="' + (ch || "empty") + '">' + ch + "</div>";
      }
      html += '<div class="board-row" data-row="' + r + '" data-current="' + (isCurrent ? "true" : "false") + '">' + tilesHtml + "</div>";
    }
    $board.innerHTML = html;
  }

  function renderKeyboard() {
    if (!ui.current) return;
    const ks = ui.serverMode ? ui.keyStates : (ui.current.word ? Eval.computeKeyStates(ui.guesses, ui.current.word) : {});
    $keyboard.innerHTML = KEY_ROWS.map(function (row) {
      return '<div class="key-row">' + row.map(function (k) {
        const isWide = k === "ENTER" || k === "BACK";
        const stCls = !isWide && ks[k] ? " " + ks[k] : "";
        return '<button class="key' + (isWide ? " wide" : "") + stCls + '" data-key="' + k + '" aria-label="' + (k === "BACK" ? "Backspace" : k) + '">' + (k === "BACK" ? I.back() : k) + "</button>";
      }).join("") + "</div>";
    }).join("");
  }

  function updateCurrentRow(popCol) {
    if (!ui.current) return;
    const len = ui.current.len, rowEl = $board.querySelector('.board-row[data-row="' + ui.guesses.length + '"]');
    if (!rowEl) return;
    const tiles = rowEl.querySelectorAll(".tile");
    for (let c = 0; c < len; c++) {
      const ch = ui.currentGuess[c] || "", tile = tiles[c];
      if (!tile) continue;
      tile.textContent = ch; tile.className = "tile" + (ch ? " tbd" : "");
      if (ch && c === popCol) { tile.classList.add("pop"); spawnTileSpark(tile); }
    }
  }

  function shakeCurrentRow() {
    const rowEl = $board.querySelector('.board-row[data-current="true"]');
    if (!rowEl) return;
    rowEl.classList.remove("shake"); void rowEl.offsetWidth; rowEl.classList.add("shake");
  }

  function renderDrawer() {
    const lenBtns = LENGTH_OPTIONS.map(function (o) {
      return '<button class="len-pill' + (saved.lengthOpt === o.id ? " active" : "") + '" style="padding:7px 4px;font-size:0.82rem" data-action="drawer-len" data-len="' + o.id + '">' + o.label + (o.id === "random" ? "" : "L") + "</button>";
    }).join("");

    const bgHtml = DOMAINS.map(function (d) {
      const total = exactMatchCount(d.id, "random");
      return '<button class="bg-item' + (saved.domain === d.id ? " active" : "") + '" data-action="pick-domain" data-domain="' + d.id + '">' +
        '<div class="bg-item-top"><span class="bg-item-name"><span class="field-swatch" style="background:' + d.color + '"></span><span>' + escapeHtml(d.name) + '</span></span>' +
        '<span class="bg-item-count">' + total.toLocaleString() + "</span></div></button>";
    }).join("");

    const modeHtml = GAME_MODES.map(function (m) {
      return '<button class="mode-card' + (saved.mode === m.id ? " active" : "") + '" data-action="pick-mode" data-mode="' + m.id + '">' +
        '<div class="mode-card-title">' + escapeHtml(m.title) + '</div><div class="mode-card-desc">' + escapeHtml(m.desc) + "</div></button>";
    }).join("");

    const accountHtml = '<div class="account-card"><div><div class="account-name">' + escapeHtml(ui.user.username) + '</div><div class="account-sub">' + (ui.user.isGuest ? "Remembered on this device" : "Signed in · history saved") + "</div></div>" +
      (ui.user.isGuest
        ? '<button class="account-btn" data-action="open-auth">Sign In</button>'
        : '<button class="account-btn" data-action="logout">Log Out</button>') + "</div>";

    $drawer.innerHTML =
      '<div class="drawer-head"><div><div class="drawer-brand">Craft<span>clue</span></div><div class="drawer-sub">' + totalClueLabel() + " clues · " + (DOMAINS.length - 1) + ' fields</div></div><button class="top-icon-btn" data-action="close-drawer" aria-label="Close">' + I.close() + "</button></div>" +
      accountHtml +
      '<button class="drawer-home-btn" data-action="go-home">&larr; Back to Intro &amp; Setup</button>' +
      '<div style="display:flex;align-items:center;justify-content:space-between"><span class="drawer-section-title" style="margin:0">Theme</span>' + themeDotsMarkup() + "</div>" +
      '<div><p class="drawer-section-title">Word Length</p><div class="drawer-len-grid">' + lenBtns + "</div></div>" +
      '<div><p class="drawer-section-title">Fields</p><div class="bg-list">' + bgHtml + "</div></div>" +
      '<div><p class="drawer-section-title">Play Style</p><div class="mode-grid">' + modeHtml + "</div></div>" +
      '<div style="display:flex;flex-direction:column;gap:7px">' +
        '<button class="toggle-row" data-action="toggle-strict"><span>Strict 5-Letter Dictionary</span><span class="switch' + (saved.strict5 ? " on" : "") + '"></span></button>' +
        '<button class="toggle-row" data-action="toggle-colorblind"><span>Colorblind High-Contrast</span><span class="switch' + (saved.colorblind ? " on" : "") + '"></span></button>' +
        '<button class="toggle-row" data-action="toggle-sound"><span>Tactile Sound Effects</span><span class="switch' + (saved.sound ? " on" : "") + '"></span></button>' +
        '<button class="reset-btn" data-action="reset">' + (ui.resetArmed ? "Tap again to confirm reset" : "Reset All Progress") + "</button>" +
      "</div>";
  }

  function renderModal() {
    if (!ui.modalMode) return;

    if (ui.modalMode === "auth") {
      const isReg = ui.authTab === "register";
      $modalCard.innerHTML =
        '<button class="modal-close" data-action="close-modal" aria-label="Close">' + I.close() + "</button>" +
        '<p class="modal-kicker">Your Account</p>' +
        '<h2 class="modal-title" id="modal-title">' + (isReg ? "Create Account" : "Welcome Back") + "</h2>" +
        '<p class="modal-def">' + (isReg ? "Save your streak, mastery, and past words across any device." : "Sign in to load your saved games and streak.") + "</p>" +
        '<div class="modal-tabs" style="grid-template-columns:1fr 1fr">' +
          '<button class="modal-tab' + (!isReg ? " active" : "") + '" data-action="auth-tab" data-tab="login">Sign In</button>' +
          '<button class="modal-tab' + (isReg ? " active" : "") + '" data-action="auth-tab" data-tab="register">Create Account</button>' +
        "</div>" +
        '<form class="auth-form" id="auth-form">' +
          '<input class="auth-input" id="auth-user" type="text" placeholder="Username (3–24 chars)" autocomplete="username" required minlength="3" maxlength="24" />' +
          '<input class="auth-input" id="auth-pass" type="password" placeholder="Password (6+ chars)" autocomplete="' + (isReg ? "new-password" : "current-password") + '" required minlength="6" />' +
          '<div class="auth-err">' + escapeHtml(ui.authError) + "</div>" +
          '<button class="btn-primary" type="submit">' + (isReg ? "Create &amp; Save Progress" : "Sign In") + "</button>" +
        "</form>";

      const form = document.getElementById("auth-form");
      if (form) {
        form.addEventListener("submit", async function (e) {
          e.preventDefault();
          const username = (document.getElementById("auth-user").value || "").trim();
          const password = document.getElementById("auth-pass").value || "";
          ui.authError = "";
          if (!ui.serverMode) {
            if (!/^[a-zA-Z0-9_]{3,24}$/.test(username)) {
              ui.authError = "Username must be 3-24 letters, numbers, or _."; renderModal(); return;
            }
            try {
              const users = decodeLocal(global.localStorage.getItem("craftclue_users_v1") || "") || {};
              if (isReg) {
                if (users[username]) { ui.authError = "Username already exists."; renderModal(); return; }
                const salt = Math.random().toString(36).slice(2) + Date.now().toString(36);
                const hash = await hashLocalPass(salt, password);
                users[username] = { salt: salt, hash: hash, saved: saved };
              } else {
                const uRec = users[username];
                if (!uRec) { ui.authError = "Account not found on this browser."; renderModal(); return; }
                const hash = await hashLocalPass(uRec.salt, password);
                if (hash !== uRec.hash) { ui.authError = "Incorrect password."; renderModal(); return; }
                saved = Object.assign(defaultSaved(), uRec.saved || {});
              }
              global.localStorage.setItem("craftclue_users_v1", encodeLocal(users));
              global.localStorage.setItem("craftclue_active_user_v1", username);
              ui.user = { username: username, isGuest: false };
              saveState(); closeModal(); showToast("Welcome, " + username + "!");
              if (ui.screen === "intro") renderIntro(); else renderGame();
            } catch (_err) { ui.authError = "Could not access browser storage."; renderModal(); }
            return;
          }
          fetch(isReg ? "/api/auth/register" : "/api/auth/login", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username: username, password: password })
          }).then(async function (r) {
            const j = await r.json();
            if (!r.ok) { ui.authError = j.error || "Could not sign in."; renderModal(); return; }
            syncSummaryFromServer(j);
            closeModal();
            showToast("Welcome, " + ui.user.username + "!");
            if (ui.screen === "intro") renderIntro(); else renderGame();
          }).catch(function () { ui.authError = "Connection error."; renderModal(); });
        });
      }
      return;
    }

    const entry = ui.current || { domain: "all", len: 5, word: "" };
    const dom = DOMAIN_MAP[entry.domain] || DOMAINS[0];
    const s = saved.stats;
    const winPct = s.played ? Math.round((s.won / s.played) * 100) : 0;
    const maxDist = Math.max.apply(null, s.dist.concat([1]));
    const won = ui.status === "won", lost = ui.status === "lost", timeout = ui.status === "timeout";

    let kicker = "Your Journal", kickerCls = "modal-kicker", title = "Player Stats";
    const ansWord = ui.serverMode ? ui.revealedAnswer : (entry.word || "");
    const ansDef = ui.serverMode ? ui.revealedDef : (entry.def || "");
    if (won) { kicker = "Brilliantly Solved"; title = "Got it in " + ui.guesses.length + "/6"; }
    else if (timeout) { kicker = "Time Called"; title = ui.speed.solved + " Words Solved"; }
    else if (lost) { kicker = "Out of Tries"; kickerCls = "modal-kicker lost"; title = ansWord || "Finished"; }

    const tabsHtml =
      '<div class="modal-tabs">' +
        '<button class="modal-tab' + (ui.modalTab === "result" ? " active" : "") + '" data-action="modal-tab" data-tab="result">Stats</button>' +
        '<button class="modal-tab' + (ui.modalTab === "history" ? " active" : "") + '" data-action="modal-tab" data-tab="history">History</button>' +
        '<button class="modal-tab' + (ui.modalTab === "domains" ? " active" : "") + '" data-action="modal-tab" data-tab="domains">20 Fields</button>' +
      "</div>";

    let contentHtml = "";
    if (ui.modalTab === "history") {
      contentHtml = saved.history.length
        ? '<div class="history-list">' + saved.history.map(function (h) {
            const d = DOMAIN_MAP[h.domain] || DOMAINS[0];
            return '<div class="history-row"><span class="history-word">' + escapeHtml(h.word) + ' <span style="font-family:var(--font-sans);font-weight:600;color:var(--text-muted);font-size:0.68rem">' + escapeHtml(d.short) + "</span></span>" +
              '<span class="history-badge ' + (h.won ? "won" : "lost") + '">' + (h.won ? h.attempts + "/6" : "Missed") + "</span></div>";
          }).join("") + "</div>"
        : '<p class="modal-def" style="margin:18px 0">No past games yet — solve your first clue to start your journal.</p>';
    } else if (ui.modalTab === "domains") {
      contentHtml = '<div class="domain-bars">' + DOMAINS.filter(function (d) { return d.id !== "all"; }).map(function (d) {
        const pct = Math.round(domainMastery(d.id) * 100);
        const total = exactMatchCount(d.id, "random");
        return '<button class="domain-bar-btn" data-action="pick-domain-modal" data-domain="' + d.id + '">' +
          '<div class="domain-bar-top"><span style="display:inline-flex;align-items:center;gap:7px"><span class="field-swatch" style="background:' + d.color + '"></span>' + escapeHtml(d.name) + "</span><span>" + total.toLocaleString() + " · " + pct + "%</span></div>" +
          '<div class="bg-progress"><div class="bg-progress-fill" style="width:' + pct + '%"></div></div></button>';
      }).join("") + "</div>";
    } else {
      const distRows = s.dist.map(function (count, idx) {
        const hi = won && ui.guesses.length === idx + 1;
        const pct = count > 0 ? Math.max(10, Math.round((count / maxDist) * 100)) : 7;
        return '<div class="dist-row"><span class="dist-idx">' + (idx + 1) + '</span><div class="dist-track"><div class="dist-bar ' + (hi ? "highlight" : count === 0 ? "zero" : "") + '" data-width="' + pct + '%" style="width:0%">' + count + "</div></div></div>";
      }).join("");
      contentHtml =
        '<div class="stats-row">' +
          '<div><div class="stat-num">' + s.played + '</div><div class="stat-lbl">Played</div></div>' +
          '<div><div class="stat-num">' + winPct + '%</div><div class="stat-lbl">Win %</div></div>' +
          '<div><div class="stat-num">' + s.streak + '</div><div class="stat-lbl">Streak</div></div>' +
          '<div><div class="stat-num">' + s.maxStreak + '</div><div class="stat-lbl">Best</div></div>' +
        "</div>" +
        '<p class="dist-label">Guess Distribution</p><div class="dist-list">' + distRows + "</div>";
    }

    const defHtml = (won || lost || timeout) && ansWord
      ? '<p class="modal-def"><strong>' + escapeHtml(ansWord) + "</strong> — " + escapeHtml(ansDef) + "</p>" : "";

    const actionsHtml = ui.status !== "playing" && ui.screen === "game"
      ? '<div class="modal-actions" style="margin-top:12px"><button class="btn-primary" data-action="next">Next Word &rarr;</button><button class="btn-secondary" data-action="copy">' + (ui.copied ? I.check() + " Copied" : I.copy() + " Share Grid") + '</button></div><button class="btn-secondary btn-full" data-action="go-home">&larr; Change Letters or Field</button>'
      : '<div class="modal-actions" style="margin-top:12px"><button class="btn-primary" data-action="close-modal">Close</button><button class="btn-secondary" data-action="next">New Clue</button></div>';

    $modalCard.innerHTML =
      '<button class="modal-close" data-action="close-modal" aria-label="Close">' + I.close() + "</button>" +
      '<p class="' + kickerCls + '">' + kicker + '</p><h2 class="modal-title" id="modal-title">' + escapeHtml(title) + "</h2>" +
      defHtml + tabsHtml + contentHtml + actionsHtml;

    requestAnimationFrame(function () {
      $modalCard.querySelectorAll(".dist-bar[data-width]").forEach(function (bar) { bar.style.width = bar.getAttribute("data-width"); });
    });
  }

  function renderGame() {
    applyTheme(); renderTopbar(); renderClue(); renderBoard(); renderKeyboard();
    if (ui.drawerOpen) renderDrawer();
    if (ui.modalMode) renderModal();
  }

  function openDrawer() { ui.drawerOpen = true; ui.resetArmed = false; renderDrawer(); $drawer.classList.add("open"); $drawerBackdrop.classList.add("open"); }
  function closeDrawer() { ui.drawerOpen = false; ui.resetArmed = false; $drawer.classList.remove("open"); $drawerBackdrop.classList.remove("open"); }
  function openStatsModal(tab) { ui.modalMode = "stats"; ui.modalTab = tab || "result"; renderModal(); $modalBackdrop.classList.add("open"); }
  function openAuthModal() { ui.modalMode = "auth"; ui.authError = ""; renderModal(); $modalBackdrop.classList.add("open"); }
  function closeModal() { ui.modalMode = null; $modalBackdrop.classList.remove("open"); }

  /* ---------------- Gameplay (Server-Authoritative or Offline) ---------------- */
  function revealRowAnimation(rowIdx, guess, evals, onDone) {
    const len = guess.length;
    const rowEl = $board.querySelector('.board-row[data-row="' + rowIdx + '"]');
    const tiles = rowEl ? rowEl.querySelectorAll(".tile") : [];
    const rm = reducedMotion(), stagger = rm ? 0 : Math.max(70, Math.round(460 / len)), half = rm ? 0 : 210;
    for (let i = 0; i < len; i++) {
      (function (col) {
        const tile = tiles[col]; if (!tile) return;
        setTimeout(function () {
          tile.classList.remove("tbd", "pop"); if (!rm) tile.classList.add("flip");
          setTimeout(function () { tile.classList.add(evals[col]); sfx.flip(evals[col]); }, half);
        }, col * stagger);
      })(i);
    }
    setTimeout(onDone, rm ? 60 : (len - 1) * stagger + 470);
  }

  function finishRound(won, lost, answer, def) {
    if (won) {
      ui.status = "won"; ui.winRowIndex = ui.guesses.length - 1;
      ui.revealedAnswer = answer; ui.revealedDef = def;
      sfx.win(); launchConfetti(); renderTopbar(); renderClue(); renderBoard();
      if (saved.mode === "speed" && ui.speed.active) {
        ui.speed.solved += 1; showToast("+1! " + ui.speed.solved + " solved");
        clearSpeedNext(); ui.speed.nextId = setTimeout(function () { ui.speed.nextId = null; loadNextWord(false); }, 680); return;
      }
      setTimeout(function () { openStatsModal("result"); }, 640);
    } else if (lost) {
      ui.status = "lost"; ui.revealedAnswer = answer; ui.revealedDef = def;
      sfx.lose(); renderTopbar(); renderClue();
      if (saved.mode === "speed" && ui.speed.active) {
        showToast("It was " + answer); clearSpeedNext();
        ui.speed.nextId = setTimeout(function () { ui.speed.nextId = null; loadNextWord(false); }, 950); return;
      }
      setTimeout(function () { openStatsModal("result"); }, 440);
    } else {
      renderClue();
    }
  }

  function submitGuess() {
    const entry = ui.current; if (!entry) return;
    const len = entry.len, guess = ui.currentGuess.toUpperCase();
    if (guess.length < len) { shakeCurrentRow(); sfx.err(); showToast("Need " + len + " letters"); return; }

    if (ui.serverMode && ui.roundId) {
      ui.isRevealing = true;
      fetch("/api/round/guess", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roundId: ui.roundId, guess: guess })
      }).then(async function (r) {
        const d = await r.json();
        if (!r.ok) { ui.isRevealing = false; shakeCurrentRow(); sfx.err(); showToast(d.error || "Invalid guess"); return; }
        const rowIdx = ui.guesses.length;
        ui.guesses.push(guess); ui.evalRows.push(d.evals); ui.keyStates = d.keyStates || {}; ui.currentGuess = "";
        revealRowAnimation(rowIdx, guess, d.evals, function () {
          ui.isRevealing = false; renderKeyboard();
          if (d.summary) syncSummaryFromServer(d.summary);
          finishRound(d.won, d.lost, d.answer || "", d.def || "");
        });
      }).catch(function () { ui.isRevealing = false; showToast("Connection hiccup — try again"); });
      return;
    }

    if (len === 5 && saved.strict5 && !VALID_5_SET.has(guess)) {
      shakeCurrentRow(); sfx.err(); showToast("Not in 5-letter word list (turn off Strict in Menu)"); return;
    }
    const rowIdx = ui.guesses.length, evals = Eval.evaluateGuess(guess, entry.word);
    ui.guesses.push(guess); ui.evalRows.push(evals); ui.currentGuess = ""; ui.isRevealing = true;
    revealRowAnimation(rowIdx, guess, evals, function () {
      ui.isRevealing = false; renderKeyboard();
      const won = guess === entry.word, lost = !won && ui.guesses.length >= 6;
      if (won || lost) recordLocalOutcome(entry, won, ui.guesses.length);
      finishRound(won, lost, entry.word, entry.def);
    });
  }

  function handleKey(key) {
    if (ui.screen !== "game" || ui.isRevealing || ui.modalMode || ui.drawerOpen || !ui.current) return;
    if (ui.status !== "playing") { if (key === "ENTER") openStatsModal("result"); return; }
    if (key === "ENTER") { submitGuess(); return; }
    if (key === "BACK" || key === "BACKSPACE") {
      if (ui.currentGuess.length > 0) { ui.currentGuess = ui.currentGuess.slice(0, -1); sfx.del(); updateCurrentRow(-1); }
      return;
    }
    if (/^[A-Z]$/.test(key) && ui.currentGuess.length < ui.current.len) {
      ui.currentGuess += key; sfx.key(); updateCurrentRow(ui.currentGuess.length - 1);
    }
  }

  function copyGrid() {
    if (!ui.current) return;
    const dom = DOMAIN_MAP[ui.current.domain] || DOMAINS[0];
    const score = ui.status === "won" ? ui.guesses.length : "X";
    const cSq = saved.colorblind ? "🟦" : "🟩", pSq = saved.colorblind ? "🟧" : "🟨";
    const grid = ui.evalRows.map(function (ev) { return ev.map(function (s) { return s === "correct" ? cSq : s === "present" ? pSq : "⬛"; }).join(""); }).join("\n");
    const text = "Craftclue · " + dom.short + " (" + ui.current.len + "L) " + score + "/6\n" + grid + "\nStreak: " + saved.stats.streak;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { ui.copied = true; showToast("Copied!"); renderModal(); setTimeout(function () { ui.copied = false; if (ui.modalMode) renderModal(); }, 1800); }).catch(function () { showToast("Copy failed"); });
    }
  }

  /* ---------------- Event Delegation ---------------- */
  document.addEventListener("click", function (e) {
    const keyBtn = e.target.closest(".key[data-key]");
    if (keyBtn) { handleKey(keyBtn.getAttribute("data-key")); return; }
    const el = e.target.closest("[data-action]");
    if (!el) return;
    const action = el.getAttribute("data-action");

    switch (action) {
      case "set-theme": saved.theme = el.getAttribute("data-t") || "paper"; saveState(); sfx.click(); applyTheme(); if (ui.screen === "intro") renderIntro(); else renderGame(); break;
      case "setup-len": saved.lengthOpt = el.getAttribute("data-len") || "5"; saveState(); sfx.click(); renderIntro(); break;
      case "setup-domain": saved.domain = el.getAttribute("data-domain") || "all"; saveState(); sfx.click(); renderIntro(); break;
      case "setup-mode": saved.mode = el.getAttribute("data-mode") || "clue"; saveState(); sfx.click(); renderIntro(); break;
      case "start-game": startGameFromSetup(); break;
      case "go-home": sfx.click(); showIntro(); break;
      case "open-drawer": sfx.click(); openDrawer(); break;
      case "close-drawer": closeDrawer(); break;
      case "open-stats": sfx.click(); openStatsModal("result"); break;
      case "open-history": sfx.click(); openStatsModal("history"); break;
      case "open-auth": closeDrawer(); sfx.click(); openAuthModal(); break;
      case "auth-tab": ui.authTab = el.getAttribute("data-tab") || "login"; ui.authError = ""; renderModal(); break;
      case "logout":
        if (!ui.serverMode) {
          try { global.localStorage.removeItem("craftclue_active_user_v1"); } catch (_e) {}
          ui.user = { username: "Guest", isGuest: true };
          saved = loadSaved(); closeDrawer(); showToast("Signed out");
          if (ui.screen === "intro") renderIntro(); else renderGame();
          break;
        }
        fetch("/api/auth/logout", { method: "POST" }).then(function () { ui.user = { username: "Guest", isGuest: true }; closeDrawer(); probeServer(); showToast("Signed out"); });
        break;
      case "close-modal": closeModal(); break;
      case "modal-tab": ui.modalTab = el.getAttribute("data-tab") || "result"; sfx.click(); renderModal(); break;
      case "hint":
        if (ui.status !== "playing") break;
        ui.hintStep = Math.min(2, ui.hintStep + 1); sfx.click();
        if (ui.serverMode && ui.roundId) {
          fetch("/api/round/hint", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ roundId: ui.roundId, step: ui.hintStep }) })
            .then(function (r) { return r.ok ? r.json() : null; })
            .then(function (d) { if (d) { ui.revealedHint = d.hint || ""; if (d.firstLetter) ui.revealedFirstLetter = d.firstLetter; renderClue(); } });
        } else renderClue();
        break;
      case "reveal-pure": ui.pureRevealed = true; sfx.click(); renderClue(); break;
      case "drawer-len": saved.lengthOpt = el.getAttribute("data-len") || "5"; saveState(); sfx.click(); closeDrawer(); if (saved.mode === "speed") startSpeedTimer(); loadNextWord(true); break;
      case "skip-word":
      case "next": clearSpeedNext(); sfx.click(); closeModal(); if (ui.screen === "intro") startGameFromSetup(); else { if (saved.mode === "speed" && !ui.speed.active) startSpeedTimer(); loadNextWord(true); } break;
      case "copy": copyGrid(); break;
      case "pick-domain":
      case "pick-domain-modal": saved.domain = el.getAttribute("data-domain") || "all"; saveState(); sfx.click(); closeDrawer(); closeModal(); if (ui.screen === "intro") startGameFromSetup(); else { if (saved.mode === "speed") startSpeedTimer(); loadNextWord(true); } break;
      case "pick-mode": saved.mode = el.getAttribute("data-mode") || "clue"; saveState(); sfx.click(); closeDrawer(); if (saved.mode === "speed") { startSpeedTimer(); showToast("90s Blitz started!"); } else stopSpeedTimer(); loadNextWord(false); break;
      case "toggle-strict": saved.strict5 = !saved.strict5; saveState(); sfx.click(); renderDrawer(); showToast(saved.strict5 ? "5-letter dictionary ON" : "Any word allowed"); break;
      case "toggle-colorblind": saved.colorblind = !saved.colorblind; saveState(); sfx.click(); applyTheme(); if (ui.screen === "intro") renderIntro(); else renderGame(); break;
      case "toggle-sound": saved.sound = !saved.sound; saveState(); if (saved.sound) sfx.click(); if (ui.screen === "intro") renderIntro(); else renderGame(); showToast(saved.sound ? "Sound ON" : "Sound muted"); break;
      case "reset":
        if (!ui.resetArmed) { ui.resetArmed = true; renderDrawer(); setTimeout(function () { ui.resetArmed = false; if (ui.drawerOpen) renderDrawer(); }, 3500); return; }
        if (ui.serverMode) {
          fetch("/api/reset", { method: "POST" }).then(function (r) { return r.json(); }).then(function (j) { syncSummaryFromServer(j); closeDrawer(); showToast("Progress cleared"); showIntro(); });
        } else { saved = defaultSaved(); saveState(); stopSpeedTimer(); closeDrawer(); showToast("Progress cleared"); applyTheme(); showIntro(); }
        break;
    }
  });

  $drawerBackdrop.addEventListener("click", closeDrawer);
  $modalBackdrop.addEventListener("click", function (e) { if (e.target === $modalBackdrop) closeModal(); });

  global.addEventListener("keydown", function (e) {
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    if (e.key === "Escape") { if (ui.modalMode) closeModal(); else if (ui.drawerOpen) closeDrawer(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (ui.screen === "intro" && !ui.modalMode) { if (e.key === "Enter") { e.preventDefault(); startGameFromSetup(); } return; }
    const upper = e.key.toUpperCase();
    if (upper === "ENTER" || upper === "BACKSPACE" || /^[A-Z]$/.test(upper)) {
      if (upper === "ENTER" || upper === "BACKSPACE") e.preventDefault();
      handleKey(upper);
      const btn = $keyboard.querySelector('.key[data-key="' + (upper === "BACKSPACE" ? "BACK" : upper) + '"]');
      if (btn) { btn.classList.add("pressed"); setTimeout(function () { btn.classList.remove("pressed"); }, 95); }
    }
  });

  /* ---------------- Boot ---------------- */
  applyTheme();
  initLivingBg();
  renderIntro();
  probeServer();
})(window);
