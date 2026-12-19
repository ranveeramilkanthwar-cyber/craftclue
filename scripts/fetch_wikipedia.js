/* ==========================================================================
   Craftclue — Fast Polite Wikipedia Concept Fetcher (Node 18+, zero deps)
   Uses Wikipedia's official `action=query&list=search` (returns famous,
   high-relevance articles!) + `prop=extracts` batching (20/call) with
   429 backoff across ALL 20 world fields.
   Writes BOTH:
     1. js/dataset_wiki.js                      (browser single source)
     2. gpu_pipeline/data/wikipedia_clues.jsonl (PyTorch GPU training JSONL)
   ========================================================================== */
"use strict";

const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const UA = "Craftclue/1.0 (https://github.com/ranveeramilkanthwar-cyber/craftclue; educational quiz builder)";

// High-signal topic queries across all 20 world fields
const FIELD_QUERIES = {
  ai: ["artificial intelligence neural network", "machine learning transformer", "natural language processing"],
  python: ["programming language algorithm data structure", "software engineering compiler", "computer science syntax"],
  cyber: ["cryptography encryption cipher", "computer security network protocol", "internet authentication malware"],
  physics: ["classical mechanics thermodynamics", "optics electromagnetism", "quantum physics particle wave"],
  chemistry: ["chemical element periodic table", "organic chemistry molecule compound", "acid base catalyst reaction"],
  space: ["astronomy planet galaxy star", "solar system nebula comet", "spacecraft telescope orbit"],
  biology: ["biology cell genetics evolution", "botany ecology organism species", "zoology plant animal habitat"],
  medical: ["human anatomy organ bone muscle", "medicine disease immune vaccine", "pharmacology blood nerve cell"],
  math: ["mathematics geometry algebra calculus", "number theory topology prime", "probability statistics matrix"],
  engineering: ["mechanical electrical engineering", "robotics actuator sensor circuit", "civil structural turbine engine"],
  finance: ["economics finance banking market", "stock bond currency inflation", "accounting trade capital tax"],
  law: ["constitutional criminal law court", "international treaty statute judge", "parliament democracy politics"],
  history: ["ancient medieval world history", "empire dynasty civilization war", "archaeology renaissance revolution"],
  geo: ["geography landform river mountain", "desert island ocean climate", "capital city country continent"],
  psych: ["psychology emotion cognitive memory", "philosophy ethics consciousness", "perception behavior therapy"],
  literature: ["literature novel poetry drama", "literary genre rhetoric narrative", "linguistics mythology folklore"],
  arts: ["visual art painting sculpture", "architecture ceramic design", "drawing museum gallery craft"],
  music: ["musical instrument orchestra symphony", "music genre chord melody rhythm", "opera vocal percussion brass"],
  sports: ["olympic sport game ball match", "athletics track board game chess", "tournament stadium cycling tennis"],
  food: ["culinary dish fruit vegetable spice", "bread cheese beverage soup", "grain dessert cooking cuisine"]
};

const BANNED = new Set([
  "LIST", "DATA", "STUB", "HELP", "USER", "FILE", "TALK", "TEST", "NONE",
  "TYPE", "NAME", "AREA", "TIME", "YEAR", "DAYS", "WEEK", "WORD", "WORK",
  "LIFE", "VIEW", "SITE", "PAGE", "PART", "MAIN", "HOME", "FORM", "FREE",
  "HIGH", "FULL", "GOOD", "BEST", "MALE", "BLUE", "TRUE", "FAKE", "NEWS",
  "WIKI", "ZERO", "FIVE", "FOUR", "NINE", "ONCE", "JOHN", "PAUL", "MARY",
  "MARK", "ALSO", "MORE", "MOST", "SOME", "ONLY", "FROM", "WITH", "OVER"
]);

const DOMAIN_SHORT = {
  ai: "AI", python: "coding", cyber: "security", physics: "physics",
  chemistry: "chemistry", space: "space", biology: "biology", medical: "medical",
  math: "math", engineering: "engineering", finance: "economics", law: "law",
  history: "history", geo: "geography", psych: "psychology", literature: "literature",
  arts: "art", music: "music", sports: "sports", food: "culinary"
};

const EXISTING = new Set();
function loadExisting() {
  global.window = {};
  ["dataset_a.js", "dataset_b.js", "dataset_world_46.js", "dataset_world_78.js"].forEach((f) => {
    const p = path.join(ROOT, "js", f);
    if (fs.existsSync(p)) require(p);
  });
  [
    global.window.TOKENLE_DATASET_A,
    global.window.TOKENLE_DATASET_B,
    global.window.TOKENLE_DATASET_C,
    global.window.TOKENLE_DATASET_D
  ].forEach((arr) => {
    if (!Array.isArray(arr)) return;
    arr.forEach((x) => {
      if (x && x.word) EXISTING.add(String(x.word).toUpperCase().trim());
    });
  });
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function fetchJson(url, retries = 3) {
  for (let i = 0; i < retries; i++) {
    const res = await fetch(url, { headers: { "User-Agent": UA, "Accept": "application/json" } });
    if (res.status === 429 || res.status === 503) {
      const wait = 2500 * (i + 1);
      await sleep(wait);
      continue;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }
  throw new Error("Rate limited after retries");
}

async function searchTitles(query, limit = 50) {
  // Also harvest linked single-word concepts inside Wikipedia search results + titles!
  const url =
    `https://en.wikipedia.org/w/api.php?action=query&format=json&list=search` +
    `&srsearch=${encodeURIComponent(query)}&srnamespace=0&srlimit=${limit}`;
  const json = await fetchJson(url);
  const hits = (json.query && json.query.search) || [];
  const words = [];
  for (const h of hits) {
    const t = String(h.title || "").trim();
    if (/^[A-Za-z]{4,8}$/.test(t) && !(t === t.toUpperCase() && t.length <= 5)) {
      words.push(t);
    }
    // Extract clean single-word alphabetic tokens from snippet as bonus domain candidates
    const snip = String(h.snippet || "").replace(/<[^>]+>/g, " ");
    const tokens = snip.match(/\b[a-z]{5,8}\b/g) || [];
    for (const tok of tokens) {
      if (tok.length >= 5 && tok.length <= 8) {
        words.push(tok.charAt(0).toUpperCase() + tok.slice(1));
      }
    }
  }
  return words;
}

async function fetchBatchWithLinks(seedTitles) {
  const url =
    `https://en.wikipedia.org/w/api.php?action=query&format=json&redirects=1` +
    `&prop=extracts&exintro=1&explaintext=1&exsentences=2&titles=${encodeURIComponent(seedTitles.join("|"))}`;
  const json = await fetchJson(url);
  return (json.query && json.query.pages) || {};
}

function cleanClue(rawText, word) {
  if (!rawText) return null;
  let text = rawText
    .replace(/\r?\n/g, " ")
    .replace(/\([^()]{0,180}\)/g, "")
    .replace(/\s+/g, " ")
    .trim();

  const m = text.match(/^(.{30,220}?[.!?])(?:\s|$)/);
  if (!m) return null;
  let sent = m[1].trim();
  if (/may refer to|can refer to|is a list of|disambiguation|given name|surname|was an? (american|british|french|german|english|italian|russian|japanese|indian|chinese) /i.test(sent)) {
    return null;
  }
  if (/^in\s+[a-z\s,]+,\s+/i.test(sent)) {
    sent = sent.replace(/^in\s+[a-z\s,]+,\s+/i, "");
  }

  const esc = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const leadRe = new RegExp(`^(?:(?:a|an|the)\\s+)?${esc}(?:s|es|ed|ing)?\\s+(is|was|are|were|refers to|describes|denotes|represents|means)\\s+`, "i");
  const mLead = sent.match(leadRe);
  if (!mLead) return null;

  const verb = mLead[1].toLowerCase();
  let body = sent.slice(mLead[0].length).replace(/[.!?]+$/, "").trim();
  body = body.replace(new RegExp(esc, "gi"), "_".repeat(word.length));
  if (word.length >= 5) {
    const stem = word.slice(0, word.length - 1);
    body = body.replace(new RegExp(`\\b${stem}[a-z]{0,4}\\b`, "gi"), "_".repeat(word.length));
  }
  if (body.length < 22 || body.length > 180) return null;
  if ((body.match(/_{4,}/g) || []).length > 2) return null;

  // Reject vague junk
  if (/^(commonly|often|sometimes|also)\s+(known|called|used)/i.test(body)) return null;

  return { verb, body, def: body.charAt(0).toLowerCase() + body.slice(1) + "." };
}

function estimateDifficulty(word, body) {
  const rare = (word.match(/[JQXZVKW]/g) || []).length;
  const s = (word.length >= 7 ? 1 : 0) + (rare >= 1 ? 1 : 0) + (body.length > 125 ? 0.5 : 0);
  return s >= 1.5 ? 3 : s >= 0.8 ? 2 : 1;
}

async function main() {
  const targetPerField = Number(process.argv[2] || 20);
  loadExisting();
  console.log(`Loaded ${EXISTING.size} existing curated words. Target: ${targetPerField}/field across 20 fields.`);

  const wikiSeen = new Set();
  const collected = [];

  for (const [domain, queries] of Object.entries(FIELD_QUERIES)) {
    const candSet = new Map();
    for (const q of queries) {
      try {
        const words = await searchTitles(q, 25);
        for (const w of words) {
          const up = w.toUpperCase();
          if (!EXISTING.has(up) && !wikiSeen.has(up) && !BANNED.has(up) && !candSet.has(up)) {
            candSet.set(up, w);
          }
        }
      } catch (e) {
        console.warn(`  [${domain}] search warn: ${e.message}`);
      }
      await sleep(350);
    }

    // Prefer clean words first, batch 20 titles per extracts call (polite 450ms delay)
    const cands = Array.from(candSet.values()).slice(0, targetPerField * 4);
    let added = 0;

    for (let i = 0; i < cands.length && added < targetPerField; i += 20) {
      const batch = cands.slice(i, i + 20);
      try {
        const pages = await fetchBatchWithLinks(batch);
        for (const page of Object.values(pages)) {
          if (added >= targetPerField) break;
          if (!page || page.missing !== undefined || !page.title || !page.extract) continue;
          const title = String(page.title).trim();
          if (!/^[A-Za-z]{4,8}$/.test(title)) continue;
          const upper = title.toUpperCase();
          if (EXISTING.has(upper) || wikiSeen.has(upper) || BANNED.has(upper)) continue;

          const parsed = cleanClue(page.extract, title);
          if (!parsed) continue;

          const vowels = (upper.match(/[AEIOU]/g) || []).length;
          const fieldWord = DOMAIN_SHORT[domain].toUpperCase().includes(upper) || upper.includes(DOMAIN_SHORT[domain].toUpperCase())
            ? "Wikipedia"
            : DOMAIN_SHORT[domain];
          const qText = `Which ${upper.length}-letter ${fieldWord} term ${parsed.verb} ${parsed.body}?`
            .replace(/\s+\?/g, "?").replace(/\.+\?/g, "?");

          wikiSeen.add(upper);
          collected.push({
            word: upper,
            domain,
            tags: [domain],
            difficulty: estimateDifficulty(upper, parsed.body),
            q: qText,
            def: parsed.def,
            hint: `Wikipedia (${DOMAIN_SHORT[domain]}): ${upper.length} letters, ${vowels} vowel${vowels === 1 ? "" : "s"}, ends with "${upper[upper.length - 1]}".`,
            source: "wikipedia"
          });
          added++;
        }
      } catch (e) {
        console.warn(`  [${domain}] batch warn: ${e.message}`);
      }
      await sleep(450);
    }
    console.log(`  [${domain}] +${added} Wikipedia clues (total ${collected.length})`);
  }

  const jsOut = path.join(ROOT, "js", "dataset_wiki.js");
  const header =
    `/* ==========================================================================\n` +
    `   Tokenle World — Live English Wikipedia Dataset (${collected.length} clues)\n` +
    `   Source: https://en.wikipedia.org/w/api.php (CC BY-SA 4.0)\n` +
    `   Single source of truth for browser app + PyTorch GPU pipeline.\n` +
    `   ========================================================================== */\n`;
  fs.writeFileSync(jsOut, header + "window.TOKENLE_DATASET_WIKI = " + JSON.stringify(collected, null, 2) + ";\n", "utf8");

  const dataDir = path.join(ROOT, "gpu_pipeline", "data");
  fs.mkdirSync(dataDir, { recursive: true });
  const jsonlOut = path.join(dataDir, "wikipedia_clues.jsonl");
  fs.writeFileSync(jsonlOut, collected.map((x) => JSON.stringify(x)).join("\n") + "\n", "utf8");

  const byLen = {};
  for (const c of collected) byLen[c.word.length] = (byLen[c.word.length] || 0) + 1;
  console.log(`\nDONE! Saved ${collected.length} unique Wikipedia clues across all 20 fields.`);
  console.log("Lengths:", byLen);
}

main().catch((err) => { console.error(err); process.exit(1); });
