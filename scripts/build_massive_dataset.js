/* ==========================================================================
   Craftclue — Massive Streaming Dataset Builder
   Reads:
     1. Curated hand-written + Wikipedia JS packs (838 unique clues)
     2. gpu_pipeline/data/raw/jeopardy_hf.jsonl  (216,930 Jeopardy! clues!)
     3. gpu_pipeline/data/raw/sciq.jsonl         (13,679 SciQ science Q&As, optional)
     4. gpu_pipeline/data/raw/webster_compact.json (optional)
   Outputs:
     - gpu_pipeline/data/massive_all.jsonl       (FULL corpus for RTX 5050 GPU training!)
     - js/dataset_massive.js                     (balanced fast-loading browser pack!)
   ========================================================================== */
"use strict";

const fs = require("fs");
const path = require("path");
const readline = require("readline");

const ROOT = path.resolve(__dirname, "..");
const RAW_DIR = path.join(ROOT, "gpu_pipeline", "data", "raw");
const DATA_DIR = path.join(ROOT, "gpu_pipeline", "data");

const FIELD_PATTERNS = [
  ["ai", /\b(artificial intelligence|neural|robot|machine learning|algorithm|automation|android|cyborg|ai\b)/i],
  ["python", /\b(programming|python|coding|compiler|database|internet|website|bytes|binary|linux|unix|software|computer|app\b|server)/i],
  ["cyber", /\b(cipher|encrypt|security|password|hack|crypto|secret code|spy|espionage|protocol|firewall|network|malware)/i],
  ["space", /\b(planet|star|galaxy|astronomy|space|orbit|nasa|moon|lunar|solar|comet|asteroid|nebula|telescope|mars|jupiter|venus|saturn|mercury|eclipse|cosmos)/i],
  ["physics", /\b(physics|force|energy|gravity|light|optic|laser|wave|sound|heat|thermal|magnet|electric|volt|watt|joule|quantum|photon|nuclear|velocity|atom)/i],
  ["chemistry", /\b(chemistry|chemical|element|molecule|acid|alkali|compound|metal|alloy|gas|oxygen|carbon|hydrogen|gold|iron|periodic|enzyme|catalyst|oxide|crystal|symbol\s+[A-Z])/i],
  ["biology", /\b(biology|plant|animal|bird|fish|mammal|insect|reptile|tree|flower|forest|species|genus|cell|dna|gene|ecology|fungi|flora|fauna|botany|zoology|habitat)/i],
  ["medical", /\b(medicine|medical|anatomy|organ|bone|muscle|blood|heart|brain|lung|liver|kidney|disease|doctor|surgery|vaccine|symptom|vitamin|drug|health|body|tooth|skin)/i],
  ["math", /\b(math|geometry|algebra|calculus|number|triangle|circle|angle|prime|fraction|equation|polygon|theorem|statistics|probability|matrix|vector|ratio|digit)/i],
  ["engineering", /\b(engineering|machine|engine|bridge|dam|circuit|battery|turbine|aircraft|airplane|ship|train|car|tower|tool|wheel|gear|steel|concrete|mechanical|electronic|invent)/i],
  ["finance", /\b(finance|economic|bank|money|currency|stock|bond|market|tax|trade|business|company|brand|corp|dollar|euro|coin|price|profit|debt|loan|wealth|invest|budget|ceo)/i],
  ["law", /\b(law|legal|court|judge|jury|trial|crime|statute|treaty|constitution|senate|congress|parliament|president|govern|rights|vote|election|police|prison|lawyer|politic|supreme)/i],
  ["history", /\b(history|ancient|medieval|century|empire|dynasty|king|queen|emperor|pharaoh|war|battle|revolution|colonial|roman|greek|egypt|historic|archaeolog|bc\b|ad\b)/i],
  ["geo", /\b(geography|country|city|capital|river|mountain|lake|island|ocean|sea|desert|continent|state|border|peninsula|bay|gulf|volcano|glacier|climate|map|europe|asia|africa|america)/i],
  ["psych", /\b(psychology|mind|emotion|feeling|mood|memory|fear|phobia|dream|sleep|therapy|philosophy|ethics|moral|thought|mental|behavior|habit|stress|freud)/i],
  ["literature", /\b(literature|novel|book|author|poet|poem|poetry|story|fiction|myth|drama|play|shakespeare|writer|chapter|essay|magazine|newspaper|word|language|latin|french|greek|vocab)/i],
  ["arts", /\b(art\b|paint|painter|sculpt|statue|museum|gallery|architecture|building|design|photo|camera|film|movie|cinema|actor|actress|tv|television|cartoon|comic|fashion|color)/i],
  ["music", /\b(music|song|singer|band|instrument|piano|guitar|violin|drum|horn|jazz|rock|pop|opera|symphony|composer|melody|chord|album|choir|orchestra|rhythm|beat)/i],
  ["sports", /\b(sport|game|olympic|baseball|football|basketball|soccer|tennis|golf|hockey|boxing|chess|race|racing|athlete|coach|team|stadium|medal|trophy|champion|player|score|swim)/i],
  ["food", /\b(food|dish|eat|drink|beverage|fruit|vegetable|meat|fish|cheese|bread|cake|pie|soup|sauce|spice|herb|sweet|coffee|tea|wine|beer|cook|kitchen|recipe|meal|breakfast|dessert|candy|pasta|pizza)/i]
];

function classify(catText, clueText) {
  const combined = catText + " " + clueText;
  for (const [dom, re] of FIELD_PATTERNS) {
    if (re.test(combined)) return dom;
  }
  return "history";
}

function cleanText(s) {
  return String(s || "")
    .replace(/<[^>]+>/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#0?39;/g, "'")
    .replace(/\\"/g, '"')
    .replace(/\s+/g, " ")
    .trim();
}

function maskAnswer(text, word) {
  return text.replace(new RegExp(word, "gi"), "_".repeat(word.length));
}

function difficultyFrom(word, jeopValue) {
  let d = 1;
  if (jeopValue >= 800 || word.length >= 7) d = 2;
  if (jeopValue >= 1600 || (word.length >= 7 && /[JQXZ]/.test(word))) d = 3;
  return d;
}

async function processJeopardyJsonl(filePath, onEntry) {
  let rawCount = 0;
  const rl = readline.createInterface({ input: fs.createReadStream(filePath, "utf8"), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    rawCount++;
    let row;
    try { row = JSON.parse(line); } catch (_e) { continue; }
    let ans = cleanText(row.answer || "")
      .replace(/^(the|a|an)\s+/i, "")
      .replace(/["'().,!?]/g, "")
      .trim();
    if (!/^[A-Za-z]{4,8}$/.test(ans)) continue;
    const word = ans.toUpperCase();

    let q = cleanText(row.question || "").replace(/^['"]|['"]$/g, "").trim();
    if (q.length < 22 || q.length > 210) continue;
    if (/seen here|heard here|shown here|pictured|audio|video|this flag|this logo|clue crew|http:|www\./i.test(q)) continue;
    if (new RegExp(`\\b${word}\\b`, "i").test(q)) continue;

    const cat = cleanText(row.category || "");
    const dom = classify(cat, q);
    const valNum = Number(String(row.value || "").replace(/[^0-9]/g, "")) || 400;
    const qMasked = maskAnswer(q, word);
    const vowels = (word.match(/[AEIOU]/g) || []).length;

    onEntry({
      word,
      domain: dom,
      tags: [dom],
      difficulty: difficultyFrom(word, valNum),
      q: cat ? `[${cat}] ${qMasked}` : qMasked,
      def: `${cat ? cat + ": " : ""}${qMasked}`.slice(0, 180),
      hint: `Category: ${cat || dom} · ${word.length} letters, ${vowels} vowel${vowels === 1 ? "" : "s"}, starts with "${word[0]}".`,
      source: "jeopardy"
    }, q.length);
  }
  return rawCount;
}

async function processSciqJsonl(filePath, onEntry) {
  let rawCount = 0;
  const rl = readline.createInterface({ input: fs.createReadStream(filePath, "utf8"), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    rawCount++;
    let row;
    try { row = JSON.parse(line); } catch (_e) { continue; }
    let ans = cleanText(row.correct_answer || "").replace(/^(the|a|an)\s+/i, "").trim();
    if (!/^[A-Za-z]{4,8}$/.test(ans)) continue;
    const word = ans.toUpperCase();
    let q = cleanText(row.question || "");
    if (q.length < 18 || q.length > 220) continue;
    if (new RegExp(`\\b${word}\\b`, "i").test(q)) continue;
    const qMasked = maskAnswer(q, word);
    const dom = classify("science", qMasked);
    const support = cleanText(row.support || "").slice(0, 160);
    const vowels = (word.match(/[AEIOU]/g) || []).length;

    onEntry({
      word,
      domain: dom,
      tags: [dom],
      difficulty: word.length >= 7 ? 2 : 1,
      q: qMasked,
      def: support ? maskAnswer(support, word) : qMasked,
      hint: `SciQ (${dom}) · ${word.length} letters, ${vowels} vowel${vowels === 1 ? "" : "s"}, starts with "${word[0]}".`,
      source: "sciq"
    }, q.length);
  }
  return rawCount;
}

async function main() {
  global.window = {};
  const existingWords = new Set();
  const baseRows = [];
  ["dataset_a.js", "dataset_b.js", "dataset_world_46.js", "dataset_world_78.js", "dataset_wiki.js"].forEach((f) => {
    const p = path.join(ROOT, "js", f);
    if (fs.existsSync(p)) require(p);
  });
  [
    global.window.TOKENLE_DATASET_A,
    global.window.TOKENLE_DATASET_B,
    global.window.TOKENLE_DATASET_C,
    global.window.TOKENLE_DATASET_D,
    global.window.TOKENLE_DATASET_WIKI
  ].forEach((arr) => {
    if (!Array.isArray(arr)) return;
    arr.forEach((x) => {
      if (!x || !x.word) return;
      const w = String(x.word).toUpperCase().trim();
      if (!/^[A-Z]{4,8}$/.test(w) || existingWords.has(w)) return;
      existingWords.add(w);
      baseRows.push(x);
    });
  });

  fs.mkdirSync(DATA_DIR, { recursive: true });
  const jsonlPath = path.join(DATA_DIR, "massive_all.jsonl");
  const ws = fs.createWriteStream(jsonlPath, "utf8");

  let totalClues = 0;
  let jeopAdded = 0;
  let sciqAdded = 0;
  const seenKey = new Set();
  const allUniqueWords = new Set();

  // Browser balanced pack: up to 160 crisp unique words per domain (~3,200 extra playable words!)
  const browserByDom = {};
  const browserCapPerDom = 160;
  const browserPicked = [];
  const browserWords = new Set(existingWords);

  function addRow(entry, rawQLen) {
    const key = `${entry.word}|${(entry.q || "").slice(0, 38)}`;
    if (seenKey.has(key)) return false;
    seenKey.add(key);
    allUniqueWords.add(entry.word);
    ws.write(JSON.stringify(entry) + "\n");
    totalClues++;

    if (!browserWords.has(entry.word) && (browserByDom[entry.domain] || 0) < browserCapPerDom && rawQLen <= 135) {
      browserWords.add(entry.word);
      browserByDom[entry.domain] = (browserByDom[entry.domain] || 0) + 1;
      browserPicked.push(entry);
    }
    return true;
  }

  for (const r of baseRows) addRow(r, (r.q || "").length);

  const jeopFile = path.join(RAW_DIR, "jeopardy_hf.jsonl");
  if (fs.existsSync(jeopFile)) {
    const rawN = await processJeopardyJsonl(jeopFile, (e, ql) => { if (addRow(e, ql)) jeopAdded++; });
    console.log(`Jeopardy! raw: ${rawN.toLocaleString()} -> clean clues kept: ${jeopAdded.toLocaleString()}`);
  }

  const sciqFile = path.join(RAW_DIR, "sciq.jsonl");
  if (fs.existsSync(sciqFile)) {
    const rawN = await processSciqJsonl(sciqFile, (e, ql) => { if (addRow(e, ql)) sciqAdded++; });
    console.log(`SciQ raw: ${rawN.toLocaleString()} -> clean clues kept: ${sciqAdded.toLocaleString()}`);
  }

  await new Promise((res) => ws.end(res));

  const jsOut = path.join(ROOT, "js", "dataset_massive.js");
  const header =
    `/* ==========================================================================\n` +
    `   Craftclue — Massive Jeopardy! + SciQ Browser Pack (${browserPicked.length} clues)\n` +
    `   Full training corpus (${totalClues.toLocaleString()} clues) in gpu_pipeline/data/massive_all.jsonl\n` +
    `   ========================================================================== */\n`;
  fs.writeFileSync(jsOut, header + "window.TOKENLE_DATASET_MASSIVE = " + JSON.stringify(browserPicked) + ";\n", "utf8");

  console.log("\n=== MASSIVE DATASET COMPLETE ===");
  console.log(`Curated + Wikipedia:       ${baseRows.length.toLocaleString()}`);
  console.log(`Jeopardy! 4-8L clues:      ${jeopAdded.toLocaleString()}`);
  console.log(`SciQ science 4-8L clues:   ${sciqAdded.toLocaleString()}`);
  console.log(`TOTAL GPU TRAINING CLUES:  ${totalClues.toLocaleString()} (${allUniqueWords.size.toLocaleString()} unique words!)`);
  console.log(`Browser bundle added:      ${browserPicked.length.toLocaleString()} (balanced across 20 fields)`);
}

main().catch((err) => { console.error(err); process.exit(1); });
