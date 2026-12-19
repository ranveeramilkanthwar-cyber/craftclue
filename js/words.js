/* ==========================================================================
   Tokenle (AI Wordle) — Curated 5-Letter AI Dictionary & Word Packs
   ========================================================================== */
(function (global) {
  "use strict";

  const AI_WORDS = [
    {
      word: "SOLVE",
      slug: "solve",
      category: "Optimization",
      difficulty: 1,
      definition: "Find a valid answer or optimal policy for a task.",
      example: "Search algorithms and RL agents aim to solve complex decision environments.",
      analogy: "Like discovering the cleanest route out of a maze with the fewest wrong turns.",
      related: ["STATE", "VALUE", "AGENT", "LOGIC"]
    },
    {
      word: "TOKEN",
      slug: "token",
      category: "LLMs",
      difficulty: 1,
      definition: "The basic unit of text (word, subword, or character) processed by a language model.",
      example: "The prompt was split into 128 tokens before entering the transformer.",
      analogy: "Like LEGO bricks of language that models snap together to read and write.",
      related: ["EMBED", "MODEL", "CHAIN", "SCALE"]
    },
    {
      word: "MODEL",
      slug: "model",
      category: "Core ML",
      difficulty: 1,
      definition: "A mathematical representation trained on data to make predictions or generate content.",
      example: "They fine-tuned the base model on domain-specific support tickets.",
      analogy: "Like a seasoned chef's intuition distilled from tasting thousands of dishes.",
      related: ["TRAIN", "INFER", "LAYER", "SCORE"]
    },
    {
      word: "AGENT",
      slug: "agent",
      category: "Autonomy",
      difficulty: 1,
      definition: "An AI system capable of planning, using tools, and taking actions toward a goal.",
      example: "The coding agent ran tests automatically after patching the bug.",
      analogy: "Like an assistant who doesn't just draft an email—it checks your calendar and sends it.",
      related: ["TOOLS", "CHAIN", "STATE", "SOLVE"]
    },
    {
      word: "LAYER",
      slug: "layer",
      category: "Neural Nets",
      difficulty: 1,
      definition: "A stacked collection of artificial neurons transforming inputs into higher-level features.",
      example: "Self-attention layers allow transformers to weigh context across the sequence.",
      analogy: "Like floors in a glass factory where each level refines raw input a bit further.",
      related: ["DENSE", "DEPTH", "NODES", "MODEL"]
    },
    {
      word: "TRAIN",
      slug: "train",
      category: "Core ML",
      difficulty: 1,
      definition: "Iteratively adjust model parameters on data to minimize a loss function.",
      example: "They trained the classifier for 12 epochs using AdamW.",
      analogy: "Like practicing free throws and adjusting your aim after every miss.",
      related: ["EPOCH", "BATCH", "LEARN", "ALPHA"]
    },
    {
      word: "EPOCH",
      slug: "epoch",
      category: "Core ML",
      difficulty: 2,
      definition: "One complete pass through the entire training dataset during model optimization.",
      example: "Validation accuracy plateaued after epoch 8, so early stopping kicked in.",
      analogy: "Like reading an entire textbook from cover to cover once before taking the quiz.",
      related: ["BATCH", "TRAIN", "SCORE", "DELTA"]
    },
    {
      word: "BATCH",
      slug: "batch",
      category: "Core ML",
      difficulty: 1,
      definition: "A subset of training examples processed together before updating model weights.",
      example: "Doubling the batch size improved GPU throughput during pretraining.",
      analogy: "Like grading a stack of 32 quizzes at once before adjusting the lesson plan.",
      related: ["EPOCH", "TRAIN", "SHARD", "SCALE"]
    },
    {
      word: "SCALE",
      slug: "scale",
      category: "Systems",
      difficulty: 1,
      definition: "Increase model size, data, or compute capacity while maintaining reliable performance.",
      example: "Scaling laws describe how loss drops predictably with extra compute.",
      analogy: "Like widening a highway while keeping every traffic light smoothly synchronized.",
      related: ["SHARD", "CLOUD", "MODEL", "BATCH"]
    },
    {
      word: "GRAPH",
      slug: "graph",
      category: "Optimization",
      difficulty: 1,
      definition: "A structure of nodes connected by edges used to model relationships and computation.",
      example: "PyTorch traces tensor operations into a dynamic computation graph.",
      analogy: "Like a subway map showing stations and the tracks connecting them.",
      related: ["NODES", "EDGES", "STATE", "TRACE"]
    },
    {
      word: "EMBED",
      slug: "embed",
      category: "LLMs",
      difficulty: 2,
      definition: "Map discrete items like words or images into dense numerical vectors that capture meaning.",
      example: "We embed every document chunk so semantic search can match intent.",
      analogy: "Like pinning books in a room where similar topics sit close on the same shelf.",
      related: ["TOKEN", "INDEX", "QUERY", "DENSE"]
    },
    {
      word: "QUERY",
      slug: "query",
      category: "LLMs",
      difficulty: 1,
      definition: "A request vector or search prompt used to retrieve matching keys and values.",
      example: "In attention, each token's query scores how strongly it attends to other keys.",
      analogy: "Like calling out a question across a library to see which shelves light up.",
      related: ["INDEX", "VALUE", "EMBED", "FETCH"]
    },
    {
      word: "INDEX",
      slug: "index",
      category: "Systems",
      difficulty: 1,
      definition: "An organized lookup structure enabling fast search across large vector or text stores.",
      example: "An HNSW vector index cut retrieval latency from 240ms to 12ms.",
      analogy: "Like the back-of-book index that jumps you straight to page 142.",
      related: ["QUERY", "CACHE", "FETCH", "EMBED"]
    },
    {
      word: "NOISE",
      slug: "noise",
      category: "Data Science",
      difficulty: 1,
      definition: "Random variation or unwanted artifacts mixed into data or diffusion latents.",
      example: "Diffusion models generate images by gradually removing Gaussian noise.",
      analogy: "Like radio static obscuring the melody you are trying to hear.",
      related: ["IMAGE", "DRIFT", "SCORE", "SIGMA"]
    },
    {
      word: "SCORE",
      slug: "score",
      category: "Data Science",
      difficulty: 1,
      definition: "A numerical evaluation measuring model confidence, quality, or prediction fit.",
      example: "The candidate reached an F1 score of 0.94 on the held-out set.",
      analogy: "Like a gymnast's scorecard summarizing execution across every judge.",
      related: ["VALUE", "LABEL", "MODEL", "BOOST"]
    },
    {
      word: "STACK",
      slug: "stack",
      category: "Systems",
      difficulty: 1,
      definition: "A last-in-first-out data structure, or the layered suite of tools powering an app.",
      example: "Our inference stack pairs vLLM with a quantized checkpoint.",
      analogy: "Like a pile of clean plates where the top plate always comes off first.",
      related: ["QUEUE", "CACHE", "CLOUD", "FRAME"]
    },
    {
      word: "CACHE",
      slug: "cache",
      category: "Systems",
      difficulty: 1,
      definition: "Fast temporary memory storing previously computed results or KV attention states.",
      example: "Prefix caching eliminated redundant prompt processing for shared templates.",
      analogy: "Like keeping your most-used spice jars right beside the stove.",
      related: ["INDEX", "FETCH", "TOKEN", "SCALE"]
    },
    {
      word: "SHARD",
      slug: "shard",
      category: "Systems",
      difficulty: 2,
      definition: "Split a large dataset or model tensor across multiple devices for parallel execution.",
      example: "Tensor parallelism shards wide attention matrices across eight GPUs.",
      analogy: "Like handing chapters of a giant puzzle to different teammates at the same time.",
      related: ["SCALE", "BATCH", "SPLIT", "CLOUD"]
    },
    {
      word: "QUANT",
      slug: "quant",
      category: "Optimization",
      difficulty: 3,
      definition: "Short for quantization: compressing weights to lower precision (e.g., FP16 to INT4).",
      example: "4-bit quant halved VRAM usage while preserving nearly full benchmark accuracy.",
      analogy: "Like rounding recipes to the nearest teaspoon so you can cook faster with less clutter.",
      related: ["PRUNE", "FLOAT", "BYTES", "INFER"]
    },
    {
      word: "PRUNE",
      slug: "prune",
      category: "Optimization",
      difficulty: 2,
      definition: "Remove low-importance weights, neurons, or search branches to speed up a model.",
      example: "Structured pruning trimmed 30% of channels with negligible accuracy loss.",
      analogy: "Like trimming dead twigs from a bonsai so the strongest branches thrive.",
      related: ["QUANT", "DENSE", "LAYER", "GRAPH"]
    },
    {
      word: "ALIGN",
      slug: "align",
      category: "LLMs",
      difficulty: 2,
      definition: "Steer model behavior so outputs match human intent, helpfulness, and safety values.",
      example: "Preference tuning helps align chat assistants with concise, honest responses.",
      analogy: "Like calibrating a compass needle so it always points true north.",
      related: ["GUARD", "AGENT", "TOKEN", "SCORE"]
    },
    {
      word: "INFER",
      slug: "infer",
      category: "Core ML",
      difficulty: 2,
      definition: "Run a trained model on new unseen input to produce predictions or generated text.",
      example: "Fast inference engines batch incoming requests continuously.",
      analogy: "Like taking the final exam after weeks of studying.",
      related: ["MODEL", "TRAIN", "CACHE", "QUANT"]
    },
    {
      word: "LABEL",
      slug: "label",
      category: "Data Science",
      difficulty: 1,
      definition: "The ground-truth category or target answer assigned to a training example.",
      example: "Human annotators verified each sentiment label before fine-tuning.",
      analogy: "Like writing the name of each fruit on the jar before memorizing them.",
      related: ["CLASS", "SCORE", "NOISE", "TRAIN"]
    },
    {
      word: "INPUT",
      slug: "input",
      category: "Core ML",
      difficulty: 1,
      definition: "The raw data, prompt, pixels, or feature vector fed into a model.",
      example: "Normalizing every input feature prevented exploding gradients.",
      analogy: "Like the ingredients placed on the counter before a recipe starts.",
      related: ["FRAME", "TOKEN", "STATE", "ARRAY"]
    },
    {
      word: "STATE",
      slug: "state",
      category: "Autonomy",
      difficulty: 1,
      definition: "A snapshot of variables describing an environment, agent memory, or RNN hidden vector.",
      example: "The hidden state carries context from earlier steps in the sequence.",
      analogy: "Like a board game photo capturing where every single piece currently stands.",
      related: ["AGENT", "VALUE", "LOGIC", "SOLVE"]
    },
    {
      word: "VALUE",
      slug: "value",
      category: "Optimization",
      difficulty: 1,
      definition: "Expected future reward in RL, or the payload retrieved in attention mechanisms.",
      example: "The critic network estimates the value of taking each action.",
      analogy: "Like knowing how strong a chess position is several moves ahead.",
      related: ["QUERY", "STATE", "SOLVE", "SCORE"]
    },
    {
      word: "LOGIC",
      slug: "logic",
      category: "Autonomy",
      difficulty: 1,
      definition: "Formal rules of inference and reasoning used to deduce valid conclusions.",
      example: "Neuro-symbolic systems combine neural perception with formal logic checks.",
      analogy: "Like stacking clean dominoes so each true step knocks over the next.",
      related: ["SOLVE", "GUARD", "CHAIN", "TRACE"]
    },
    {
      word: "FRAME",
      slug: "frame",
      category: "Vision",
      difficulty: 1,
      definition: "A single still image in a video stream, or a tabular DataFrame of features.",
      example: "The tracker processes 30 frames per second to follow moving objects.",
      analogy: "Like one photograph inside a classic flipbook animation.",
      related: ["VIDEO", "IMAGE", "PIXEL", "INPUT"]
    },
    {
      word: "NODES",
      slug: "nodes",
      category: "Neural Nets",
      difficulty: 1,
      definition: "Individual vertices in a graph or neural units that aggregate incoming signals.",
      example: "Graph neural networks pass messages between neighboring nodes.",
      analogy: "Like fireflies flashing signals to their closest neighbors in a field.",
      related: ["EDGES", "GRAPH", "LAYER", "DENSE"]
    },
    {
      word: "EDGES",
      slug: "edges",
      category: "Vision",
      difficulty: 1,
      definition: "Connections linking graph nodes, or sharp brightness boundaries in an image.",
      example: "Early convolution filters specialize in detecting horizontal and vertical edges.",
      analogy: "Like pencil outlines that define the shape before shading begins.",
      related: ["NODES", "GRAPH", "PIXEL", "IMAGE"]
    },
    {
      word: "DEPTH",
      slug: "depth",
      category: "Neural Nets",
      difficulty: 1,
      definition: "Number of sequential layers in a network, or scene distance estimated per pixel.",
      example: "Residual skips make it practical to train networks with great depth.",
      analogy: "Like counting how many layers of glass light travels through.",
      related: ["LAYER", "DENSE", "FRAME", "SCALE"]
    },
    {
      word: "DENSE",
      slug: "dense",
      category: "Neural Nets",
      difficulty: 2,
      definition: "Fully connected layers or compact vectors where most entries are non-zero.",
      example: "Dense retrieval compares continuous vectors rather than exact keywords.",
      analogy: "Like a packed suitcase where every corner holds useful information.",
      related: ["EMBED", "LAYER", "PRUNE", "ARRAY"]
    },
    {
      word: "ALPHA",
      slug: "alpha",
      category: "Optimization",
      difficulty: 2,
      definition: "Common symbol for learning rate, regularization strength, or smoothing factor.",
      example: "Setting alpha too high caused the optimizer to bounce past the minimum.",
      analogy: "Like the stride length you take while walking downhill in the fog.",
      related: ["DELTA", "GAMMA", "SIGMA", "THETA"]
    },
    {
      word: "DELTA",
      slug: "delta",
      category: "Optimization",
      difficulty: 2,
      definition: "The change or difference between two values, weights, or consecutive steps.",
      example: "LoRA learns a compact low-rank weight delta on top of frozen layers.",
      analogy: "Like comparing yesterday's thermometer reading to today's.",
      related: ["ALPHA", "THETA", "DRIFT", "PATCH"]
    },
    {
      word: "GAMMA",
      slug: "gamma",
      category: "Optimization",
      difficulty: 3,
      definition: "Discount factor for future rewards in reinforcement learning, or kernel spread.",
      example: "With gamma near 0.99, the agent values long-term rewards almost as much as instant ones.",
      analogy: "Like deciding how much tomorrow's bonus matters compared to a cookie now.",
      related: ["ALPHA", "VALUE", "STATE", "SOLVE"]
    },
    {
      word: "SIGMA",
      slug: "sigma",
      category: "Data Science",
      difficulty: 2,
      definition: "Standard deviation measuring spread, or shorthand for the sigmoid activation.",
      example: "Outliers beyond three sigma were inspected before normalizing.",
      analogy: "Like measuring how widely darts scatter around the bullseye.",
      related: ["NOISE", "ALPHA", "SCORE", "DELTA"]
    },
    {
      word: "THETA",
      slug: "theta",
      category: "Optimization",
      difficulty: 2,
      definition: "Standard mathematical symbol representing the learnable parameters of a model.",
      example: "Gradient descent updates theta opposite the direction of steepest loss.",
      analogy: "Like all the tuning knobs on a massive studio mixing board.",
      related: ["MODEL", "DELTA", "ALPHA", "TRAIN"]
    },
    {
      word: "ARRAY",
      slug: "array",
      category: "Core ML",
      difficulty: 1,
      definition: "An ordered block of numbers arranged in one or more dimensions (foundation of tensors).",
      example: "Every image batch enters the pipeline as a 4D numeric array.",
      analogy: "Like a neat egg carton where every slot has a numbered address.",
      related: ["FLOAT", "DENSE", "TUPLE", "INPUT"]
    },
    {
      word: "FLOAT",
      slug: "float",
      category: "Systems",
      difficulty: 1,
      definition: "Floating-point number format used to store neural weights with fractional precision.",
      example: "Switching weights from 32-bit float to BF16 doubled training speed.",
      analogy: "Like scientific notation letting one box hold tiny atoms or huge galaxies.",
      related: ["BYTES", "QUANT", "ARRAY", "SCALE"]
    },
    {
      word: "BYTES",
      slug: "bytes",
      category: "Systems",
      difficulty: 1,
      definition: "Fundamental 8-bit units of digital storage measuring files, prompts, and VRAM.",
      example: "UTF-8 encodes common English letters in single bytes.",
      analogy: "Like standard shipping envelopes measured in groups of eight light switches.",
      related: ["FLOAT", "CACHE", "SHARD", "QUANT"]
    },
    {
      word: "DEBUG",
      slug: "debug",
      category: "Systems",
      difficulty: 1,
      definition: "Trace, diagnose, and fix unexpected behavior, tensor mismatches, or bugs in code.",
      example: "Overfitting one single batch is a classic trick to debug a neural net.",
      analogy: "Like playing detective with a magnifying glass along a circuit board.",
      related: ["TRACE", "PATCH", "STACK", "LOGIC"]
    },
    {
      word: "PARSE",
      slug: "parse",
      category: "LLMs",
      difficulty: 1,
      definition: "Analyze raw text into structured tokens, JSON objects, or syntax trees.",
      example: "Structured outputs make it safe to parse tool arguments reliably.",
      analogy: "Like turning a messy grocery note into a sorted checklist.",
      related: ["TOKEN", "SPLIT", "PATCH", "TOOLS"]
    },
    {
      word: "SPLIT",
      slug: "split",
      category: "Data Science",
      difficulty: 1,
      definition: "Partition datasets into train, validation, and test subsets to prevent leakage.",
      example: "Use a time-based split for forecasting so the future never leaks into training.",
      analogy: "Like setting aside sealed practice exams before peeking at the answer key.",
      related: ["MERGE", "SHARD", "LABEL", "SCORE"]
    },
    {
      word: "MERGE",
      slug: "merge",
      category: "LLMs",
      difficulty: 2,
      definition: "Combine token pairs in BPE tokenizers, or blend fine-tuned model weights together.",
      example: "Byte-pair encoding iteratively merges the most frequent character pairs.",
      analogy: "Like braiding two separate strands into one stronger cord.",
      related: ["SPLIT", "TOKEN", "PATCH", "DELTA"]
    },
    {
      word: "FETCH",
      slug: "fetch",
      category: "Systems",
      difficulty: 1,
      definition: "Retrieve external context, documents, or cached embeddings on demand.",
      example: "The RAG pipeline fetches the top 5 passages before calling the model.",
      analogy: "Like sending a runner to bring back the exact folder you asked for.",
      related: ["QUERY", "INDEX", "CACHE", "TOOLS"]
    },
    {
      word: "QUEUE",
      slug: "queue",
      category: "Systems",
      difficulty: 1,
      definition: "A first-in-first-out waiting line coordinating inference requests or worker jobs.",
      example: "Request batchers pull prompts from a priority queue to cut tail latency.",
      analogy: "Like customers lining up neatly at a coffee counter.",
      related: ["STACK", "FETCH", "SCALE", "BATCH"]
    },
    {
      word: "CLOUD",
      slug: "cloud",
      category: "Systems",
      difficulty: 1,
      definition: "Remote on-demand compute clusters hosting GPU training and API endpoints.",
      example: "They burst bursty evaluation suites onto cloud accelerators.",
      analogy: "Like plugging into the city power grid instead of building your own generator.",
      related: ["SCALE", "SHARD", "CACHE", "STACK"]
    },
    {
      word: "DRIFT",
      slug: "drift",
      category: "Data Science",
      difficulty: 2,
      definition: "Gradual shift in live input data distribution that degrades deployed model accuracy.",
      example: "Monitoring caught seasonal data drift after the holiday rush.",
      analogy: "Like a sailboat slowly sliding off course when the wind shifts.",
      related: ["NOISE", "DELTA", "SCORE", "GUARD"]
    },
    {
      word: "BOOST",
      slug: "boost",
      category: "Data Science",
      difficulty: 2,
      definition: "Ensemble strategy that trains weak learners sequentially to fix earlier errors.",
      example: "Gradient boosted trees still dominate many structured tabular tasks.",
      analogy: "Like study partners who focus hardest on the questions the previous friend missed.",
      related: ["SCORE", "MODEL", "TRAIN", "LEARN"]
    },
    {
      word: "LEARN",
      slug: "learn",
      category: "Core ML",
      difficulty: 1,
      definition: "Discover generalizable patterns from experience or data without rigid rules.",
      example: "Self-supervised objectives let models learn rich representations from raw text.",
      analogy: "Like recognizing any breed of dog after seeing enough park photos.",
      related: ["TRAIN", "MODEL", "BOOST", "INFER"]
    },
    {
      word: "TRACE",
      slug: "trace",
      category: "Autonomy",
      difficulty: 2,
      definition: "Recorded step-by-step log of prompts, tool calls, and reasoning inside an agent run.",
      example: "Inspecting the execution trace revealed why the search tool looped twice.",
      analogy: "Like breadcrumbs showing every turn taken through a forest.",
      related: ["DEBUG", "AGENT", "CHAIN", "GRAPH"]
    },
    {
      word: "GUARD",
      slug: "guard",
      category: "LLMs",
      difficulty: 2,
      definition: "Safety checks and policy filters validating model inputs and outputs at runtime.",
      example: "An output guard blocked sensitive tokens from leaving the API.",
      analogy: "Like lane bumpers keeping a bowling ball safely on track.",
      related: ["ALIGN", "LOGIC", "DRIFT", "TOOLS"]
    },
    {
      word: "CHAIN",
      slug: "chain",
      category: "Autonomy",
      difficulty: 1,
      definition: "Sequential pipeline connecting multiple prompts, steps, or reasoning links together.",
      example: "A chain-of-thought prompt breaks a multi-step math puzzle into clear parts.",
      analogy: "Like an assembly line where each station builds on the last output.",
      related: ["AGENT", "TRACE", "TOOLS", "TOKEN"]
    },
    {
      word: "TOOLS",
      slug: "tools",
      category: "Autonomy",
      difficulty: 1,
      definition: "External APIs, calculators, or browsers that an AI agent invokes to act in the world.",
      example: "Giving the assistant search and code tools boosted accuracy dramatically.",
      analogy: "Like a carpenter's utility belt extending what hands alone can build.",
      related: ["AGENT", "FETCH", "CHAIN", "PARSE"]
    },
    {
      word: "PATCH",
      slug: "patch",
      category: "Vision",
      difficulty: 2,
      definition: "A small square grid of pixels fed as a token into Vision Transformers (or a code diff).",
      example: "ViT splits every image into 16x16 patches before linear projection.",
      analogy: "Like slicing a poster into postage stamps so a reader can scan each one.",
      related: ["PIXEL", "IMAGE", "TOKEN", "DEBUG"]
    },
    {
      word: "IMAGE",
      slug: "image",
      category: "Vision",
      difficulty: 1,
      definition: "A 2D grid of color pixels processed by vision encoders or diffusion generators.",
      example: "Contrastive pretraining links each image directly to its caption.",
      analogy: "Like a mosaic built from thousands of tiny painted tiles.",
      related: ["PIXEL", "PATCH", "FRAME", "EDGES"]
    },
    {
      word: "AUDIO",
      slug: "audio",
      category: "Core ML",
      difficulty: 1,
      definition: "Waveform or spectrogram signal used in speech recognition and voice synthesis.",
      example: "Streaming audio tokens enable low-latency spoken conversations.",
      analogy: "Like ripples moving across water translated into numbers over time.",
      related: ["NOISE", "FRAME", "VIDEO", "INPUT"]
    },
    {
      word: "VIDEO",
      slug: "video",
      category: "Vision",
      difficulty: 1,
      definition: "Temporal sequence of visual frames paired with motion cues and often audio.",
      example: "Spatiotemporal attention tracks objects cleanly across long video clips.",
      analogy: "Like a necklace of still photos strung in chronological order.",
      related: ["FRAME", "IMAGE", "AUDIO", "PIXEL"]
    },
    {
      word: "PIXEL",
      slug: "pixel",
      category: "Vision",
      difficulty: 1,
      definition: "Smallest addressable dot of color intensity inside a digital image grid.",
      example: "Each RGB pixel holds three intensity values for red, green, and blue.",
      analogy: "Like a single colored stitch inside a woven tapestry.",
      related: ["IMAGE", "PATCH", "EDGES", "FRAME"]
    },
    {
      word: "FOCUS",
      slug: "focus",
      category: "Neural Nets",
      difficulty: 1,
      definition: "Selective weighting of salient context—the intuitive heart of attention mechanisms.",
      example: "Multi-head attention lets the model focus on grammar and facts simultaneously.",
      analogy: "Like aiming a stage spotlight straight onto the key actor.",
      related: ["QUERY", "LAYER", "DENSE", "SCALE"]
    }
  ];

  /* Packs for /modes */
  const WORD_PACKS = [
    {
      id: "all",
      name: "All AI Terms",
      subtitle: "Complete 60-word dictionary spanning every AI discipline.",
      categories: null,
      badge: "Full Deck"
    },
    {
      id: "llms",
      name: "LLMs & Agents",
      subtitle: "Tokens, embeddings, alignment, chains, tools, and reasoning.",
      categories: ["LLMs", "Autonomy"],
      badge: "Popular"
    },
    {
      id: "core",
      name: "Core ML & Data",
      subtitle: "Training loops, epochs, batches, labels, noise, and drift.",
      categories: ["Core ML", "Data Science"],
      badge: "Foundations"
    },
    {
      id: "neural",
      name: "Neural Nets & Vision",
      subtitle: "Layers, nodes, edges, depth, patches, pixels, and frames.",
      categories: ["Neural Nets", "Vision"],
      badge: "Visual"
    },
    {
      id: "systems",
      name: "Optimization & Systems",
      subtitle: "Solve, quant, prune, shards, caching, floats, and graphs.",
      categories: ["Optimization", "Systems"],
      badge: "Advanced"
    }
  ];

  /* Curated past daily archive (leading up to 2026-12-19 = SOLVE) */
  const ARCHIVE_SCHEDULE = [
    { date: "2026-12-19", number: 48, word: "SOLVE", label: "Today" },
    { date: "2026-12-18", number: 47, word: "TOKEN" },
    { date: "2026-12-17", number: 46, word: "MODEL" },
    { date: "2026-12-16", number: 45, word: "AGENT" },
    { date: "2026-12-15", number: 44, word: "LAYER" },
    { date: "2026-12-14", number: 43, word: "EMBED" },
    { date: "2026-12-13", number: 42, word: "EPOCH" },
    { date: "2026-12-12", number: 41, word: "QUANT" },
    { date: "2026-12-11", number: 40, word: "ALIGN" },
    { date: "2026-12-10", number: 39, word: "INFER" },
    { date: "2026-12-09", number: 38, word: "GRAPH" },
    { date: "2026-12-08", number: 37, word: "CACHE" },
    { date: "2026-12-07", number: 36, word: "SHARD" },
    { date: "2026-12-06", number: 35, word: "PRUNE" },
    { date: "2026-12-05", number: 34, word: "NOISE" },
    { date: "2026-12-04", number: 33, word: "DRIFT" },
    { date: "2026-12-03", number: 32, word: "PATCH" },
    { date: "2026-12-02", number: 31, word: "TRACE" }
  ];

  /* Generous supplementary valid 5-letter English guesses (includes all reel guesses!) */
  const VALID_EXTRA_WORDS = [
    "LOWER", "WHOLE", "ALLOW", "ABOUT", "ABOVE", "ABUSE", "ACTOR", "ACUTE", "ADAPT", "ADIEU",
    "ADMIT", "ADOPT", "ADULT", "AFTER", "AGAIN", "AGREE", "AHEAD", "ALARM", "ALBUM", "ALERT",
    "ALIEN", "ALIKE", "ALIVE", "ALONE", "ALONG", "ALTER", "AMBER", "AMEND", "ANGEL", "ANGER",
    "ANGLE", "ANGRY", "APART", "APPLE", "APPLY", "ARENA", "ARGUE", "ARISE", "ARMOR", "AROSE",
    "ASIDE", "ASSET", "ATLAS", "AVOID", "AWAKE", "AWARD", "AWARE", "BASIC", "BASIS", "BEACH",
    "BEGIN", "BEING", "BELOW", "BENCH", "BIRTH", "BLACK", "BLADE", "BLAME", "BLANK", "BLAST",
    "BLEND", "BLIND", "BLOCK", "BLOOD", "BOARD", "BOUND", "BRAIN", "BRAND", "BRAVE", "BREAD",
    "BREAK", "BREED", "BRIEF", "BRING", "BROAD", "BROKE", "BROWN", "BUILD", "BUILT", "BUYER",
    "CABLE", "CANDY", "CARRY", "CATCH", "CAUSE", "CHAIR", "CHART", "CHASE", "CHEAP", "CHECK",
    "CHEST", "CHIEF", "CHILD", "CHIPS", "CHOSE", "CIVIL", "CLAIM", "CLASS", "CLEAN", "CLEAR",
    "CLICK", "CLIMB", "CLOCK", "CLOSE", "COACH", "COAST", "CODES", "COLOR", "CORAL", "COULD",
    "COUNT", "COURT", "COVER", "CRAFT", "CRANE", "CRASH", "CRAZY", "CREAM", "CRIME", "CROSS",
    "CROWD", "CROWN", "CURVE", "CYCLE", "DAILY", "DANCE", "DATED", "DEALT", "DEATH", "DECOR",
    "DELAY", "DEPOT", "DEPTH", "DIGIT", "DOING", "DOUBT", "DOZEN", "DRAFT", "DRAIN", "DRAMA",
    "DRAWN", "DREAM", "DRESS", "DRILL", "DRINK", "DRIVE", "DROVE", "DYING", "EAGER", "EARLY",
    "EARTH", "EIGHT", "ELITE", "EMPTY", "ENEMY", "ENJOY", "ENTER", "ENTRY", "EQUAL", "ERROR",
    "EVENT", "EVERY", "EXACT", "EXIST", "EXTRA", "FAITH", "FALSE", "FAULT", "FIBER", "FIELD",
    "FIFTH", "FIFTY", "FIGHT", "FINAL", "FIRST", "FIXED", "FLASH", "FLEET", "FLESH", "FLIGHT",
    "FLOOR", "FLOUR", "FLUID", "FORCE", "FORTH", "FORUM", "FOUND", "FRANK", "FRAUD", "FRESH",
    "FRONT", "FRUIT", "FULLY", "FUNNY", "GIANT", "GIVEN", "GLASS", "GLOBE", "GLORY", "GOING",
    "GRACE", "GRADE", "GRAIN", "GRAND", "GRANT", "GRASS", "GREAT", "GREEN", "GROSS", "GROUP",
    "GROWN", "GUESS", "GUEST", "GUIDE", "GUILT", "HABIT", "HAPPY", "HEART", "HEAVY", "HELLO",
    "HENCE", "HORSE", "HOTEL", "HOUSE", "HUMAN", "HUMOR", "IDEAL", "INNER", "INPUT", "IRATE",
    "ISSUE", "JOINT", "JUDGE", "JUICE", "KNIFE", "KNOCK", "KNOWN", "LARGE", "LASER", "LATER",
    "LAUGH", "LEAVE", "LEGAL", "LEMON", "LEVEL", "LIGHT", "LIMIT", "LINKS", "LIVED", "LIVER",
    "LOCAL", "LOOSE", "LOVER", "LOYAL", "LUCKY", "LUNCH", "MAGIC", "MAJOR", "MAKER", "MARCH",
    "MATCH", "MAYBE", "MAYOR", "MEANT", "MEDIA", "METAL", "METER", "MIGHT", "MINOR", "MINUS",
    "MIXED", "MONEY", "MONTH", "MORAL", "MOTOR", "MOUNT", "MOUSE", "MOUTH", "MOVIE", "MUSIC",
    "NAMED", "NEEDS", "NERVE", "NEVER", "NEWLY", "NIGHT", "NOBLE", "NORTH", "NOTED", "NOTES",
    "NOVEL", "NURSE", "OCCUR", "OCEAN", "OFFER", "OFTEN", "OLDER", "OPERA", "ORDER", "ORGAN",
    "OTHER", "OUGHT", "OUTER", "OWNED", "OWNER", "PAINT", "PANEL", "PAPER", "PARTY", "PEACE",
    "PEACH", "PHASE", "PHONE", "PHOTO", "PIANO", "PIECE", "PILOT", "PITCH", "PLACE", "PLAIN",
    "PLANE", "PLANT", "PLATE", "PLAZA", "POINT", "POKER", "POUND", "POWER", "PRESS", "PRICE",
    "PRIDE", "PRIME", "PRINT", "PRIOR", "PRIZE", "PROBE", "PROOF", "PROUD", "PROVE", "PULSE",
    "PUNCH", "QUICK", "QUIET", "QUITE", "QUOTE", "RADIO", "RAISE", "RANGE", "RAPID", "RATIO",
    "REACH", "REACT", "READY", "REALM", "REBEL", "REFER", "RELAX", "REPLY", "RESET", "RIDER",
    "RIDGE", "RIGHT", "RIGID", "RIVER", "ROATE", "ROBOT", "ROBUST", "ROCKY", "ROMAN", "ROUGH",
    "ROUND", "ROUTE", "ROYAL", "RULES", "RURAL", "SAINT", "SALAD", "SALES", "SAUCE", "SAVED",
    "SCENE", "SCOPE", "SENSE", "SERVE", "SETUP", "SEVEN", "SHADE", "SHAKE", "SHALL", "SHAPE",
    "SHARE", "SHARP", "SHEET", "SHELF", "SHELL", "SHIFT", "SHINE", "SHIRT", "SHOCK", "SHOOT",
    "SHORT", "SHOWN", "SIGHT", "SILLY", "SINCE", "SIXTH", "SIXTY", "SIZED", "SKILL", "SLATE",
    "SLEEP", "SLICE", "SLIDE", "SMALL", "SMART", "SMILE", "SMOKE", "SOLID", "SONIC", "SORRY",
    "SOUND", "SOUTH", "SPACE", "SPARE", "SPARK", "SPEAK", "SPEED", "SPEND", "SPENT", "SPICE",
    "SPINE", "SPORT", "SQUAD", "STAFF", "STAGE", "STAKE", "STAND", "STARE", "START", "STEAM",
    "STEEL", "STEEP", "STEER", "STEPS", "STICK", "STILL", "STOCK", "STONE", "STOOD", "STORE",
    "STORM", "STORY", "STRIP", "STUCK", "STUDY", "STUFF", "STYLE", "SUGAR", "SUITE", "SUPER",
    "SWEET", "TABLE", "TAKEN", "TASKS", "TASTE", "TAXES", "TEACH", "TEAMS", "TEETH", "TERMS",
    "TESTS", "THANK", "THEFT", "THEIR", "THEME", "THERE", "THESE", "THICK", "THING", "THINK",
    "THIRD", "THOSE", "THREE", "THREW", "THROW", "TIGHT", "TIMER", "TIRED", "TITLE", "TODAY",
    "TOPIC", "TOTAL", "TOUCH", "TOUGH", "TOWER", "TRACK", "TRADE", "TRAIL", "TREND", "TRIAL",
    "TRIBE", "TRICK", "TRIED", "TRIES", "TRUCK", "TRULY", "TRUST", "TRUTH", "TUPLE", "TURNS",
    "TWICE", "TWIST", "TYPES", "ULTRA", "UNCLE", "UNDER", "UNION", "UNITY", "UNTIL", "UPPER",
    "UPSET", "URBAN", "USAGE", "USING", "USUAL", "VALID", "VAGUE", "VISIT", "VITAL", "VOICE",
    "VOTES", "WAGES", "WASTE", "WATCH", "WATER", "WAVES", "WHEEL", "WHERE", "WHICH", "WHILE",
    "WHITE", "WIDTH", "WITCH", "WOMAN", "WOMEN", "WORDS", "WORKS", "WORLD", "WORRY", "WORSE",
    "WORST", "WORTH", "WOULD", "WRITE", "WRONG", "WROTE", "YARDS", "YEARS", "YIELD", "YOUNG",
    "YOUTH", "ZEROS", "ZONES", "NORMS", "CODES", "STARS", "LIONS", "BEARS", "OLIVE", "CLOUD",
    "SOLAR", "LUNAR", "VIVID", "LUCID", "CRISP", "SHINY", "GLEAM", "BLINK", "SPARK", "PULSE",
    "TWEAK", "BENCH", "PROSE", "DRAFT", "VERSE", "CHORD", "TEMPO", "GLOSS", "QUERY", "PIVOT",
    "ARRAY", "STACK", "QUEUE", "TUPLE", "BYTES", "FLOAT", "SCOPE", "CLASS", "BUILD", "STYLE",
    "HEARD", "HEART", "LOVED", "LOVES", "SWEET", "DATES", "NERDS", "GAMES",
    "PLAYS", "TILES", "GRIDS", "HINTS", "MODES", "STATS", "SOLVE", "SENSE", "RATIO", "SORES",
    "TIRES", "RATES", "LANES", "TONES", "BONES", "CONES", "PINES", "LINES", "MINES", "WINES",
    "FINES", "VINES", "DINES", "SAVES", "PAVES", "CAVES", "GIVES", "LIVES", "DIVES", "HIVES",
    "RIVES", "WIVES", "SEEDS", "DEEDS", "FEEDS", "WEEDS", "REEDS", "KEEPS", "BEEPS", "DEEPS",
    "WEEPS", "PEEPS", "SLIPS", "CLIPS", "FLIPS", "DRIPS", "GRIPS", "TRIPS", "WHIPS", "SHIPS",
    "SKIPS", "STOPS", "CROPS", "DROPS", "SHOPS", "CHOPS", "FLOPS", "PROPS", "GLOWS", "FLOWS",
    "BLOWS", "SLOWS", "GROWS", "SHOWS", "KNOWS", "SNOWS"
  ];

  const AI_WORD_MAP = new Map();
  const VALID_WORD_SET = new Set();

  AI_WORDS.forEach(function (entry) {
    if (/^[A-Z]{5}$/.test(entry.word)) {
      AI_WORD_MAP.set(entry.word, entry);
      VALID_WORD_SET.add(entry.word);
    }
  });

  VALID_EXTRA_WORDS.forEach(function (w) {
    const clean = String(w || "").toUpperCase().trim();
    if (/^[A-Z]{5}$/.test(clean)) {
      VALID_WORD_SET.add(clean);
    }
  });

  const CATEGORIES = ["All", "LLMs", "Core ML", "Optimization", "Neural Nets", "Autonomy", "Data Science", "Systems", "Vision"];

  const KEY_LAYOUTS = {
    QWERTY: [
      ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
      ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
      ["ENTER", "Z", "X", "C", "V", "B", "N", "M", "BACK"]
    ],
    DVORAK: [
      ["P", "Y", "F", "G", "C", "R", "L", "Z", "V"],
      ["A", "O", "E", "U", "I", "D", "H", "T", "N", "S"],
      ["ENTER", "Q", "J", "K", "X", "B", "M", "W", "BACK"]
    ]
  };

  global.Tokenle = global.Tokenle || {};
  global.Tokenle.words = {
    AI_WORDS: AI_WORDS,
    WORD_PACKS: WORD_PACKS,
    ARCHIVE_SCHEDULE: ARCHIVE_SCHEDULE,
    AI_WORD_MAP: AI_WORD_MAP,
    VALID_WORD_SET: VALID_WORD_SET,
    CATEGORIES: CATEGORIES,
    KEY_LAYOUTS: KEY_LAYOUTS,
    getByWord: function (w) {
      return AI_WORD_MAP.get(String(w || "").toUpperCase()) || null;
    },
    getBySlug: function (slug) {
      const s = String(slug || "").toLowerCase();
      return AI_WORDS.find(function (item) { return item.slug === s; }) || null;
    },
    getPackWords: function (packId) {
      const pack = WORD_PACKS.find(function (p) { return p.id === packId; }) || WORD_PACKS[0];
      if (!pack.categories) return AI_WORDS;
      return AI_WORDS.filter(function (w) { return pack.categories.indexOf(w.category) !== -1; });
    }
  };
})(window);
