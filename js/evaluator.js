/* ==========================================================================
   Tokenle World — Variable-Length Two-Pass Wordle Evaluator (4 to 8 letters)
   Supports exact positional matches, duplicate-safe Pass 2, keyboard
   precedence protection, Hard Mode validation, and emoji share grids.
   ========================================================================== */
(function (global) {
  "use strict";

  const STATE_PRIORITY = {
    empty: 0,
    tbd: 1,
    absent: 2,
    present: 3,
    correct: 4
  };

  /**
   * Pure two-pass Wordle letter evaluator for ANY word length N.
   * Pass 1 marks exact position matches ("correct").
   * Pass 2 marks remaining present-but-wrong-slot matches ("present").
   */
  function evaluateGuess(guess, target) {
    const tStr = String(target || "").toUpperCase();
    const gStr = String(guess || "").toUpperCase();
    const len = tStr.length;
    const result = new Array(len).fill("absent");
    const targetChars = tStr.split("");
    const guessChars = gStr.split("");

    // Pass 1: exact positional matches
    for (let i = 0; i < len; i++) {
      if (guessChars[i] === targetChars[i]) {
        result[i] = "correct";
        targetChars[i] = "#";
        guessChars[i] = "*";
      }
    }

    // Pass 2: wrong-position matches (duplicate-safe)
    for (let i = 0; i < len; i++) {
      if (guessChars[i] !== "*") {
        const idx = targetChars.indexOf(guessChars[i]);
        if (idx !== -1) {
          result[i] = "present";
          targetChars[idx] = "#";
        }
      }
    }

    return result;
  }

  /**
   * Computes keyboard key state map with strict precedence protection:
   * a "correct" key never downgrades to "present" or "absent".
   */
  function computeKeyStates(guesses, target) {
    const map = {};
    const len = String(target || "").length;
    guesses.forEach(function (g) {
      const evals = evaluateGuess(g, target);
      for (let i = 0; i < Math.min(len, g.length); i++) {
        const ch = g[i];
        const next = evals[i];
        const prev = map[ch] || "empty";
        if (STATE_PRIORITY[next] > STATE_PRIORITY[prev]) {
          map[ch] = next;
        }
      }
    });
    return map;
  }

  /**
   * Hard Mode validator for any word length N.
   */
  function validateHardMode(guess, previousGuesses, target) {
    const len = String(target || "").length;
    const ordinal = function (idx) {
      const n = idx + 1;
      if (n === 1) return "1st";
      if (n === 2) return "2nd";
      if (n === 3) return "3rd";
      return n + "th";
    };

    for (let r = 0; r < previousGuesses.length; r++) {
      const prev = previousGuesses[r];
      const evals = evaluateGuess(prev, target);

      for (let i = 0; i < len; i++) {
        if (evals[i] === "correct" && guess[i] !== prev[i]) {
          return {
            valid: false,
            message: ordinal(i) + " letter must be " + prev[i]
          };
        }
      }

      const requiredCounts = {};
      for (let i = 0; i < len; i++) {
        if (evals[i] === "correct" || evals[i] === "present") {
          requiredCounts[prev[i]] = (requiredCounts[prev[i]] || 0) + 1;
        }
      }
      const guessCounts = {};
      for (let i = 0; i < len; i++) {
        guessCounts[guess[i]] = (guessCounts[guess[i]] || 0) + 1;
      }
      const reqLetters = Object.keys(requiredCounts);
      for (let k = 0; k < reqLetters.length; k++) {
        const ch = reqLetters[k];
        if ((guessCounts[ch] || 0) < requiredCounts[ch]) {
          return {
            valid: false,
            message: "Guess must contain " + ch
          };
        }
      }
    }
    return { valid: true, message: null };
  }

  function patternKey(evals) {
    return evals.map(function (s) {
      if (s === "correct") return "C";
      if (s === "present") return "P";
      return "A";
    }).join("");
  }

  function buildShareText(options) {
    const {
      guesses,
      target,
      won,
      colorblind,
      modeLabel,
      hardMode,
      hintUsed,
      streak
    } = options;

    const score = won ? String(guesses.length) : "X";
    const suffix = (hardMode ? "*" : "") + (hintUsed ? " 💡" : "");
    const header = "Tokenle World · " + (modeLabel || "Mix") + " " + target.length + "L " + score + "/6" + suffix;
    const correctSq = colorblind ? "🟦" : "🟩";
    const presentSq = colorblind ? "🟧" : "🟨";
    const absentSq = "⬛";

    const lines = guesses.map(function (g) {
      return evaluateGuess(g, target).map(function (st) {
        if (st === "correct") return correctSq;
        if (st === "present") return presentSq;
        return absentSq;
      }).join("");
    });

    const footer = streak > 0 ? "\n🔥 Streak: " + streak : "";
    return header + "\n\n" + lines.join("\n") + footer;
  }

  global.Tokenle = global.Tokenle || {};
  global.Tokenle.evaluator = {
    STATE_PRIORITY: STATE_PRIORITY,
    evaluateGuess: evaluateGuess,
    computeKeyStates: computeKeyStates,
    validateHardMode: validateHardMode,
    patternKey: patternKey,
    buildShareText: buildShareText
  };
})(window);
