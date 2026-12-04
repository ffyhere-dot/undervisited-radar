// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the next 30 days.
//
// Method: a logistic-regression forecaster fitted on the kit's 12 practice
// snapshots (2,325 eligible games, 68 breakouts). Features per game are built
// from its 14 daily visit counts over the non-zero span only, plus favorites
// share and session length (session length winsorized at 15 minutes):
//   - recent growth: log(last-3-day mean / previous-3-day mean), and the same
//     one window earlier; both enter linearly and squared, so the model learns
//     the "sweet spot" (steady ~1.4x-2.7x growth per 3 days) and penalizes
//     both flat lines and one-day spikes that fade;
//   - sustained = min(recent, earlier growth) and total growth over 6 days;
//   - level = log(recent daily level / required daily rate to reach 100k);
//   - last-day jump log(last day / last-3-day mean), also squared;
//   - favorites/visits, session length, new-launch flag, log days since release,
//     share of up-days in the last 7 days, and a 1-day-history flag.
// The fitted weights, feature means and sds are the constants below (fitted in
// Python on the practice set; the same arithmetic is reproduced here).
//
// List length adapts to how many breakouts the week is expected to hold
// (sum of probabilities): 3 picks when few are expected (a long list would
// dilute the score on a quiet week), 6 for a middling week, 10 for a viral
// one. When the whole platform's daily visits are drifting down (first-7-days
// vs last-7-days total under 1.075) and no single game looks strong, the
// answer is the empty list: on a week where nothing breaks out that scores 1.
//
// Deterministic: pure function of the input file; no randomness, no clock, no
// network. Reads /input/<id>.in, writes /output/<id>.out (MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR on every driver; argv overrides for local testing:
// node main.ts [input] [output]).

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

// Logistic-regression weights (index 0 = intercept), fitted on the 12 practice
// snapshots. Features 1..16 are standardized with MU / SD below.
const W = [
  -5.702325105901838, 0.4617767027414844, -1.1071654790112884,
  0.799174937885798, -0.7389888469599293, 1.0438088686061304,
  0.421257771264496, -0.6624456167828648, 0.30557151028154256,
  0.6151319894496105, 0.026195292712206154, -0.1172759538229362,
  1.2769227180954283, 0.9321923295911743, 1.2488081827253388,
  0.27620618487437715, 0.3508777975998242,
];
const MU = [
  0.03225017236803347, 0.27909677286863116, 0.06413061809120005,
  0.1900622390929673, -2.738509407561442, -0.022286473150937878,
  0.060137486612007615, 0.052467210006016916, 0.5645892473118274,
  0.12731182795698925, 0.9129212488913699, -0.14107413364572277,
  0.09852019585067968, 0.3779053041378513, 0.44767741935483935,
  0.022365591397849462,
];
const SD = [
  0.5273108184466379, 0.7876433094028096, 0.4312186254282234,
  0.6917688080450547, 0.9321974255309409, 0.24421465911468182,
  0.16210414321900238, 0.029846974926636672, 0.2056688357333383,
  0.33332195610135823, 0.3702266238862412, 0.3188633954528089,
  0.6376647095987361, 0.7793016033321998, 0.22421370614964348,
  0.14786944146535164,
];

const clip = (x: number, lo: number, hi: number): number =>
  Math.max(lo, Math.min(hi, x));

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function features(g: Game): number[] {
  const d: number[] = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  const span: number[] = nz > 0 ? d.slice(d.length - nz) : [0];
  const last3arr = span.slice(-3);
  const last3 =
    last3arr.reduce((a, b) => a + b, 0) / Math.min(3, span.length);
  const last1 = span[span.length - 1];
  const visits = Number(g.visits) || 0;
  const fav = (Number(g.favorites) || 0) / Math.max(1, visits);
  // Session length winsorized at 15 minutes: a 40-minute session is not
  // twice as informative as a 20-minute one, and raw values let one-day
  // launches with extreme sessions outrank steady growers.
  const sess = Math.min(Number(g.avg_session_min) || 0, 15) / 20;
  const req = (100000 - visits) / 30;
  const isNew = nz <= 4 ? 1 : 0;
  let growth: number;
  let growth2: number;
  let level: number;
  if (nz <= 4) {
    const firstnz = span[0];
    growth = nz > 1 ? Math.log((last1 + 1) / (firstnz + 1)) : 0;
    growth2 = 0;
    level = Math.log((last1 + 1) / req);
  } else {
    const rest = span.slice(0, -3);
    const prev3arr = rest.slice(-3);
    const prev3 =
      prev3arr.reduce((a, b) => a + b, 0) / Math.min(3, rest.length);
    growth = Math.log((last3 + 1) / (prev3 + 1));
    const rest2 = rest.slice(0, -3);
    if (rest2.length >= 1) {
      const mid3arr = rest2.slice(-3);
      const mid3 =
        mid3arr.reduce((a, b) => a + b, 0) / Math.min(3, rest2.length);
      growth2 = Math.log((prev3 + 1) / (mid3 + 1));
    } else {
      growth2 = 0;
    }
    level = Math.log((last3 + 1) / req);
  }
  const jump = Math.log((last1 + 1) / (last3 + 1));
  const last7 = span.slice(-7);
  let inc = 0;
  for (let i = 1; i < last7.length; i++) if (last7[i] > last7[i - 1]) inc++;
  const mono = inc / Math.max(1, last7.length - 1);
  const gc = clip(growth, -1.5, 2.0);
  const g2c = clip(growth2, -1.5, 2.0);
  const lc = clip(level, -3.5, 1.5);
  const jc = clip(jump, -1.0, 1.5);
  const sustained = Math.min(gc, g2c);
  const tot = gc + g2c;
  return [
    1,
    gc,
    gc * gc,
    g2c,
    g2c * g2c,
    lc,
    jc,
    jc * jc,
    fav,
    sess,
    isNew,
    Math.log((Number(g.days_since_release) || 1) + 1) / 4,
    clip(sustained, -1.5, 2.0),
    clip(tot, -2.0, 3.0),
    clip(lc * sustained, -3.0, 3.0),
    mono,
    nz === 1 ? 1 : 0,
  ];
}

function breakoutProb(g: Game): number {
  const f = features(g);
  let z = W[0];
  for (let i = 1; i < f.length; i++) {
    z += W[i] * ((f[i] - MU[i - 1]) / SD[i - 1]);
  }
  if (z > 30) z = 30;
  if (z < -30) z = -30;
  return 1 / (1 + Math.exp(-z));
}

function findInput(): { path: string; id: string } | null {
  if (process.argv[2]) {
    const p = process.argv[2];
    return { path: p, id: basename(p).replace(/\.in$/, "") };
  }
  // The grader mounts the case's input at /input (container) and also passes
  // it as MAKEFUN_INPUT_DIR on every driver (the process driver has no /input).
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  for (const dir of [inputDir, "./input", "."]) {
    try {
      for (const name of readdirSync(dir)) {
        if (name.endsWith(".in")) {
          return { path: join(dir, name), id: name.replace(/\.in$/, "") };
        }
      }
    } catch {
      // directory missing; try the next candidate
    }
  }
  return null;
}

function main(): void {
  let ranked: string[] = [];
  // Output dir: MAKEFUN_OUTPUT_DIR on every driver, /output in a container.
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let outPath: string | null = process.argv[3] ?? null;
  try {
    const found = findInput();
    if (found) {
      if (!outPath) {
        outPath = join(outputDir, `${found.id}.out`);
      }
      const snap = JSON.parse(readFileSync(found.path, "utf8"));
      const games: Game[] = Array.isArray(snap?.games) ? snap.games : [];
      const eligible = games.filter(
        (g) => g && typeof g.id === "string" && (Number(g.visits) || 0) < 25000,
      );
      const scored = eligible.map((g) => ({ id: g.id, p: breakoutProb(g) }));
      scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      // Platform drift from the 14-day games only: total daily visits in the
      // last 7 days over the first 7. A week where nothing breaks out drifts
      // down (practice: 0.98-1.06) while breakout weeks drift up (1.09-1.70).
      // With no 14-day games (the 7-day example) the rule is skipped.
      const d14 = games.filter(
        (g) => Array.isArray(g.daily_visits) && g.daily_visits.length === 14,
      );
      let drift = 1.2;
      if (d14.length > 0) {
        let first7 = 0;
        let last7 = 0;
        for (const g of d14) {
          for (let i = 0; i < 7; i++) first7 += g.daily_visits[i] || 0;
          for (let i = 7; i < 14; i++) last7 += g.daily_visits[i] || 0;
        }
        drift = last7 / Math.max(1, first7);
      }
      if (!(drift < 1.075 && scored.length > 0 && scored[0].p < 0.8)) {
        const sumP = scored.reduce((a, s) => a + s.p, 0);
        const k = sumP < 4.5 ? 3 : sumP < 8 ? 6 : 10;
        ranked = scored.slice(0, k).map((s) => s.id);
      }
    } else if (!outPath) {
      outPath = join(outputDir, "answer.out");
    }
  } catch {
    ranked = [];
  }
  if (!outPath) outPath = join(outputDir, "answer.out");
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`, "utf8");
}

main();
