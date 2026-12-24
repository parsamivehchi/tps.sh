// Writes src/data/run.json from the results file of the published run, read out of git (the working
// copy of that file holds a later run). tests/test_site.py recomputes the same figures from git.
//   npm run data
import { execFileSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..', '..');
const commit = '88541d0';
const data = JSON.parse(execFileSync('git', ['-C', root, 'show', `${commit}:dashboard/public/data/dashboard_data.json`], { maxBuffer: 1e8 }));

const order = [
  ['Claude Haiku 4.5', 'Claude Haiku 4.5', 'cloud'],
  ['Claude Sonnet 4.6', 'Claude Sonnet 4.6', 'cloud'],
  ['Claude Opus 4.6', 'Claude Opus 4.6', 'cloud'],
  ['qwen3-coder', 'qwen3-coder', 'local'],
  ['qwen2.5-coder:14b', 'qwen2.5-coder:14b', 'local'],
  ['deepseek-r1:14b', 'deepseek-r1:14b', 'local'],
  ['glm-4.7-flash', 'glm-4.7-flash', 'local'],
];
const sum = (a) => a.reduce((n, v) => n + v, 0);
const mean = (a) => sum(a) / a.length;
const models = order.map(([key, name, kind]) => {
  const rows = data.results.filter((r) => r.model_name === key);
  const answered = rows.filter((r) => r.output_tokens);
  const scored = rows.filter((r) => r.scores?.weighted);
  // The judge scored the empty answers too. The page says "each", so they must all agree.
  const emptyScores = new Set(rows.filter((r) => !r.output_tokens).map((r) => r.scores?.weighted));
  if (emptyScores.size > 1) throw new Error(`${name}: the empty answers were not all scored the same`);
  return {
    name,
    kind,
    type: data.models[key].model_type,
    tps: mean(rows.map((r) => r.tokens_per_sec)).toFixed(1),
    ttft: (mean(rows.map((r) => r.ttft_ms)) / 1000).toFixed(1),
    quality: mean(scored.map((r) => r.scores.weighted)).toFixed(2),
    cost: sum(rows.map((r) => r.cost_usd)).toFixed(2),
    empty: rows.length - answered.length,
    ...(emptyScores.size && { scoreEmpty: [...emptyScores][0].toFixed(1) }),
    scored: scored.length,
    selfJudged: scored.filter((r) => r.self_bias_flag).length,
    ttftAnswered: (mean(answered.map((r) => r.ttft_ms)) / 1000).toFixed(1),
    tpsAnswered: mean(answered.map((r) => r.tokens_per_sec)).toFixed(1),
  };
});
const demo = data.results.find((r) => r.model_name === 'Claude Haiku 4.5' && r.prompt_id === 'sq_flatten_list');
const run = sum(data.results.map((r) => r.cost_usd));
// The judge's tokens at Claude Sonnet 4.6's price (3 and 15 dollars a million).
const judging = sum(data.results.map((r) => (r.judge_input_tokens ?? 0) * 3 + (r.judge_output_tokens ?? 0) * 15)) / 1e6;
const out = {
  source: `dashboard/public/data/dashboard_data.json at ${commit}, run ${data.meta.run_id}`,
  commit,
  day: 'February 26, 2026',
  tests: data.results.length,
  prompts: new Set(data.results.map((r) => r.prompt_id)).size,
  categories: Object.values(data.categories),
  perCategory: Math.max(...Object.keys(data.categories).map((c) => new Set(data.results.filter((r) => r.category === c).map((r) => r.prompt_id)).size)),
  cost: { run: run.toFixed(2), judging: judging.toFixed(2), total: (run + judging).toFixed(2) },
  answer: { prompt: demo.prompt_id, tokens: demo.output_tokens, text: demo.output.trimEnd() },
  models,
};
writeFileSync(join(root, 'web/src/data/run.json'), JSON.stringify(out, null, 1) + '\n');
console.log(`run.json: ${models.length} models, ${out.tests} tests, $${out.cost.total}`);
