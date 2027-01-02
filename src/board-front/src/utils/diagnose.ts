// 저절로 살펴보는 것들. 문턱은 널리 쓰는 눈대중이지 정답이 아니다: 그래서 판정마다 까닭과 셈을 펼쳐 볼 수 있다 (lang 의 check.*)
import type { RunData } from './api.ts';
import { tr } from './i18n.ts';
import { measureOf, number, show, type Measure } from './measures.ts';
import { mean, quantile, recentOf, trained, verdict } from './stats.ts';

export interface Check { id: string; state: 'good' | 'watch' | 'bad'; said: string }

const NEAR = 50, WIDE = 300;
const FLOOR = 1e-5, CEILING = 1e-2;  // RSL-RL 이 배우는 정도 (learning rate) 를 저절로 바꿀 때의 아래 · 위 끝

export function diagnose(run: RunData): Check[] {
  const out: Check[] = [], of = (tag: string) => run.series[tag] ?? [], share = (v: number) => show(v, { unit: '%' } as Measure);
  const add = (id: string, state: Check['state'], ...values: unknown[]) => out.push({ id, state, said: tr(`check.${id}.${state}`, ...values) });

  const reward = of('Train/mean_reward').map(([, v]) => v);
  if (reward.length >= 2 * NEAR) {
    const size = Math.min(WIDE, Math.floor(reward.length / 2)), now = mean(reward.slice(-size)), before = mean(reward.slice(-2 * size, -size));
    const range = quantile(reward, 0.95) - quantile(reward, 0.05) || 1, change = (now - before) / range;
    add('reward', change > 0.03 ? 'good' : change < -0.1 ? 'bad' : 'watch', number(before), number(now), size);
  }

  const scores = trained(run.scores), last = scores.at(-1), before = scores.at(-2), headline = run.headline?.[0];
  if (last && before && headline && last.values[headline]?.length === before.values[headline]?.length) {
    const measure = measureOf(run, `evaluate/${headline}`), found = verdict(last.values[headline], before.values[headline], measure.better);
    add('score', found === 'better' ? 'good' : found === 'worse' ? 'bad' : 'watch', measure.title, show(mean(before.values[headline]), measure), show(mean(last.values[headline]), measure));
  }
  for (const [field, values] of Object.entries(last?.values ?? {})) {
    const measure = measureOf(run, `evaluate/${field}`), { limit, better } = measure;
    if (limit === null) continue;
    const over = values.filter((v) => (better > 0 ? v < limit : v > limit)).length;
    add('limit', over === 0 ? 'good' : over * 2 > values.length ? 'bad' : 'watch', measure.title, show(limit, measure), over, values.length);
  }

  const noise = of('Policy/mean_std');
  if (noise.length >= NEAR) {
    const now = recentOf(noise, NEAR), then = mean(noise.slice(-WIDE, -WIDE + NEAR || undefined).map(([, v]) => v));
    add('noise', now > then * 2 ? 'bad' : now > then * 1.2 || now < 0.02 ? 'watch' : 'good', number(then), number(now));
  }
  const edge = of('action/edge');
  if (edge.length) { const now = recentOf(edge, NEAR); add('edge', now < 0.1 ? 'good' : now < 0.3 ? 'watch' : 'bad', share(now)); }

  const value = of('Loss/value').slice(-WIDE).map(([, v]) => v);
  if (value.length >= NEAR) { const usual = quantile(value, 0.5), worst = Math.max(...value.slice(-NEAR)), times = worst / (usual || 1); add('value', times < 5 ? 'good' : times < 20 ? 'watch' : 'bad', number(usual), number(worst)); }

  const rate = of('Loss/learning_rate').slice(-WIDE).map(([, v]) => v);
  if (rate.length >= NEAR) { const stuck = mean(rate.map((v) => Number(v <= FLOOR * 1.01 || v >= CEILING * 0.99))); add('rate', stuck < 0.5 ? 'good' : 'watch', share(stuck), number(rate.at(-1)!)); }

  const speed = of('Perf/total_fps');
  if (speed.length >= 2 * NEAR) { const usual = quantile(speed.map(([, v]) => v), 0.5), now = recentOf(speed, NEAR); add('speed', now > usual * 0.7 ? 'good' : 'watch', number(usual), number(now)); }

  const order = { bad: 0, watch: 1, good: 2 };
  return out.sort((a, b) => order[a.state] - order[b.state]);
}
