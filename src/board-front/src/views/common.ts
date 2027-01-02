import type { Block, Looking } from '../types/blocks.ts';
import type { LineData } from '../components/LineChart.ts';
import type { Point, RunData, Score } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { measureOf, named, type Measure } from '../utils/measures.ts';
import { mean, smoothed, trained } from '../utils/stats.ts';

export const xName = (now: Looking) => tr(now.bySteps ? 'board.steps' : 'board.iteration');
export const across = (now: Looking, run: RunData, points: Point[]): Point[] => (now.bySteps && run.steps ? points.map(([x, y]) => [x * run.steps!, y]) : points);
/** 기록 하나: 부드럽게 한 선과 그 전의 흐린 선, 고른 구간만 */
export const lately = (now: Looking, run: RunData, tag: string, weight = now.weight) => {
  const all = run.series[tag] ?? [], from = now.recent ? (all.at(-1)?.[0] ?? 0) - now.recent : -Infinity, cut = (points: Point[]) => across(now, run, points.filter(([x]) => x > from));
  return { points: cut(smoothed(all, weight)), faint: weight ? cut(all) : undefined };
};
/** 그래프에 적는 run 의 이름. 같은 이름이 또 켜져 있으면 때도 */
export const nameOf = (now: Looking, run: RunData) => { const [title, when] = named(run.name); return now.runs.some((one) => one.name !== run.name && named(one.name)[0] === title) ? `${title} · ${when}` : title; };
/** 켠 run 마다 선 하나. 흐린 원래 선은 고른 run 만 */
export const curve = (now: Looking, tag: string, more: Partial<LineData> = {}): LineData => ({
  measure: measureOf(now.run, tag), x: xName(now), ...more,
  lines: now.runs.map((run) => { const { points, faint } = lately(now, run, tag); return { name: nameOf(now, run), slot: now.slotOf(run.name), points, faint: run.name === now.run.name ? faint : undefined }; }),
});
export const curveBlock = (now: Looking, tag: string, guide: string, more: Partial<LineData> = {}): Block[] => {
  if (!now.runs.some((run) => run.series[tag]?.length)) return [];
  const { title, about } = measureOf(now.run, tag);
  return [{ id: tag, as: 'line-chart', title, question: tr(`guide.${guide}.ask`), guide, about, data: curve(now, tag, more) }];
};

export const fieldsOf = (run: RunData) => Object.keys(trained(run.scores).at(-1)?.values ?? {});
export const fieldMeasure = (run: RunData, field: string): Measure => measureOf(run, `evaluate/${field}`);
/** 같은 세상들에서 잰 것끼리만 견준다: 세상이 바뀌었으면 짝이 없다 */
const paired = (a: Score, b: Score) => JSON.stringify(a.groups) === JSON.stringify(b.groups);
/** 마지막 채점과 그것을 견줄 상대 */
export const facing = ({ run, against, field }: Looking) => {
  const scores = trained(run.scores), last = scores.at(-1), others = last ? scores.slice(0, -1).filter((one) => paired(one, last) && one.values[field]) : [];
  const better = fieldMeasure(run, field).better || 1, worth = (one: Score) => mean(one.values[field]) * better;
  return { last, before: against === 'first' ? others[0] : against === 'best' ? others.reduce<typeof others[number] | undefined>((a, b) => (a && worth(a) >= worth(b) ? a : b), undefined) : others.at(-1) };
};
export const scoredAt = (iteration: number) => tr('board.at', iteration);
