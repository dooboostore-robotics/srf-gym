// 비교: 켠 run 들을 나란히
import type { RangeData } from '../components/RangeChart.ts';
import type { Block, View } from '../types/blocks.ts';
import type { Cell } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { named, number, show } from '../utils/measures.ts';
import { differing } from '../utils/settings.ts';
import { estimate, mean, recentOf, trained } from '../utils/stats.ts';
import { curveBlock, fieldMeasure, fieldsOf, nameOf } from './common.ts';
import { history } from './skill.ts';

export const compare: View = (now) => {
  const { run, runs, field } = now;
  if (runs.length < 2) return [{ id: 'alone', title: tr('compare.alone'), note: tr('compare.alone.next'), blocks: [] }];
  const names = runs.map((one) => named(one.name).join(' · ')), fields = fieldsOf(run), scored = runs.map((one) => trained(one.scores).at(-1));
  const head: Cell[] = ['', ...names], row = (name: string, cell: (k: number) => string): Cell[] => [name, ...runs.map((_, k) => cell(k))];
  const table = [head, row(tr('board.iteration'), (k) => String(runs[k].last)), row(tr('board.steps_done'), (k) => (runs[k].steps ? number(runs[k].last * runs[k].steps!) : '–')),
    row(tr('Train/mean_reward'), (k) => { const points = runs[k].series['Train/mean_reward']; return points ? number(recentOf(points, 50)) : '–'; }),
    ...fields.map((one) => row(fieldMeasure(run, one).title, (k) => (scored[k]?.values[one] ? show(mean(scored[k]!.values[one]), fieldMeasure(run, one)) : '–')))];
  const ranges = runs.flatMap((one, k) => (scored[k]?.values[field] ? [{ name: nameOf(now, one), slot: now.slotOf(one.name), now: estimate(scored[k]!.values[field]) }] : []));
  const other = differing(runs.map((one) => one.settings));
  const blocks: Block[] = [
    { id: 'table', as: 'score-table', title: tr('chart.runs'), question: tr('guide.runs.ask'), guide: 'runs', data: table, wide: true },
    ...(ranges.length ? [{ id: 'ranges', as: 'range-chart', title: tr('chart.ranges', fieldMeasure(run, field).title), question: tr('guide.ranges.ask'), guide: 'ranges', data: { measure: fieldMeasure(run, field), rows: ranges, now: tr('board.last_score') } satisfies RangeData },
      { id: 'histories', as: 'line-chart', title: tr('chart.history', fieldMeasure(run, field).title), question: tr('guide.history.ask'), guide: 'history', data: history(now) }] : []),
    ...curveBlock(now, 'Train/mean_reward', 'reward'), ...curveBlock(now, 'Train/mean_episode_length', 'length'),
    ...(other.length ? [{ id: 'settings', as: 'score-table', title: tr('chart.settings'), question: tr('guide.settings.ask'), guide: 'settings', data: [[tr('board.setting'), ...names], ...other], wide: true }] : []),
  ];
  return [{ id: 'compare', blocks }];
};
