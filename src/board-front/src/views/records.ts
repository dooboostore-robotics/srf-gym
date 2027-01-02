// 모든 기록: 적힌 것이면 무엇이든 골라 그리고, 둘의 관계를 본다
import type { DotData } from '../components/DotPlot.ts';
import type { Block, View } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { measureOf } from '../utils/measures.ts';
import { thinned } from '../utils/stats.ts';
import { curveBlock, lately, scoredAt } from './common.ts';

export const tagsOf = (series: Record<string, unknown>) => Object.keys(series).sort();

export const records: View = (now) => {
  const { run } = now, tags = tagsOf(run.series), [over, up] = now.pair, blocks: Block[] = [];
  blocks.push({ id: 'pick', as: 'tag-picker', data: { tags: tags.map((tag) => ({ tag, title: measureOf(run, tag).title })), chosen: now.tags, pair: now.pair }, wide: true });
  blocks.push(...now.tags.flatMap((tag) => curveBlock(now, tag, 'record', { dots: tag.startsWith('evaluate/') })));
  if (run.series[over] && run.series[up]) {
    const steady = { ...now, bySteps: false }, ys = new Map(lately(steady, run, up).points), both = thinned(lately(steady, run, over).points.filter(([at]) => ys.has(at)), 220);
    blocks.push({ id: 'relation', as: 'dot-plot', title: tr('chart.worlds', measureOf(run, over).title, measureOf(run, up).title), question: tr('guide.relation.ask'), guide: 'relation', wide: true, data: {
      x: measureOf(run, over), y: measureOf(run, up), points: both.map(([at, x], k) => ({ x, y: ys.get(at)!, name: scoredAt(at), tone: k / (both.length - 1 || 1) })),
    } satisfies DotData });
  }
  const text = Object.entries(run.settings).map(([file, yaml]) => `# ${file}\n${yaml}`).join('\n');
  return [{ id: 'records', note: tr('tab.records.note'), blocks }, ...(text ? [{ id: 'all settings', blocks: [{ id: 'settings', as: 'raw-view', data: { text, title: tr('board.settings') }, wide: true }] }] : [])];
};
