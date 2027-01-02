// 배우는 과정: 무엇으로 상을 받고, 한 판이 무엇으로 끝나나
import type { BarData } from '../components/BarList.ts';
import type { StackData } from '../components/StackChart.ts';
import type { Block, Looking, View } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { measureOf } from '../utils/measures.ts';
import { recentOf } from '../utils/stats.ts';
import { curveBlock, lately, xName } from './common.ts';

const LAST = 50;

/** 끝난 까닭의 색: 해낸 것은 파랑 쪽, 실패는 빨강 쪽, 그 밖은 보라 */
const TONES = { good: [0, 2, 5], bad: [7, 1, 4], other: [6, 3] };
function endings(now: Looking, tags: string[]) {
  const kind = (tag: string) => { const { better } = measureOf(now.run, tag); return better > 0 ? 'good' : better < 0 ? 'bad' : 'other'; }, next = { good: 0, other: 0, bad: 0 };
  const sorted = (['good', 'other', 'bad'] as const).flatMap((one) => tags.filter((tag) => kind(tag) === one));
  return stackOf(now, sorted, sorted.map((tag) => TONES[kind(tag)][next[kind(tag)]++ % TONES[kind(tag)].length]));
}

export const stackOf = (now: Looking, tags: string[], slots = tags.map((_, k) => k)): StackData => ({ x: xName(now), series: tags.map((tag, k) => ({ name: measureOf(now.run, tag).title, slot: slots[k], points: lately(now, now.run, tag).points })) });

export const learning: View = (now) => {
  const { series } = now.run, tags = Object.keys(series), ends = tags.filter((tag) => tag.startsWith('end/')).sort();
  const terms = tags.filter((tag) => tag.startsWith('reward/') && series[tag].some(([, v]) => v));  // 늘 0 인 것은 꺼 둔 것이다
  const now_: BarData = { head: tr('board.term'), plus: tr('board.gained'), minus: tr('board.lost'), rows: terms.map((tag) => ({ name: measureOf(now.run, tag).title, note: measureOf(now.run, tag).about, value: recentOf(series[tag], LAST) })).sort((a, b) => b.value - a.value) };
  const main: Block[] = [
    ...curveBlock(now, 'Train/mean_reward', 'reward'), ...curveBlock(now, 'Train/mean_episode_length', 'length'),
    ...(ends.length > 1 ? [{ id: 'ends', as: 'stack-chart', title: tr('chart.ends'), question: tr('guide.ends.ask'), guide: 'ends', data: endings(now, ends) }] : []),
    ...(terms.length ? [{ id: 'terms', as: 'bar-list', title: tr('chart.terms'), question: tr('guide.terms.ask'), guide: 'terms', data: now_ }] : []),
  ];
  return [{ id: 'learning', note: tr('tab.learning.note'), blocks: main }, ...(terms.length ? [{ id: 'each', title: tr('chart.each'), note: tr('chart.each.note'), blocks: terms.flatMap((tag) => curveBlock(now, tag, 'term', { height: 170 })) }] : [])];
};
