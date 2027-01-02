// 학습 진단: 배우는 셈이 탈 없이 도나
import type { View } from '../types/blocks.ts';
import { diagnose } from '../utils/diagnose.ts';
import { tr } from '../utils/i18n.ts';
import { curveBlock } from './common.ts';
import { stackOf } from './learning.ts';

export const health: View = (now) => {
  const times = ['Perf/collection_time', 'Perf/learning_time'].filter((tag) => now.run.series[tag]);
  return [
    { id: 'checks', blocks: [{ id: 'checks', as: 'check-list', title: tr('chart.checks'), question: tr('guide.checks.ask'), guide: 'checks', data: diagnose(now.run), wide: true }] },
    { id: 'explore', title: tr('health.explore'), note: tr('health.explore.note'), blocks: [...curveBlock(now, 'Policy/mean_std', 'noise'), ...curveBlock(now, 'Loss/entropy', 'entropy'), ...curveBlock(now, 'action/edge', 'edge'), ...curveBlock(now, 'action/change', 'change'), ...curveBlock(now, 'action/size', 'size')] },
    { id: 'fit', title: tr('health.fit'), note: tr('health.fit.note'), blocks: [...curveBlock(now, 'Loss/value', 'value', { log: true }), ...curveBlock(now, 'Loss/learning_rate', 'rate', { log: true }), ...curveBlock(now, 'Loss/surrogate', 'surrogate')] },
    { id: 'speed', title: tr('health.speed'), blocks: [...curveBlock(now, 'Perf/total_fps', 'speed'), ...(times.length > 1 ? [{ id: 'times', as: 'stack-chart', title: tr('chart.times'), question: tr('guide.times.ask'), guide: 'times', data: stackOf(now, times) }] : [])] },
  ].filter(({ blocks }) => blocks.length);
};
