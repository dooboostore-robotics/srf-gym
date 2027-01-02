// 실력: 같은 세상들에서 채점한 것을 깊이. 고른 재는 것 하나 → 재는 것 모두 → 세상 하나하나
import type { BarData } from '../components/BarList.ts';
import type { DotData } from '../components/DotPlot.ts';
import type { LineData } from '../components/LineChart.ts';
import type { RangeData } from '../components/RangeChart.ts';
import type { Block, Looking, View } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { plain, show } from '../utils/measures.ts';
import { estimate, mean, moved, pick, profile, trained, verdict, yesNo } from '../utils/stats.ts';
import { across, facing, fieldMeasure, fieldsOf, nameOf, scoredAt, xName } from './common.ts';

export function history(now: Looking): LineData {
  const { run, field } = now, measure = fieldMeasure(run, field), base = run.scores.filter((one) => one.baseline !== null && one.values[field]).map((one) => ({ name: tr(`baseline/${one.baseline}`), value: mean(one.values[field]) }));
  return {
    measure, x: xName(now), dots: true, height: 260, zero: true,
    lines: now.runs.flatMap((one) => {
      const found = trained(one.scores).filter((score) => score.values[field]).map((score) => ({ at: across(now, one, [[score.iteration, 0]])[0][0], ...estimate(score.values[field]) }));
      return found.length ? [{ name: nameOf(now, one), slot: now.slotOf(one.name), points: found.map(({ at, mean: value }): [number, number] => [at, value]), band: found.map(({ at, low, high }): [number, number, number] => [at, low, high]) }] : [];
    }),
    refs: [...base.map(({ value }) => value).filter((value, k, all) => all.indexOf(value) === k).map((value) => ({ name: base.filter((one) => one.value === value).map(({ name }) => name).join(' · '), value })), ...(measure.limit !== null ? [{ name: tr('board.limit', ''), value: measure.limit }] : [])],
  };
}

export const skill: View = (now) => {
  const { run, field } = now, { last, before } = facing(now);
  if (!last || !last.values[field]) return [{ id: 'none', title: tr('hero.unscored'), note: tr('hero.unscored.next'), blocks: [] }];
  const measure = fieldMeasure(run, field), values = last.values[field], then = before?.values[field], names = Object.keys(last.groups);
  const blocks: Block[] = [{ id: 'history', as: 'line-chart', title: tr('chart.history', measure.title), question: tr('guide.history.ask'), guide: 'history', about: measure.about, data: history(now), wide: true }];

  const groups: RangeData = {
    measure, now: scoredAt(last.iteration), before: before && scoredAt(before.iteration),
    rows: [...(names.length > 1 ? [['', tr('group/all')]] : []), ...names.map((name) => [name, tr(`group/${name}`)])].map(([key, name]) => {
      const worlds = key ? last.groups[key] : undefined, mine = pick(values, worlds), old = then && pick(then, worlds);
      return { name, slot: 0, now: estimate(mine), before: old && estimate(old), verdict: old && verdict(mine, old, measure.better) };
    }),
  };
  blocks.push({ id: 'groups', as: 'range-chart', title: tr('chart.groups', measure.title), question: tr('guide.groups.ask'), guide: 'groups', data: groups });

  const fields = fieldsOf(run);
  if (!yesNo(values) || (then && !yesNo(then))) {
    const every = [...values, ...(then ?? [])], [low, high] = [Math.min(...every, 0), Math.max(...every)];
    blocks.push({ id: 'profile', as: 'line-chart', title: tr('chart.profile', measure.title), question: tr('guide.profile.ask'), guide: 'profile', data: {
      measure: plain(tr('board.share'), '%'), x: measure.title, named: true, zero: true, height: 260, limit: measure.limit === null ? undefined : { name: tr('board.limit', show(measure.limit, measure)), x: measure.limit },
      lines: [{ name: scoredAt(last.iteration), slot: 0, points: profile(values, low, high) }, ...(then ? [{ name: scoredAt(before!.iteration), slot: 1, context: true, points: profile(then, low, high) }] : [])],
    } satisfies LineData });
  }
  if (before) blocks.push({ id: 'moved', as: 'bar-list', title: tr('chart.moved', scoredAt(before.iteration)), question: tr('guide.moved.ask'), guide: 'moved', data: {
    head: tr('board.measure'), plus: tr('board.worlds_better'), minus: tr('board.worlds_worse'),
    rows: fields.filter((one) => before.values[one] && fieldMeasure(run, one).better).map((one) => { const [up, down] = moved(last.values[one], before.values[one], fieldMeasure(run, one).better); return { name: fieldMeasure(run, one).title, value: up, minus: down }; }),
  } satisfies BarData });

  // 세상 하나하나: 계속 이어지는 값 둘의 관계를, 가장 중요한 것이 됐나 안 됐나로 갈라서
  const sure = run.headline?.find((one) => last.values[one] && yesNo(last.values[one])), smooth = fields.filter((one) => !yesNo(last.values[one]) && new Set(last.values[one]).size > 4);
  const up = smooth.find((one) => fieldMeasure(run, one).limit !== null && one !== smooth[0]) ?? smooth[1], over = smooth.includes(field) && field !== up ? field : smooth.find((one) => one !== up);
  if (up && over) {
    const where = (world: number) => names.find((name) => last.groups[name].includes(world) && name !== 'all');
    blocks.push({ id: 'worlds', as: 'dot-plot', title: tr('chart.worlds', fieldMeasure(run, over).title, fieldMeasure(run, up).title), question: tr('guide.worlds.ask'), guide: 'worlds', wide: true, data: {
      x: fieldMeasure(run, over), y: fieldMeasure(run, up), groups: sure ? [tr('board.yes', fieldMeasure(run, sure).title), tr('board.no', fieldMeasure(run, sure).title)] : undefined,
      points: last.values[over].map((x, k) => ({ x, y: last.values[up][k], name: [tr('board.world', k), where(k) && tr(`group/${where(k)}`)].filter(Boolean).join(' · '), group: sure ? 1 - last.values[sure][k] : 0 })),
    } satisfies DotData });
  }
  return [{ id: 'skill', note: tr('tab.skill.note', last.iteration, values.length), blocks }, ...(run.figures.length ? [{ id: 'figures', title: tr('board.figures'), blocks: run.figures.map(([title, html], k): Block => ({ id: `figure ${k}`, as: 'raw-view', title, data: { html }, wide: true })) }] : [])];
};
