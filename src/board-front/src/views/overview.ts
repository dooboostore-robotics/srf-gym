// 한눈에: 어디까지 왔고, 무엇이 되고, 어디가 약한가
import type { CardData } from '../components/ScoreCards.ts';
import type { HeatData } from '../components/HeatMap.ts';
import type { HeroData } from '../components/RunHero.ts';
import type { Block, Looking, View } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { lasting, measureOf, number, show } from '../utils/measures.ts';
import { estimate, mean, pick, recentOf, trained, verdict } from '../utils/stats.ts';
import { facing, fieldMeasure, fieldsOf, scoredAt } from './common.ts';

const MOST = 12;  // 칸이 이보다 많으면 글자가 안 들어간다

function hero(now: Looking): HeroData {
  const { run } = now, field = run.headline?.find((one) => fieldsOf(run).includes(one)), { last, before } = facing({ ...now, field: field ?? '' });
  const each = ['Perf/collection_time', 'Perf/learning_time'].map((tag) => run.series[tag] ?? []), took = each.flat().reduce((sum, [, v]) => sum + v, 0), step = each.reduce((sum, points) => sum + (points.length ? recentOf(points, 50) : 0), 0);
  const left = run.wanted && run.state !== 'done' ? Math.max(run.wanted - 1 - run.last, 0) * step : 0;
  const base = {
    done: run.wanted ? (run.last + 1) / run.wanted : 1, progress: run.wanted ? tr('board.progress', run.last, run.wanted) : tr('board.at', run.last),
    facts: [...(left && run.state === 'learning' ? [[tr('board.about', lasting(left)), tr('board.left')]] : []), ...(took ? [[lasting(took), tr('board.took')]] : []), ...(run.steps ? [[number(run.last * run.steps), tr('board.steps_done')]] : []), ...(run.worlds ? [[number(run.worlds), tr('board.worlds')]] : [])] as [string, string][],
  };
  if (!field || !last) {
    const tag = 'Train/mean_reward', points = run.series[tag] ?? [], measure = measureOf(run, tag);
    return { ...base, name: measure.title, value: points.length ? show(recentOf(points, 20), measure) : '–', range: '', said: tr('hero.unscored'), advice: tr('hero.unscored.next') };
  }
  const measure = fieldMeasure(run, field), now_ = estimate(last.values[field]), found = before && verdict(last.values[field], before.values[field], measure.better);
  const groups = Object.entries(last.groups).map(([name, worlds]) => ({ name, value: mean(pick(last.values[field], worlds)) })).sort((a, b) => (a.value - b.value) * (measure.better || 1));
  return {
    ...base, name: measure.title, value: show(now_.mean, measure), range: `${tr('board.interval')} ${show(now_.low, measure)} – ${show(now_.high, measure)}, n = ${now_.n}`, verdict: found,
    said: found ? tr(`hero.${found}`, scoredAt(before!.iteration), measure.title) : tr('hero.first', measure.title),
    advice: groups.length > 1 ? tr('hero.groups', tr(`group/${groups[0].name}`), show(groups[0].value, measure), tr(`group/${groups.at(-1)!.name}`), show(groups.at(-1)!.value, measure)) : '',
  };
}

const cards = (now: Looking): CardData[] => {
  const { run } = now, { last, before } = facing(now), scores = trained(run.scores);
  return fieldsOf(run).map((field) => {
    const measure = fieldMeasure(run, field), values = last!.values[field], then = before?.values[field];
    return { field, measure, now: estimate(values), change: then && mean(values) - mean(then), verdict: then && verdict(values, then, measure.better), trend: scores.flatMap((one) => (one.values[field] ? [mean(one.values[field])] : [])), chosen: field === now.field };
  });
};

function heat(now: Looking): HeatData {
  const { run, field } = now, measure = fieldMeasure(run, field), scores = trained(run.scores).filter((one) => one.values[field]).slice(-MOST), base = run.scores.filter((one) => one.baseline !== null && one.values[field]);
  const columns = [...base, ...scores], names = Object.keys(scores.at(-1)?.groups ?? {});
  const rows = [...(names.length > 1 ? [{ name: tr('group/all'), key: '' }] : []), ...names.map((key) => ({ name: tr(`group/${key}`), key }))].map(({ name, key }) => {
    const found = columns.map((one) => (key && !one.groups[key] ? undefined : estimate(pick(one.values[field], key ? one.groups[key] : undefined))));
    return { name, note: `n = ${found.at(-1)?.n ?? 0}`, cells: found.map((one) => one?.mean ?? null), hints: found.map((one) => (one ? `${tr('board.interval')} ${show(one.low, measure)} – ${show(one.high, measure)}` : '')) };
  });
  const every = rows.flatMap(({ cells }) => cells).filter((v): v is number => v !== null);
  return { corner: tr('board.iteration'), columns: columns.map((one) => (one.baseline !== null ? tr(`baseline/${one.baseline}`) : String(one.iteration))), rows, measure, low: measure.unit === '%' ? 0 : Math.min(...every), high: measure.unit === '%' ? 1 : Math.max(...every) };
}

const film = (now: Looking, kind: 'videos' | 'pictures'): Block[] => (now.run[kind].length ? [{ id: kind, as: 'run-film', title: tr(`board.${kind}`), question: tr(`guide.${kind}.ask`), guide: kind, data: { run: now.run.name, films: kind === 'videos', frames: now.run[kind] } }] : []);

export const overview: View = (now) => [{ id: 'overview', blocks: [
  { id: 'hero', as: 'run-hero', data: hero(now) },
  ...(fieldsOf(now.run).length ? [
    { id: 'cards', as: 'score-cards', data: cards(now) },
    { id: 'heat', as: 'heat-map', title: tr('chart.heat', fieldMeasure(now.run, now.field).title), question: tr('guide.heat.ask'), guide: 'heat', data: heat(now), wide: true },
  ] : []),
  ...film(now, 'videos'), ...film(now, 'pictures'),
] }];
