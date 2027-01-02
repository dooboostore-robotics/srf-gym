// <score-cards>: 재는 것마다 카드 하나. 지금 값 · 바뀐 만큼과 그 판정 · 작은 추세선. 누르면 그것을 자세히 본다 ('field')
import { createElement, elementDefine, emitCustomEvent, eventClickDelegateLight, matchedElement, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { show, showChange, way, type Measure } from '../utils/measures.ts';
import { path, scale, svg } from '../utils/plot.ts';
import type { Estimate, Verdict } from '../utils/stats.ts';
import { holding, text } from './shared.ts';

export interface CardData { field: string; measure: Measure; now: Estimate; change?: number; verdict?: Verdict; trend: number[]; chosen: boolean }

const MARK: Record<Verdict, [sign: string, tone: string]> = { better: ['▲', 'good'], worse: ['▼', 'bad'], same: ['=', 'quiet'], more: ['↑', 'quiet'], less: ['↓', 'quiet'] };
export const verdictChip = (w: Window, verdict: Verdict) => text(w, 'span', `${MARK[verdict][0]} ${tr(`board.verdict.${verdict}`)}`, `chip ${MARK[verdict][1]}`);

export default (w: Window & typeof globalThis) => {
  const tagName = 'score-cards';
  if (w.customElements.get(tagName)) return tagName;

  const spark = (trend: number[]) => {
    const x = scale(0, Math.max(trend.length - 1, 1), 4, 86), y = scale(Math.min(...trend), Math.max(...trend), 26, 6), spots = trend.map((v, k): [number, number] => [x.at(k), y.at(v)]);
    return svg('svg', { class: 'spark', width: 92, height: 32, 'aria-hidden': 'true' }, svg('path', { d: path(spots), class: 'line', stroke: 'var(--muted)' }), svg('circle', { class: 'dot', cx: spots.at(-1)![0], cy: spots.at(-1)![1], r: 4, fill: 'var(--s1)' }));
  };

  @elementDefine(tagName, { window: w })
  class ScoreCards extends w.HTMLElement implements Chart<CardData[]> {
    private data: CardData[] = [];

    @onConnectedBodyLight
    render() { return '<div class="cards"></div>'; }

    show(data: CardData[]) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    @replaceChildren('.cards')
    draw() {
      return this.data.map(({ field, measure, now, change, verdict, trend, chosen }) => {
        const card = createElement<HTMLButtonElement>(w, 'button', { attrs: { type: 'button', 'data-field': field, 'aria-pressed': String(chosen), title: measure.about } });
        card.append(text(w, 'span', measure.title, 'name'), text(w, 'b', show(now.mean, measure)), text(w, 'small', `${show(now.low, measure)} – ${show(now.high, measure)}`),
          ...(trend.length > 1 ? [spark(trend)] : []), holding(w, 'span', 'foot', ...(verdict ? [verdictChip(w, verdict), text(w, 'small', showChange(change!, measure, now.mean))] : []), text(w, 'small', way(measure), 'way')));
        return card;
      });
    }

    @eventClickDelegateLight('button')
    @emitCustomEvent('field', { bubbles: true } as never)
    onCard(@matchedElement card: HTMLElement) { return card.dataset.field!; }
  }

  return tagName;
};
