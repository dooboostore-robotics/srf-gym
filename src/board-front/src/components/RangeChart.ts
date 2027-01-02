// <range-chart>: 줄마다 지금 값과 95% 구간, 그리고 견줄 때의 값 (빈 동그라미). 점 사이의 선이 바뀐 만큼이다
import { elementDefine, onConnectedAfter, onConnectedBodyLight, query, resizeObserver } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Rows } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { number, show, showChange, type Measure } from '../utils/measures.ts';
import { around, foot, reference, scale, svg, widthOf } from '../utils/plot.ts';
import type { Estimate, Verdict } from '../utils/stats.ts';
import { colorOf, holding, text } from './shared.ts';

export interface RangeData { rows: { name: string; slot: number; now: Estimate; before?: Estimate; verdict?: Verdict }[]; measure: Measure; now: string; before?: string }

const ROW = 44, TOP = 8, FOOT = 24;

export default (w: Window & typeof globalThis) => {
  const tagName = 'range-chart';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RangeChart extends w.HTMLElement implements Chart<RangeData> {
    private data?: RangeData;
    private drawn = 0;
    @query('svg') private svg!: SVGSVGElement;
    @query('.legend') private legend!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<p class="legend rings"></p><div class="plot"><svg role="img"></svg></div>'; }

    show(data: RangeData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    @resizeObserver
    onResize() { if (this.clientWidth !== this.drawn) this.draw(); }

    rows(): Rows {
      const { rows, measure, now, before } = this.data!;
      return [[measure.title, 'n', now, '95% ↓', '95% ↑', ...(before ? [before] : [])], ...rows.map((row) => [row.name, row.now.n, show(row.now.mean, measure), show(row.now.low, measure), show(row.now.high, measure), ...(before ? [row.before ? show(row.before.mean, measure) : ''] : [])])];
    }

    @onConnectedAfter
    draw() {
      const width = this.clientWidth;
      if (!this.data || !width || !this.svg) return;
      this.drawn = width;
      const { rows, measure, now, before } = this.data, height = TOP + rows.length * ROW + FOOT, bottom = height - FOOT;
      const left = Math.min(Math.max(widthOf(rows.map(({ name }) => name)) + 18, 90), width * 0.42), right = width - 104;
      const room = around(rows.flatMap((row) => [row.now.low, row.now.high, ...(row.before ? [row.before.mean] : [])]).concat(measure.limit ?? []), { zero: true });
      if (measure.unit === '%') [room[0], room[1]] = [0, 1];
      const x = scale(...room, left, right, { count: Math.max(2, Math.floor((right - left) / 80)) }), label = (v: number) => (measure.unit === '%' ? show(v, measure) : number(v));
      const nodes: Node[] = [...x.ticks.map((v) => svg('line', { class: 'grid', x1: x.at(v), x2: x.at(v), y1: TOP, y2: bottom })), ...foot(x, height - 6, label, right)];
      if (measure.limit !== null) nodes.push(...reference(tr('board.limit', show(measure.limit, measure)), x.at(measure.limit), TOP, x.at(measure.limit), bottom));
      rows.forEach((row, k) => {
        const y = TOP + (k + 0.5) * ROW, color = colorOf(row.slot), change = row.before && row.now.mean - row.before.mean, tone = row.verdict === 'better' ? 'good' : row.verdict === 'worse' ? 'bad' : 'quiet';
        nodes.push(svg('text', { class: 'row-name', x: left - 14, y: y + 4, 'text-anchor': 'end' }, row.name));
        nodes.push(svg('line', { x1: x.at(row.now.low), x2: x.at(row.now.high), y1: y, y2: y, stroke: color, 'stroke-width': 6, 'stroke-linecap': 'round', opacity: 0.22 }));
        if (row.before) nodes.push(svg('line', { class: 'link', x1: x.at(row.before.mean), x2: x.at(row.now.mean), y1: y, y2: y }), svg('circle', { class: 'ring', cx: x.at(row.before.mean), cy: y, r: 5 }));
        const dot = svg('circle', { class: 'dot', cx: x.at(row.now.mean), cy: y, r: 6, fill: color });
        dot.append(svg('title', {}, `${row.name}: ${show(row.now.mean, measure)} (${show(row.now.low, measure)} – ${show(row.now.high, measure)}), n = ${row.now.n}`));
        nodes.push(dot, svg('text', { class: 'row-value', x: right + 14, y: change === undefined ? y + 4 : y - 2 }, show(row.now.mean, measure)));
        if (change !== undefined) nodes.push(svg('text', { class: tone, x: right + 14, y: y + 13 }, `${tone === 'good' ? '▲ ' : tone === 'bad' ? '▼ ' : ''}${showChange(change, measure, row.now.mean)}`));
      });
      this.svg.setAttribute('height', String(height));
      this.svg.replaceChildren(...nodes);
      this.svg.setAttribute('aria-label', rows.map((row) => `${row.name} ${show(row.now.mean, measure)}`).join(', '));
      const key = (kind: string) => text(w, 'i', '', kind);
      this.legend.replaceChildren(holding(w, 'span', '', key('full'), now), ...(before ? [holding(w, 'span', '', key('empty'), before)] : []), holding(w, 'span', '', key('haze'), tr('board.interval')));
    }
  }

  return tagName;
};
