// <dot-plot>: 두 값의 관계. 점 하나 = 세상 하나, 또는 어느 때 하나. tone 을 주면 옅은 쪽이 먼저다
import { elementDefine, eventPointerleave, eventPointermove, onConnectedAfter, onConnectedBodyLight, query, resizeObserver } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Rows } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { number, show, type Measure } from '../utils/measures.ts';
import { around, foot, grid, reference, scale, svg, tell, tipRow, widthOf } from '../utils/plot.ts';
import { colorOf, holding, text } from './shared.ts';

export interface DotData { points: { x: number; y: number; name: string; group?: number; tone?: number }[]; x: Measure; y: Measure; groups?: string[] }

const TOP = 26, FOOT = 42, HEIGHT = 320;

export default (w: Window & typeof globalThis) => {
  const tagName = 'dot-plot';
  if (w.customElements.get(tagName)) return tagName;

  const colorOfDot = ({ group = 0, tone }: DotData['points'][number]) => (tone === undefined ? colorOf(group) : `var(--h${Math.round(3 + tone * 9)})`);

  @elementDefine(tagName, { window: w })
  class DotPlot extends w.HTMLElement implements Chart<DotData> {
    private data?: DotData;
    private spots: [number, number][] = [];
    private drawn = 0;
    @query('svg') private svg!: SVGSVGElement;
    @query('.tip') private tip!: HTMLElement;
    @query('.legend') private legend!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<p class="legend rings"></p><div class="plot"><svg role="img"></svg><div class="tip" hidden></div></div>'; }

    show(data: DotData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    @resizeObserver
    onResize() { if (this.clientWidth !== this.drawn) this.draw(); }

    rows(): Rows { const { points, x, y, groups } = this.data!; return [['', x.title, y.title, ...(groups ? [''] : [])], ...points.map((one) => [one.name, show(one.x, x), show(one.y, y), ...(groups ? [groups[one.group ?? 0]] : [])])]; }

    @onConnectedAfter
    draw() {
      const width = this.clientWidth;
      if (!this.data || !width || !this.svg) return;
      this.drawn = width;
      const { points, x: across, y: up, groups = [] } = this.data, bottom = HEIGHT - FOOT, right = width - 16;
      if (!points.length) return this.svg.replaceChildren();
      const label = (measure: Measure) => (v: number) => (measure.unit === '%' ? show(v, measure) : number(v)), limits = (measure: Measure) => (measure.limit === null ? [] : [measure.limit]);
      const y = scale(...around([...points.map((one) => one.y), ...limits(up)], { zero: points.every((one) => one.y >= 0) && points[0].tone === undefined }), bottom, TOP), left = Math.ceil(widthOf(y.ticks.map(label(up)))) + 12;
      const x = scale(...around([...points.map((one) => one.x), ...limits(across)], { zero: points.every((one) => one.x >= 0) && points[0].tone === undefined }), left, right, { count: Math.max(2, Math.floor(width / 110)) });
      this.spots = points.map((one) => [x.at(one.x), y.at(one.y)]);
      this.svg.setAttribute('height', String(HEIGHT));
      this.svg.replaceChildren(...grid(y, left, right, label(up)), ...foot(x, bottom + 18, label(across), right),
        svg('text', { x: 0, y: 12, class: 'axis' }, `↑ ${up.title}${up.unit && up.unit !== '%' ? ` (${up.unit})` : ''}`), svg('text', { x: right, y: HEIGHT - 4, class: 'axis', 'text-anchor': 'end' }, `${across.title}${across.unit && across.unit !== '%' ? ` (${across.unit})` : ''} →`),
        ...limits(up).flatMap((v) => reference(tr('board.limit', show(v, up)), left, y.at(v), right, y.at(v))), ...limits(across).flatMap((v) => reference(tr('board.limit', show(v, across)), x.at(v), TOP, x.at(v), bottom)),
        ...points.map((one, k) => (one.group === 1 ? svg('rect', { class: 'dot', x: this.spots[k][0] - 4.5, y: this.spots[k][1] - 4.5, width: 9, height: 9, fill: colorOfDot(one), transform: `rotate(45 ${this.spots[k].join(' ')})` }) : svg('circle', { class: 'dot', cx: this.spots[k][0], cy: this.spots[k][1], r: 5, fill: colorOfDot(one) }))));
      this.svg.setAttribute('aria-label', `${across.title} × ${up.title}`);
      this.legend.hidden = !groups.length;
      this.legend.replaceChildren(...groups.map((name, k) => { const key = text(w, 'i', '', k === 1 ? 'full turned' : 'full'); key.style.background = colorOf(k); return holding(w, 'span', '', key, name); }));
    }

    @eventPointermove('svg')
    onPointer(event: PointerEvent) {
      if (!this.spots.length) return;
      const box = this.svg.getBoundingClientRect(), at = [event.clientX - box.left, event.clientY - box.top], away = ([x, y]: [number, number]) => Math.hypot(x - at[0], y - at[1]);
      const k = this.spots.reduce((best, spot, i) => (away(spot) < away(this.spots[best]) ? i : best), 0);
      if (away(this.spots[k]) > 30) return this.leave();
      const one = this.data!.points[k], { x, y } = this.data!;
      tell(this.tip, this.spots[k][0], Math.min(this.spots[k][1], HEIGHT - 110), this.clientWidth, text(w, 'span', one.name, 'note'), tipRow(w, colorOfDot(one), show(one.x, x), x.title), tipRow(w, colorOfDot(one), show(one.y, y), y.title));
    }
    @eventPointerleave('svg')
    leave() { this.tip.hidden = true; }
  }

  return tagName;
};
