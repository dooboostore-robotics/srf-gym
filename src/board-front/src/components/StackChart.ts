// <stack-chart>: 하나의 전체가 무엇으로 나뉘는지가 배우면서 어떻게 바뀌나 (쌓은 면적, 더하면 100%)
import { elementDefine, eventBlur, eventKeydown, eventPointerleave, eventPointermove, onConnectedAfter, onConnectedBodyLight, query, resizeObserver } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Point, Rows } from '../utils/api.ts';
import { number, plain, show } from '../utils/measures.ts';
import { foot, grid, path, scale, svg, tell, tipRow, type Scale } from '../utils/plot.ts';
import { thinned } from '../utils/stats.ts';
import { colorOf, holding, text } from './shared.ts';

export interface StackData { series: { name: string; slot: number; points: Point[] }[]; x: string; height?: number }

const TOP = 10, FOOT = 22, LEFT = 46, SHARE = plain('', '%');

export default (w: Window & typeof globalThis) => {
  const tagName = 'stack-chart';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class StackChart extends w.HTMLElement implements Chart<StackData> {
    private data?: StackData;
    private shares: [x: number, shares: number[]][] = [];
    private x: Scale = scale(0, 1, 0, 1);
    private at = Infinity;
    private drawn = 0;
    @query('svg') private svg!: SVGSVGElement;
    @query('.tip') private tip!: HTMLElement;
    @query('.legend') private legend!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<p class="legend blocks"></p><div class="plot"><svg role="img" tabindex="0"></svg><div class="tip" hidden></div></div>'; }

    show(data: StackData) {
      this.data = data;
      const tables = data.series.map(({ points }) => new Map(points));
      this.shares = (data.series[0]?.points ?? []).map(([x]) => {
        const values = tables.map((table) => Math.max(table.get(x) ?? 0, 0)), sum = values.reduce((a, b) => a + b, 0);
        return [x, values.map((v) => (sum ? v / sum : 0))];
      });
      if (this.firstElementChild) this.draw();
    }
    @resizeObserver
    onResize() { if (this.clientWidth !== this.drawn) this.draw(); }

    rows(): Rows { return [[this.data!.x, ...this.data!.series.map(({ name }) => `${name} (%)`)], ...this.shares.map(([x, shares]) => [String(x), ...shares.map((v) => Number((v * 100).toFixed(1)))])]; }

    @onConnectedAfter
    draw() {
      const width = this.clientWidth;
      if (!this.data || !width || !this.svg || !this.shares.length) return;
      this.drawn = width;
      const { series, height = 230 } = this.data, bottom = height - FOOT, points = thinned(this.shares, 160), right = width - 16;
      this.svg.setAttribute('height', String(height));
      this.x = scale(points[0][0], points.at(-1)![0], LEFT, right, { count: Math.max(2, Math.floor(width / 110)) });
      const y = scale(0, 1, bottom, TOP), under = points.map(() => 0), nodes: Node[] = [];
      series.forEach(({ slot }, k) => {
        const low = points.map(([x], i): [number, number] => [this.x.at(x), y.at(under[i])]);
        points.forEach(([, shares], i) => { under[i] += shares[k]; });
        const high = points.map(([x], i): [number, number] => [this.x.at(x), y.at(under[i])]);
        nodes.push(svg('path', { class: 'area', d: `${path(low)}${path(high.reverse()).replace('M', 'L')}Z`, fill: colorOf(slot) }));
      });
      this.svg.replaceChildren(...nodes, ...grid(y, LEFT, LEFT, (v) => show(v, SHARE)), ...foot(this.x, height - 4, number, right), svg('line', { class: 'cross', y1: TOP, y2: bottom, visibility: 'hidden' }));
      this.svg.setAttribute('aria-label', series.map(({ name }, k) => `${name} ${show(points.at(-1)![1][k], SHARE)}`).join(', '));
      this.legend.replaceChildren(...series.map(({ name, slot }, k) => { const key = w.document.createElement('i'); key.style.background = colorOf(slot); return holding(w, 'span', '', key, name, text(w, 'b', show(points.at(-1)![1][k], SHARE))); }));
    }

    @eventPointermove('svg')
    onPointer(event: PointerEvent) { this.read(event.clientX - this.svg.getBoundingClientRect().left); }
    @eventKeydown('svg')
    onKey(event: KeyboardEvent) {
      const by = { ArrowLeft: -8, ArrowRight: 8 }[event.key];
      if (!by) return;
      event.preventDefault();
      this.read(Math.min(this.at, this.drawn) + by);
    }
    @eventPointerleave('svg')
    @eventBlur('svg')
    leave() {
      this.tip.hidden = true;
      this.svg.querySelector('.cross')?.setAttribute('visibility', 'hidden');
    }
    private read(at: number) {
      if (!this.shares.length) return;
      this.at = Math.min(Math.max(at, LEFT), this.drawn);
      const [x, shares] = this.shares.reduce((a, b) => (Math.abs(this.x.at(b[0]) - this.at) < Math.abs(this.x.at(a[0]) - this.at) ? b : a)), spot = this.x.at(x), cross = this.svg.querySelector('.cross')!;
      for (const [name, value] of [['x1', spot], ['x2', spot], ['visibility', 'visible']]) cross.setAttribute(String(name), String(value));
      tell(this.tip, spot, 8, this.clientWidth, text(w, 'span', `${this.data!.x} ${number(x)}`, 'note'), ...this.data!.series.map(({ name, slot }, k) => tipRow(w, colorOf(slot), show(shares[k], SHARE), name)));
    }
  }

  return tagName;
};
