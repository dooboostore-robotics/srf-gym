// <line-chart>: 몇 번째 배움 (또는 어떤 값) 에 따른 선들. 오차 띠 · 흐린 원래 선 · 기준선. 마우스나 ← → 로 그 자리의 값을 읽는다
import { elementDefine, eventBlur, eventKeydown, eventPointerleave, eventPointermove, onConnectedAfter, onConnectedBodyLight, query, resizeObserver } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Point, Rows } from '../utils/api.ts';
import { number, show, type Measure } from '../utils/measures.ts';
import { around, foot, grid, path, reference, scale, svg, tell, tipRow, widthOf, type Scale } from '../utils/plot.ts';
import { thinned } from '../utils/stats.ts';
import { colorOf, holding, text } from './shared.ts';

/** faint: 고르게 펴기 전의 값 · band: [x, 아래, 위] · context: 견주려고 놓은 회색 선 */
export interface Line { name: string; slot: number; points: Point[]; band?: [number, number, number][]; faint?: Point[]; context?: boolean }
/** named: 가로축의 이름을 그래프에 적는다 */
export interface LineData { lines: Line[]; measure: Measure; x: string; refs?: { name: string; value: number }[]; limit?: { name: string; x: number }; dots?: boolean; log?: boolean; zero?: boolean; height?: number; named?: boolean }

const TOP = 14, FOOT = 22;

export default (w: Window & typeof globalThis) => {
  const tagName = 'line-chart';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class LineChart extends w.HTMLElement implements Chart<LineData> {
    private data?: LineData;
    private lines: Line[] = [];
    private x: Scale = scale(0, 1, 0, 1);
    private left = 0;
    private right = 0;
    private at = Infinity;  // 글쇠로 읽는 자리
    @query('svg') private svg!: SVGSVGElement;
    @query('.tip') private tip!: HTMLElement;
    @query('.legend') private legend!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<p class="legend"></p><div class="plot"><svg role="img" tabindex="0"></svg><div class="tip" hidden></div></div>'; }

    show(data: LineData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    @resizeObserver
    onResize() { if (this.clientWidth !== this.right + 16) this.draw(); }

    rows(): Rows {
      const { lines, x, measure } = this.data!, tables = lines.map(({ points }) => new Map(points)), bands = lines.map(({ band }) => new Map(band?.map(([at, low, high]) => [at, [low, high]])));
      const all = [...new Set(lines.flatMap(({ points }) => points.map(([at]) => at)))].sort((a, b) => a - b), unit = measure.unit ? ` (${measure.unit})` : '', times = measure.unit === '%' ? 100 : 1;
      const cell = (v: number | undefined) => (v === undefined ? '' : Number((v * times).toPrecision(4)));
      return [[x, ...lines.flatMap(({ name, band }) => [name + unit, ...(band ? [`${name} 95% ↓`, `${name} 95% ↑`] : [])])],
        ...all.map((at) => [String(Number(at.toPrecision(5))), ...lines.flatMap(({ band }, k) => [cell(tables[k].get(at)), ...(band ? [cell(bands[k].get(at)?.[0]), cell(bands[k].get(at)?.[1])] : [])])])];
    }

    @onConnectedAfter
    draw() {
      const width = this.clientWidth;
      if (!this.data || !width || !this.svg) return;
      const { measure, refs = [], limit, dots, log = false, zero, height = 210, named } = this.data, under = FOOT + (named ? 18 : 0), bottom = height - under;
      this.lines = this.data.lines.filter(({ points }) => points.length).map((line) => ({ ...line, points: thinned(line.points), faint: line.faint && thinned(line.faint) }));
      this.svg.setAttribute('height', String(height));
      this.right = width - 16;
      const every = this.lines.flatMap(({ points, band = [], faint = [] }) => [...points.map(([, v]) => v), ...band.flatMap(([, low, high]) => [low, high]), ...faint.map(([, v]) => v)]).concat(refs.map(({ value }) => value)).filter((v) => Number.isFinite(v) && (!log || v > 0));
      if (!every.length) return this.svg.replaceChildren();
      const room = around(every, { zero, log });
      if (measure.unit === '%' && Math.max(...every) <= 1) room[1] = Math.min(room[1], 1);
      const y = scale(...room, bottom, TOP, { log }), label = (v: number) => (measure.unit === '%' ? show(v, measure) : number(v));
      this.left = Math.ceil(widthOf(y.ticks.map(label))) + 12;
      const xs = this.lines.flatMap(({ points }) => points.map(([at]) => at));
      this.x = scale(Math.min(...xs), Math.max(...xs), this.left + 4, this.right - 8, { count: Math.max(2, Math.floor(width / 110)) });
      const spot = ([at, v]: Point): [number, number] => [this.x.at(at), y.at(log ? Math.max(v, room[0]) : v)];
      const nodes: Node[] = [...grid(y, this.left, this.right, label), ...foot(this.x, bottom + 18, number, this.right - 8), ...(named ? [svg('text', { class: 'axis', x: this.right, y: height - 3, 'text-anchor': 'end' }, `${this.data.x} →`)] : [])];
      const order = [...this.lines].sort((a, b) => Number(!a.context) - Number(!b.context)), color = ({ slot, context }: Line) => (context ? 'var(--muted)' : colorOf(slot));
      for (const line of order) if (line.band?.length) nodes.push(svg('path', { d: `${path(line.band.map(([at, low]) => spot([at, low])))}${path([...line.band].reverse().map(([at, , high]) => spot([at, high]))).replace('M', 'L')}Z`, fill: color(line), opacity: 0.13 }));
      for (const { name, value } of refs) nodes.push(...reference(`${name} ${show(value, measure)}`, this.left, y.at(value), this.right, y.at(value)));
      if (limit) nodes.push(...reference(limit.name, this.x.at(limit.x), TOP, this.x.at(limit.x), bottom));
      for (const line of order) {
        if (line.faint) nodes.push(svg('path', { d: path(line.faint.map(spot)), class: 'line faint', stroke: color(line) }));
        nodes.push(svg('path', { d: path(line.points.map(spot)), class: 'line', stroke: color(line) }));
        const [endX, endY] = spot(line.points.at(-1)!);
        if (dots && line.points.length < 60) nodes.push(...line.points.map((point) => svg('circle', { class: 'dot', cx: spot(point)[0], cy: spot(point)[1], r: 4, fill: color(line) })));
        else if (!limit) nodes.push(svg('circle', { class: 'dot', cx: endX, cy: endY, r: 4, fill: color(line) }));
      }
      nodes.push(svg('line', { class: 'cross', y1: TOP, y2: bottom, visibility: 'hidden' }));
      this.svg.replaceChildren(...nodes);
      this.svg.setAttribute('aria-label', `${measure.title}: ${this.lines.map(({ name, points }) => `${name} ${show(points[0][1], measure)} → ${show(points.at(-1)![1], measure)}`).join(', ')}`);
      this.legend.hidden = this.lines.length < 2;
      this.legend.replaceChildren(...this.lines.map((line) => { const key = w.document.createElement('i'); key.style.background = color(line); return holding(w, 'span', '', key, line.name); }));
    }

    @eventPointermove('svg')
    onPointer(event: PointerEvent) { this.read(event.clientX - this.svg.getBoundingClientRect().left); }

    @eventKeydown('svg')
    onKey(event: KeyboardEvent) {
      const by = { ArrowLeft: -8, ArrowRight: 8 }[event.key];
      if (!by) return;
      event.preventDefault();
      this.read(Math.min(this.at, this.right) + by);
    }

    @eventPointerleave('svg')
    @eventBlur('svg')
    leave() {
      this.tip.hidden = true;
      this.svg.querySelector('.cross')?.setAttribute('visibility', 'hidden');
    }

    private read(at: number) {
      if (!this.lines.length) return;
      this.at = Math.min(Math.max(at, this.left), this.right);
      const away = ([x]: Point) => Math.abs(this.x.at(x) - this.at), { measure, x } = this.data!;
      const near = this.lines.map((line) => ({ line, point: line.points.reduce((a, b) => (away(b) < away(a) ? b : a)) })), found = near.map(({ point }) => point).reduce((a, b) => (away(b) < away(a) ? b : a))[0], spot = this.x.at(found);
      const cross = this.svg.querySelector('.cross')!;
      for (const [name, value] of [['x1', spot], ['x2', spot], ['visibility', 'visible']]) cross.setAttribute(String(name), String(value));
      const rows = near.filter(({ point }) => Math.abs(this.x.at(point[0]) - spot) < 4).map(({ line, point }) => {
        const range = line.band?.find(([one]) => one === point[0]);
        return tipRow(w, line.context ? 'var(--muted)' : colorOf(line.slot), show(point[1], measure), range ? `${line.name} (${show(range[1], measure)} – ${show(range[2], measure)})` : line.name);
      });
      tell(this.tip, spot, 8, this.clientWidth, text(w, 'span', `${x} ${number(found)}`, 'note'), ...rows);
    }
  }

  return tagName;
};
