// <heat-map>: 줄 × 칸의 표를 색의 짙기로. 진한 쪽이 늘 큰 값이다. 글자도 있어서 색을 못 가려도 읽힌다
import { elementDefine, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Rows } from '../utils/api.ts';
import { show, type Measure } from '../utils/measures.ts';
import { holding, text } from './shared.ts';

export interface HeatData { corner: string; columns: string[]; rows: { name: string; note?: string; cells: (number | null)[]; hints?: string[] }[]; measure: Measure; low: number; high: number }

const STEPS = 12;

export default (w: Window & typeof globalThis) => {
  const tagName = 'heat-map';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class HeatMap extends w.HTMLElement implements Chart<HeatData> {
    private data?: HeatData;

    @onConnectedBodyLight
    render() { return '<div class="scroll"><table class="heat"></table></div>'; }

    show(data: HeatData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    rows(): Rows {
      const { corner, columns, rows, measure } = this.data!;
      return [[corner, ...columns], ...rows.map(({ name, cells }) => [name, ...cells.map((v) => (v === null ? '' : show(v, measure)))])];
    }

    @onConnectedAfter
    @replaceChildren('table')
    draw() {
      if (!this.data) return [];
      const { corner, columns, rows, measure, low, high } = this.data, range = high - low || 1;
      const key = holding(w, 'div', 'ramp', text(w, 'span', show(low, measure)), ...Array.from({ length: STEPS + 1 }, (_, k) => text(w, 'i', '', `h${k}`)), text(w, 'span', show(high, measure)));
      const caption = holding(w, 'caption', '', key);
      return [caption, holding(w, 'tr', '', ...[corner, ...columns].map((name) => text(w, 'th', name))), ...rows.map(({ name, note, cells, hints }) => holding(w, 'tr', '', holding(w, 'th', '', name, ...(note ? [text(w, 'small', note)] : [])), ...cells.map((v, k) => {
        const cell = text(w, 'td', v === null ? '–' : show(v, measure), v === null ? 'none' : `h${Math.round(Math.min(Math.max((v - low) / range, 0), 1) * STEPS)}`);
        cell.title = `${name} · ${columns[k]}${hints?.[k] ? `: ${hints[k]}` : ''}`;
        return cell;
      })))];
    }
  }

  return tagName;
};
