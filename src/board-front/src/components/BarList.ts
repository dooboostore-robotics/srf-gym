// <bar-list>: 0 에서 오른쪽 (더함) 과 왼쪽 (뺌) 으로 뻗는 막대. minus 를 주면 한 줄에 둘 다
import { elementDefine, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Rows } from '../utils/api.ts';
import { number } from '../utils/measures.ts';
import { holding, text } from './shared.ts';

export interface BarData { head: string; rows: { name: string; note?: string; value: number; minus?: number }[]; plus: string; minus: string }

export default (w: Window & typeof globalThis) => {
  const tagName = 'bar-list';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class BarList extends w.HTMLElement implements Chart<BarData> {
    private data?: BarData;

    @onConnectedBodyLight
    render() { return '<div class="bars"></div>'; }

    show(data: BarData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    rows(): Rows {
      const { head, rows, plus, minus } = this.data!, both = rows.some((row) => row.minus !== undefined);
      return both ? [[head, plus, minus], ...rows.map((row) => [row.name, row.value, row.minus ?? 0])] : [[head, plus], ...rows.map((row) => [row.name, Number(row.value.toPrecision(4))])];
    }

    @onConnectedAfter
    @replaceChildren('.bars')
    draw() {
      if (!this.data) return [];
      const { rows, plus, minus } = this.data, parts = rows.map((row) => ({ ...row, up: Math.max(row.value, 0), down: row.minus ?? Math.max(-row.value, 0) }));
      const most = Math.max(...parts.map(({ up }) => up), 0), least = Math.max(...parts.map(({ down }) => down), 0), whole = most + least || 1;
      const bar = (kind: string, size: number) => { const node = text(w, 'i', '', kind); node.style.width = `${size / whole * 100}%`; return node; };
      const side = (kind: string, room: number, ...inside: Node[]) => { const node = holding(w, 'div', kind, ...inside); node.style.flexBasis = `${room / whole * 100}%`; return node; };
      return [holding(w, 'p', 'legend blocks', holding(w, 'span', '', text(w, 'i', '', 'down'), minus), holding(w, 'span', '', text(w, 'i', '', 'up'), plus)),
        ...parts.map(({ name, note, up, down, minus: both }) => holding(w, 'div', 'bar-row', holding(w, 'span', 'name', name, ...(note ? [text(w, 'small', note)] : [])),
          holding(w, 'div', 'track', side('left', least, ...(down ? [bar('down', down)] : [])), side('right', most, ...(up ? [bar('up', up)] : []))),
          both === undefined ? text(w, 'b', `${down ? '−' : ''}${number(up || down)}`) : text(w, 'b', `+${up} / −${down}`)))].map((node) => {
        for (const one of node.querySelectorAll<HTMLElement>('.left > i, .right > i')) { const room = one.parentElement!.style.flexBasis; one.style.width = `${parseFloat(one.style.width) / parseFloat(room) * 100}%`; }
        return node;
      });
    }
  }

  return tagName;
};
