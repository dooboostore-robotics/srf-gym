// <score-table>: 첫 줄이 이름줄인 표. 칸은 수 · 글 · [글, 작은 설명]
import { elementDefine, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Cell, Rows } from '../utils/api.ts';
import { number } from '../utils/measures.ts';
import { holding, text } from './shared.ts';

export type ScoreTable = Chart<Rows>;

export default (w: Window & typeof globalThis) => {
  const tagName = 'score-table';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class ScoreTableImpl extends w.HTMLElement implements ScoreTable {
    private said: Rows = [];

    @onConnectedBodyLight
    render() { return '<div class="scroll"><table></table></div>'; }

    show(rows: Rows) {
      this.said = rows;
      if (this.firstElementChild) this.draw();
    }
    rows(): Rows { return this.said; }

    @onConnectedAfter
    @replaceChildren('table')
    draw() {
      const [head = [], ...body] = this.said;
      return [holding(w, 'tr', '', ...head.map((cell) => text(w, 'th', String(cell)))), ...body.map((row) => holding(w, 'tr', '', ...row.map((cell) => this.cell(cell))))];
    }

    private cell(cell: Cell) {
      if (Array.isArray(cell)) return holding(w, 'td', '', cell[0], text(w, 'small', cell[1]));
      return text(w, 'td', typeof cell === 'number' ? number(cell) : cell);
    }
  }

  return tagName;
};
