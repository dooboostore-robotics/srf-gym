// <chart-card>: 그래프 하나의 둘레. 무엇을 묻는 그래프인지 · 읽는 법 (펼침) · 표로 보기 · CSV 받기
import { createElement, elementDefine, eventClick, onConnectedAfter, onConnectedBodyLight, query } from '@dooboostore/simple-web-component';
import type { Block, Chart } from '../types/blocks.ts';
import { maybe, tr } from '../utils/i18n.ts';
import type { ScoreTable } from './ScoreTable.ts';
import { holding, text } from './shared.ts';

export interface ChartCard extends HTMLElement { show(block: Block): void }

const PARTS = ['what', 'read', 'good', 'bad', 'next', 'how'], MOST = 300;

export default (w: Window & typeof globalThis) => {
  const tagName = 'chart-card';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class ChartCardImpl extends w.HTMLElement implements ChartCard {
    private block?: Block;
    private chart?: Chart;
    @query('h3') private heading!: HTMLElement;
    @query('.question') private question!: HTMLElement;
    @query('.stage') private stage!: HTMLElement;
    @query('.as-table') private table!: HTMLElement;
    @query('.guide') private guide!: HTMLDetailsElement;
    @query('[data-do=table]') private tableButton!: HTMLButtonElement;
    @query('[data-do=csv]') private csvButton!: HTMLButtonElement;

    @onConnectedBodyLight
    render() {
      return `
        <header><div><h3></h3><p class="question"></p></div><div class="tools"><button type="button" data-do="table" aria-pressed="false"></button><button type="button" data-do="csv"></button></div></header>
        <div class="stage"></div><div class="as-table" hidden></div><details class="guide"><summary></summary><dl></dl></details>`;
    }

    show(block: Block) {
      this.block = block;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    draw() {
      if (!this.block) return;
      const { as, title = '', question = '', guide, about, data } = this.block;
      this.heading.textContent = title;
      this.question.textContent = question;
      if (this.chart?.localName !== as) this.stage.replaceChildren(this.chart = createElement<Chart>(w, as));
      this.chart!.show(data);
      this.csvButton.textContent = 'CSV';
      this.csvButton.title = tr('board.csv');
      this.csvButton.hidden = !this.chart!.rows;
      this.tableButton.hidden = !this.chart!.rows || as === 'score-table';
      const asTable = this.tableButton.getAttribute('aria-pressed') === 'true';
      this.tableButton.textContent = tr(asTable ? 'board.as_chart' : 'board.as_table');
      if (asTable) this.fill();
      this.guide.querySelector('summary')!.textContent = tr('board.guide');
      const said = PARTS.map((part): [string, string] => [part, part === 'what' && about ? [about, maybe(`guide.${guide}.what`)].filter(Boolean).join(' ') : maybe(`guide.${guide}.${part}`)]).filter(([, words]) => words);
      this.guide.hidden = !said.length;
      this.guide.querySelector('dl')!.replaceChildren(...said.flatMap(([part, words]) => [text(w, 'dt', tr(`guide.head.${part}`)), text(w, 'dd', words)]));
    }

    @eventClick('[data-do=table]')
    onTable() {
      const on = this.tableButton.getAttribute('aria-pressed') !== 'true';
      this.tableButton.setAttribute('aria-pressed', String(on));
      this.tableButton.textContent = tr(on ? 'board.as_chart' : 'board.as_table');
      this.table.hidden = !on;
      this.stage.hidden = on;
      if (on) this.fill(); else this.chart!.show(this.block!.data);
    }

    private fill() {
      const [head, ...rows] = this.chart!.rows!(), table = createElement<ScoreTable>(w, 'score-table');
      table.show([head, ...rows.slice(-MOST)]);
      this.table.replaceChildren(...(rows.length > MOST ? [text(w, 'p', tr('board.last_rows', MOST, rows.length), 'note')] : []), holding(w, 'div', 'tall', table));
    }

    @eventClick('[data-do=csv]')
    onCsv() {
      // 글로 시작하는 = + @ 는 표 프로그램이 식으로 읽는다: 앞에 ' 를 붙인다
      const cell = (v: unknown) => `"${String(Array.isArray(v) ? v[0] : v).replace(/^([=+@])/, "'$1").replaceAll('"', '""')}"`;
      const address = URL.createObjectURL(new Blob([`\uFEFF${this.chart!.rows!().map((row) => row.map(cell).join(',')).join('\r\n')}`], { type: 'text/csv' }));
      createElement<HTMLAnchorElement>(w, 'a', { property: { href: address, download: `${this.block!.title}.csv` } }).click();
      w.setTimeout(() => URL.revokeObjectURL(address), 1000);
    }
  }

  return tagName;
};
