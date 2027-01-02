// <report-page>: window.REPORT (srf_gym/report.py 가 이 한 장에 넣는다). run 은 보드와 같은 <run-view> 로, 그 밖의 절은 차례대로
import { createElement, elementDefine, onConnectedAfter, onConnectedBodyLight, query, replaceChildren, subscribeSwcAppMessageBehaviorConnectedDone } from '@dooboostore/simple-web-component';
import type { LineData } from '../../../board-front/src/components/LineChart.ts';
import type { RunView } from '../../../board-front/src/components/RunView.ts';
import { holding, text } from '../../../board-front/src/components/shared.ts';
import type { Chart } from '../../../board-front/src/types/blocks.ts';
import type { Rows, RunData } from '../../../board-front/src/utils/api.ts';
import { tr } from '../../../board-front/src/utils/i18n.ts';
import { LANG_CHANGED } from '../../../board-front/src/utils/language.ts';
import { named, plain } from '../../../board-front/src/utils/measures.ts';
import { smoothed } from '../../../board-front/src/utils/stats.ts';
import type { Section } from '../types/report.ts';

const MANY = 100;  // 점이 이보다 많으면 잔떨림을 고르게 편 선으로

export default (w: Window & typeof globalThis) => {
  const tagName = 'report-page';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class ReportPage extends w.HTMLElement {
    @query('.title') private heading!: HTMLElement;
    @query('.place') private place!: HTMLElement;
    @query('.state') private state!: HTMLElement;
    @query('run-view') private view!: RunView;

    @onConnectedBodyLight
    render() { return '<header><div><h1 class="title"></h1><p class="place"></p></div><span class="state"></span><language-select hidden></language-select></header><run-view hidden></run-view><div class="sections"></div>'; }

    @onConnectedAfter
    @subscribeSwcAppMessageBehaviorConnectedDone(LANG_CHANGED)
    draw() {
      const { title, run } = w.REPORT;
      this.heading.textContent = title;
      this.view.hidden = this.querySelector<HTMLElement>('language-select')!.hidden = !run;  // 검출기 보고서의 글은 한 가지 말로만 있다
      if (!run) return;
      const frames = (shots: typeof run.pictures = []) => shots.map(([iteration, seconds, address]) => ({ iteration, seconds, address }));
      const data: RunData = { ...run, pictures: frames(run.pictures), videos: frames(run.videos) };
      this.heading.textContent = [run.task, named(run.name)[0]].join(' / ');
      this.place.textContent = named(run.name)[1];
      this.state.textContent = run.wanted ? tr('board.progress', run.last, run.wanted) : tr('board.at', run.last);
      this.view.show(data, [data], () => 0, true);
    }

    @onConnectedAfter
    @replaceChildren('.sections')
    parts() {
      const { tiles, sections } = w.REPORT;
      return [...(tiles.length ? [holding(w, 'div', 'tiles', ...tiles.map(([value, name]) => holding(w, 'div', '', text(w, 'b', value), text(w, 'span', name))))] : []), ...sections.map((section) => this.section(section))];
    }

    private section({ title, note, rows, curves, pictures, drawing, text: words, folded }: Section) {
      const inside: Node[] = [], chart = <Data>(tag: string, data: Data) => { const node = createElement<Chart<Data>>(w, tag); node.show(data); return node; };
      if (note) inside.push(text(w, 'p', note, 'note'));
      if (rows) inside.push(chart<Rows>('score-table', rows));
      if (curves) inside.push(holding(w, 'div', 'blocks-grid', ...curves.map(([name, points]) => holding(w, 'figure', '', text(w, 'figcaption', name), chart<LineData>('line-chart', { measure: plain(name), x: '', dots: true, lines: [{ name, slot: 0, points: points.length > MANY ? smoothed(points, 0.9) : points, faint: points.length > MANY ? points : undefined }] })))));
      if (pictures) inside.push(createElement(w, 'div', { attrs: { class: 'pictures', tabindex: '0', role: 'region', 'aria-label': title } }));
      for (const [caption, src] of pictures ?? []) (inside.at(-1) as HTMLElement).append(holding(w, 'figure', '', text(w, 'figcaption', caption), createElement<HTMLImageElement>(w, 'img', { property: { src, alt: tr('board.file_gone', src) } })));
      if (drawing) inside.push(createElement(w, 'div', { attrs: { class: 'raw' }, innerHtml: drawing }));
      if (words) inside.push(text(w, 'pre', words));
      return holding(w, 'section', '', ...(folded ? [holding(w, 'details', '', text(w, 'summary', title), ...inside)] : [text(w, 'h2', title), ...inside]));
    }
  }

  return tagName;
};
