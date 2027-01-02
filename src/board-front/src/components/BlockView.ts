// <block-view>: views/ 가 정한 조각들을 차례대로. 같은 조각은 그대로 두고 값만 바꾼다: 펼친 것 · 보고 있는 것이 없어지지 않게
import { createElement, elementDefine, onConnectedAfter, onConnectedBodyLight, query } from '@dooboostore/simple-web-component';
import type { Block, Chart, Part } from '../types/blocks.ts';
import { text } from './shared.ts';

export interface BlockView extends HTMLElement { show(parts: Part[]): void }

export default (w: Window & typeof globalThis) => {
  const tagName = 'block-view';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class BlockViewImpl extends w.HTMLElement implements BlockView {
    private said: Part[] = [];
    private made = new Map<string, HTMLElement>();
    @query('.parts') private parts!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<div class="parts"></div>'; }

    show(parts: Part[]) {
      this.said = parts;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    draw() {
      const parts = this.said, used = new Set<string>(), keep = (id: string, make: () => HTMLElement) => {
        used.add(id);
        if (!this.made.has(id)) this.made.set(id, make());
        return this.made.get(id)!;
      };
      const put = (parent: HTMLElement, children: HTMLElement[]) => {
        children.forEach((child, k) => { if (parent.children[k] !== child) parent.insertBefore(child, parent.children[k] ?? null); });
        while (parent.children.length > children.length) parent.lastElementChild!.remove();
      };
      const jobs: [Chart, Block][] = [];
      put(this.parts, parts.map(({ id, title = '', note = '', blocks }) => {
        const section = keep(`part ${id}`, () => createElement(w, 'section', { innerHtml: '<h2></h2><p class="note"></p><div class="blocks-grid"></div>' })), [heading, words, grid] = section.children as unknown as HTMLElement[];
        heading.textContent = title; heading.hidden = !title;
        words.textContent = note; words.hidden = !note;
        put(grid, blocks.map((block) => {
          const node = keep(`${id} ${block.id} ${block.as}`, () => createElement(w, block.title ? 'chart-card' : block.as));
          node.classList.toggle('wide', block.wide ?? !block.title);
          jobs.push([node as Chart, block]);
          return node;
        }));
        return section;
      }));
      for (const id of [...this.made.keys()]) if (!used.has(id)) this.made.delete(id);
      for (const [node, block] of jobs) node.show(block.title ? block : block.data);  // 자리를 잡은 뒤에: 너비를 안다
    }
  }

  return tagName;
};
