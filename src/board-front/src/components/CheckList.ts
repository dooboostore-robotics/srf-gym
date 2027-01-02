// <check-list>: 저절로 살펴본 것들. 누르면 왜 그렇게 말했는지와 무엇을 해 볼지가 펼쳐진다
import { elementDefine, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Rows } from '../utils/api.ts';
import type { Check } from '../utils/diagnose.ts';
import { maybe, tr } from '../utils/i18n.ts';
import { holding, text } from './shared.ts';

const SIGN = { good: '✓', watch: '!', bad: '✕' };

export default (w: Window & typeof globalThis) => {
  const tagName = 'check-list';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class CheckList extends w.HTMLElement implements Chart<Check[]> {
    private data: Check[] = [];

    @onConnectedBodyLight
    render() { return '<div class="checks"></div>'; }

    show(data: Check[]) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }
    rows(): Rows { return [[tr('board.check'), tr('board.state'), ''], ...this.data.map(({ id, state, said }) => [tr(`check.${id}`), tr(`board.state.${state}`), said])]; }

    @onConnectedAfter
    @replaceChildren('.checks')
    draw() {
      const open = new Set([...this.querySelectorAll<HTMLElement>('details[open]')].map((one) => one.dataset.id));
      return this.data.map(({ id, state, said }) => {
        const node = holding(w, 'details', state, holding(w, 'summary', '', text(w, 'i', SIGN[state], 'sign'), text(w, 'b', tr(`check.${id}`)), text(w, 'span', said), text(w, 'small', tr(`board.state.${state}`))),
          ...['why', 'next', 'how'].filter((part) => maybe(`check.${id}.${part}`)).map((part) => holding(w, 'p', '', text(w, 'b', tr(`guide.head.${part}`)), tr(`check.${id}.${part}`))));
        node.dataset.id = id;
        node.open = open.has(id);
        return node;
      });
    }
  }

  return tagName;
};
