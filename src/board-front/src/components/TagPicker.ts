// <tag-picker>: 적힌 기록들에서 찾아 고른다. Says 'tags' (string[]) and 'pair' ([가로, 세로]).
import { createElement, elementDefine, emitCustomEvent, eventChangeDelegateLight, eventInputDelegateLight, onConnectedAfter, onConnectedBodyLight, query } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import { tr } from '../utils/i18n.ts';
import { holding, text } from './shared.ts';

export interface PickerData { tags: { tag: string; title: string }[]; chosen: string[]; pair: [string, string] }

export default (w: Window & typeof globalThis) => {
  const tagName = 'tag-picker';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class TagPicker extends w.HTMLElement implements Chart<PickerData> {
    private data?: PickerData;
    private said = '';
    @query('[type=search]') private search!: HTMLInputElement;
    @query('.tags') private list!: HTMLElement;
    @query('.pair') private pair!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<input type="search"><div class="tags"></div><div class="pair"></div>'; }

    show(data: PickerData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    draw() {
      const said = JSON.stringify([this.data, tr('board.search')]);
      if (!this.data || said === this.said) return;  // 그대로면 둔다: 누르고 있는 것이 없어지지 않게
      this.said = said;
      const { tags, chosen, pair } = this.data, at = (w.document.activeElement as HTMLInputElement | null)?.value;
      this.search.placeholder = tr('board.search');
      this.search.setAttribute('aria-label', tr('board.search'));
      this.list.replaceChildren(...tags.map(({ tag, title }) => {
        const label = holding(w, 'label', '', createElement<HTMLInputElement>(w, 'input', { property: { type: 'checkbox', value: tag, checked: chosen.includes(tag) } }), text(w, 'span', title), ...(title === tag ? [] : [text(w, 'small', tag)]));
        label.dataset.find = `${title} ${tag}`.toLowerCase();
        return label;
      }));
      this.pair.replaceChildren(text(w, 'b', tr('board.relation')), ...pair.map((mine, k) => {
        const select = createElement<HTMLSelectElement>(w, 'select', { attrs: { 'aria-label': tr(k ? 'board.up' : 'board.across') } });
        select.append(...tags.map(({ tag, title }) => createElement<HTMLOptionElement>(w, 'option', { property: { value: tag, textContent: title, selected: tag === mine } })));
        return holding(w, 'label', '', tr(k ? 'board.up' : 'board.across'), select);
      }));
      this.filter();
      if (at) this.list.querySelector<HTMLInputElement>(`input[value="${CSS.escape(at)}"]`)?.focus();
    }

    @eventInputDelegateLight('[type=search]')
    filter() {
      const words = this.search.value.toLowerCase().split(/\s+/).filter(Boolean);
      for (const label of this.list.children as unknown as HTMLElement[]) label.hidden = !words.every((word) => label.dataset.find!.includes(word));
    }

    @eventChangeDelegateLight('.tags input')
    @emitCustomEvent('tags', { bubbles: true } as never)
    onTags() { return [...this.list.querySelectorAll<HTMLInputElement>('input:checked')].map(({ value }) => value); }

    @eventChangeDelegateLight('.pair select')
    @emitCustomEvent('pair', { bubbles: true } as never)
    onPair() { return [...this.pair.querySelectorAll('select')].map(({ value }) => value); }
  }

  return tagName;
};
