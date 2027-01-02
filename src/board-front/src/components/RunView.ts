// <run-view>: run 하나를 보는 화면. 탭 · 고르개 한 줄 · 그 탭의 그래프들. 보드와 보고서가 같은 것을 쓴다. Says 'tab' (이름).
import { createElement, elementDefine, emitCustomEvent, event, eventClickDelegateLight, eventInputDelegateLight, eventKeydown, matchedElement, onConnectedAfter, onConnectedBodyLight, query, subscribeSwcAppMessageBehaviorConnectedDone } from '@dooboostore/simple-web-component';
import type { Looking } from '../types/blocks.ts';
import type { RunData } from '../utils/api.ts';
import { tr, useTexts } from '../utils/i18n.ts';
import { LANG_CHANGED } from '../utils/language.ts';
import { fieldMeasure, fieldsOf } from '../views/common.ts';
import { filters, views } from '../views/index.ts';
import type { BlockView } from './BlockView.ts';
import { holding, text } from './shared.ts';

export interface RunView extends HTMLElement { show(run: RunData, runs: RunData[], slotOf: (name: string) => number, alone?: boolean): void; open(tab: string): void }

const CHOICES = { against: ['before', 'first', 'best'], recent: ['0', '500', '200'], axis: ['iteration', 'steps'] };

export default (w: Window & typeof globalThis) => {
  const tagName = 'run-view';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RunViewImpl extends w.HTMLElement implements RunView {
    private seen?: Pick<Looking, 'run' | 'runs' | 'slotOf'>;
    private alone = false;
    private tab = 'overview';
    private made = '';
    private tags = ['Train/mean_reward', 'Policy/mean_std'];
    private pair: [string, string] = ['Policy/mean_std', 'Train/mean_reward'];
    @query('.tabs') private tabs!: HTMLElement;
    @query('.filters') private filterRow!: HTMLElement;
    @query('block-view') private blocks!: BlockView;

    @onConnectedBodyLight
    render() { return '<div class="bar"><div class="tabs" role="tablist"></div><div class="filters"></div></div><div role="tabpanel" id="panel"><block-view></block-view></div>'; }

    /** alone: run 이 하나뿐인 곳 (보고서) 에는 비교가 없다 */
    show(run: RunData, runs: RunData[], slotOf: (name: string) => number, alone = false) {
      [this.seen, this.alone] = [{ run, runs, slotOf }, alone];
      this.draw();
    }
    open(tab: string) {
      if (views[tab]) this.tab = tab;
      if (this.seen) this.draw();
    }

    @onConnectedAfter
    @subscribeSwcAppMessageBehaviorConnectedDone(LANG_CHANGED)
    @eventInputDelegateLight('.filters select, .filters input')
    draw() {
      if (!this.seen || !this.firstElementChild) return;  // 틀은 붙은 뒤에 그려진다: 그때 다시 불린다
      const { run } = this.seen;
      useTexts(run.lang);
      this.frame(run);
      const chosen = (name: string) => this.filterRow.querySelector<HTMLInputElement | HTMLSelectElement>(`[name=${name}]`)?.value ?? '';
      this.blocks.show(views[this.tab]({
        ...this.seen, field: chosen('field'), against: chosen('against') as Looking['against'], recent: Number(chosen('recent')), weight: Number(chosen('weight')), bySteps: chosen('axis') === 'steps', tags: this.tags, pair: this.pair,
      }));
    }

    /** 탭과 고르개는 글이나 재는 것이 바뀔 때만 다시 만든다: 고른 값은 이어진다 */
    private frame(run: RunData) {
      const names = Object.keys(views).filter((name) => name !== 'compare' || !this.alone), fields = fieldsOf(run), titles = fields.map((field) => fieldMeasure(run, field).title);
      const made = JSON.stringify([this.tab, names.map((name) => tr(`tab.${name}`)), fields, titles]);
      if (made === this.made) return;
      this.made = made;
      const held = this.tabs.contains(w.document.activeElement), before = new Map([...this.filterRow.querySelectorAll<HTMLInputElement | HTMLSelectElement>('[name]')].map((one) => [one.name, one.value]));
      this.tabs.replaceChildren(...names.map((name) => createElement<HTMLButtonElement>(w, 'button', { attrs: { type: 'button', role: 'tab', 'data-tab': name, 'aria-selected': String(name === this.tab), 'aria-controls': 'panel', tabindex: name === this.tab ? '0' : '-1' }, property: { textContent: tr(`tab.${name}`) } })));
      if (held) this.tabs.querySelector<HTMLElement>('[aria-selected=true]')!.focus();
      const select = (name: string, options: [string, string][], first: string) => {
        const node = createElement<HTMLSelectElement>(w, 'select', { attrs: { name } });
        node.append(...options.map(([value, textContent]) => createElement<HTMLOptionElement>(w, 'option', { property: { value, textContent } })));
        node.value = options.some(([value]) => value === before.get(name)) ? before.get(name)! : first;
        return node;
      };
      const label = (name: string, control: HTMLElement) => { const node = holding(w, 'label', '', tr(`filter.${name}`), control); node.hidden = !filters[this.tab].includes(name) || (name === 'field' && !fields.length) || (name === 'against' && !fields.length); return node; };
      const headline = run.headline?.find((one) => fields.includes(one)) ?? fields[0] ?? '';
      this.filterRow.replaceChildren(
        label('field', select('field', fields.map((field, k) => [field, titles[k]]), headline)),
        ...Object.entries(CHOICES).map(([name, values]) => label(name, select(name, values.map((value) => [value, tr(`filter.${name}.${value}`)]), values[0]))),
        label('weight', createElement<HTMLInputElement>(w, 'input', { attrs: { name: 'weight', type: 'range', min: '0', max: '0.98', step: '0.02', value: before.get('weight') ?? '0.9' } })),
      );
    }

    @eventClickDelegateLight('.tabs button')
    @emitCustomEvent('tab')
    onTab(@matchedElement button: HTMLElement) {
      this.open(button.dataset.tab!);
      return this.tab;
    }

    @eventKeydown('.tabs')
    onKey(event: KeyboardEvent) {
      const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!by) return;
      event.preventDefault();
      const all = [...this.tabs.querySelectorAll('button')], at = all.findIndex((one) => one.dataset.tab === this.tab);
      all[(at + by + all.length) % all.length].click();
    }

    @event('block-view', 'field')
    onField({ detail }: CustomEvent<string>) {
      this.filterRow.querySelector<HTMLSelectElement>('[name=field]')!.value = detail;
      this.draw();
    }
    @event('block-view', 'tags')
    onTags({ detail }: CustomEvent<string[]>) { this.tags = detail; this.draw(); }
    @event('block-view', 'pair')
    onPair({ detail }: CustomEvent<[string, string]>) { this.pair = detail; this.draw(); }
  }

  return tagName;
};
