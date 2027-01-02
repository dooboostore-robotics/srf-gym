// <run-list>: run 마다 한 칸. Says 'overlay' { name, on } (네모), 'all' (전체 선택 true · 해제 false) and 'choose' { name } (이름).
import { createElement, elementDefine, emitCustomEvent, eventChangeDelegateLight, eventClickDelegateLight, matchedElement, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Run } from '../utils/api.ts';
import { language, tr } from '../utils/i18n.ts';
import { named } from '../utils/measures.ts';
import { colorOf, holding, text } from './shared.ts';

export interface RunList extends HTMLElement { show(runs: Run[], slots: ReadonlyMap<string, number>, chosen: string): void }

export const SLOTS = 8;  // 눈으로 가려지는 색의 수: 이만큼까지 겹쳐 그린다

export const progressOf = ({ state, last, wanted }: Run) => `${tr(`state.${state}`)} · ${wanted ? tr('board.progress', last, wanted) : tr('board.at', last)}`;

export default (w: Window & typeof globalThis) => {
  const tagName = 'run-list';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RunListImpl extends w.HTMLElement implements RunList {
    private said = '';
    private seen: [runs: Run[], slots: ReadonlyMap<string, number>, chosen: string] = [[], new Map(), ''];

    @onConnectedBodyLight
    render() { return '<p></p><div class="all"><button type="button" value="on"></button><button type="button" value="off"></button><small></small></div><div class="runs"></div>'; }

    show(...seen: [Run[], ReadonlyMap<string, number>, string]) {
      this.seen = seen;
      if (this.firstElementChild) this.again();
    }

    /** 바뀐 것이 있을 때만 다시 그린다: 누르고 있는 것 · 글쇠로 간 자리가 없어지지 않게 */
    @onConnectedAfter
    again() {
      const [runs, slots, chosen] = this.seen;
      const said = JSON.stringify([runs.map(({ size, ...run }) => run), [...slots], chosen, language]);
      if (said === this.said) return;
      this.said = said;
      this.querySelector('p')!.textContent = tr('board.runs_help');
      const [on, off] = this.querySelectorAll<HTMLButtonElement>('.all button'), most = Math.min(runs.length, SLOTS);
      [on.textContent, off.textContent] = [tr('board.all'), tr('board.none')];
      [on.disabled, off.disabled] = [slots.size >= most, slots.size <= 1];
      this.querySelector('.all small')!.textContent = runs.length > SLOTS ? tr('board.ticked_most', slots.size, SLOTS) : tr('board.ticked', slots.size, runs.length);
      const at = w.document.activeElement as HTMLElement | null, name = this.contains(at) ? at!.dataset.run : undefined, kind = at?.tagName.toLowerCase();
      this.draw(runs, slots, chosen);
      if (name) this.querySelector<HTMLElement>(`${kind}[data-run="${CSS.escape(name)}"]`)?.focus();
    }

    @replaceChildren('.runs')
    private draw(runs: Run[], slots: ReadonlyMap<string, number>, chosen: string) {
      return runs.map((run) => {
        const [title, when] = named(run.name), slot = slots.get(run.name);
        const box = createElement<HTMLInputElement>(w, 'input', { attrs: { 'data-run': run.name, 'aria-label': tr('board.overlay', `${title} ${when}`) }, property: { type: 'checkbox', checked: slot !== undefined, disabled: slot === undefined && slots.size >= SLOTS } });
        const button = holding(w, 'button', '', text(w, 'b', title), text(w, 'small', when), text(w, 'small', progressOf(run), run.state === 'learning' ? 'live' : ''));
        button.type = 'button';
        button.dataset.run = run.name;
        if (run.wanted) {
          const done = createElement<HTMLElement>(w, 'i');
          done.style.width = `${Math.min(100, (run.last + 1) / run.wanted * 100)}%`;
          button.append(holding(w, 'span', 'bar', done));
        }
        const card = holding(w, 'div', run.name === chosen ? 'run now' : 'run', box, button);
        if (slot !== undefined) card.style.setProperty('--mine', colorOf(slot));
        return card;
      });
    }

    @eventChangeDelegateLight('input')
    @emitCustomEvent('overlay')
    onBox(@matchedElement box: HTMLInputElement) { return { name: box.dataset.run!, on: box.checked }; }

    /** 해제해도 보고 있는 run 은 남는다 */
    @eventClickDelegateLight('.all button')
    @emitCustomEvent('all')
    onAll(@matchedElement button: HTMLButtonElement) { return button.value === 'on'; }

    @eventClickDelegateLight('.runs button')
    @emitCustomEvent('choose')
    onName(@matchedElement button: HTMLElement) { return { name: button.dataset.run! }; }
  }

  return tagName;
};
