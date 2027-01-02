// <run-hero>: 한 문장으로 지금 어떤지, 가장 중요한 수 하나, 어디까지 왔나
import { elementDefine, onConnectedAfter, onConnectedBodyLight, replaceChildren } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Verdict } from '../utils/stats.ts';
import { verdictChip } from './ScoreCards.ts';
import { holding, text } from './shared.ts';

export interface HeroData { name: string; value: string; range: string; verdict?: Verdict; said: string; advice: string; done: number; progress: string; facts: [value: string, name: string][] }

export default (w: Window & typeof globalThis) => {
  const tagName = 'run-hero';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RunHero extends w.HTMLElement implements Chart<HeroData> {
    private data?: HeroData;

    @onConnectedBodyLight
    render() { return '<div class="hero"></div>'; }

    show(data: HeroData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    @replaceChildren('.hero')
    draw() {
      if (!this.data) return [];
      const { name, value, range, verdict, said, advice, done, progress, facts } = this.data, fill = text(w, 'i', '');
      fill.style.width = `${Math.min(done, 1) * 100}%`;
      return [
        holding(w, 'div', 'figure', text(w, 'span', name), text(w, 'strong', value), text(w, 'small', range)),
        holding(w, 'div', 'words', ...(verdict ? [verdictChip(w, verdict)] : []), text(w, 'h2', said), text(w, 'p', advice)),
        holding(w, 'div', 'way-on', text(w, 'b', progress), holding(w, 'span', 'meter', fill), holding(w, 'dl', '', ...facts.map(([fact, what]) => holding(w, 'div', '', text(w, 'dt', what), text(w, 'dd', fact))))),
      ];
    }
  }

  return tagName;
};
