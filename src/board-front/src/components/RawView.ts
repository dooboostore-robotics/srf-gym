// <raw-view>: 과제의 파이썬이 그린 그림 (SVG) 이나 설정의 글 그대로
import { elementDefine, onConnectedAfter, onConnectedBodyLight, query } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import { holding, text } from './shared.ts';

export interface RawData { html?: string; text?: string; title?: string }

export default (w: Window & typeof globalThis) => {
  const tagName = 'raw-view';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RawView extends w.HTMLElement implements Chart<RawData> {
    private data?: RawData;
    private said = '';
    @query('.raw') private raw!: HTMLElement;

    @onConnectedBodyLight
    render() { return '<div class="raw"></div>'; }

    show(data: RawData) {
      this.data = data;
      if (this.firstElementChild) this.draw();
    }

    @onConnectedAfter
    draw() {
      const said = JSON.stringify(this.data);
      if (!this.data || said === this.said) return;
      this.said = said;
      if (this.data.html) this.raw.innerHTML = this.data.html;
      else this.raw.replaceChildren(holding(w, 'details', 'guide', text(w, 'summary', this.data.title ?? ''), text(w, 'pre', this.data.text ?? '')));
    }
  }

  return tagName;
};
