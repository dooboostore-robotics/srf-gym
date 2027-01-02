// <run-film>: 배우는 동안 찍은 것을 번호마다. 막대를 끝에 두면 새것이 나오는 대로 바뀐다 (보고 있는 영상은 그대로 둔다)
import { createElement, elementDefine, eventChange, eventInput, onConnectedAfter, onConnectedBodyLight, query } from '@dooboostore/simple-web-component';
import type { Chart } from '../types/blocks.ts';
import type { Frame } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { lasting } from '../utils/measures.ts';

export interface FilmData { run: string; films: boolean; frames: Frame[] }

export default (w: Window & typeof globalThis) => {
  const tagName = 'run-film';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class RunFilm extends w.HTMLElement implements Chart<FilmData> {
    private data?: FilmData;
    private shown = '';
    private seen = 0;
    @query('.screen') private screen!: HTMLElement;
    @query('input') private slide!: HTMLInputElement;
    @query('.when') private when!: HTMLElement;
    @query('.gone') private gone!: HTMLElement;

    private get frame() { return this.data!.frames[Number(this.slide.value)]; }

    @onConnectedBodyLight
    render() { return '<div class="screen"></div><div class="row"><input type="range" min="0"><span class="note when"></span></div><p class="note gone" role="alert" hidden></p>'; }

    show(data: FilmData) {
      const other = data.run !== this.data?.run;
      this.data = data;
      if (this.firstElementChild) this.draw(other);
    }

    @onConnectedAfter
    draw(other = true) {
      if (!this.data?.frames.length) return;
      const { films, frames } = this.data, atEnd = other || this.slide.value === this.slide.max, movie = this.screen.querySelector('video');
      this.slide.max = String(frames.length - 1);
      this.slide.setAttribute('aria-label', tr(films ? 'board.videos' : 'board.pictures'));
      const grown = frames.length !== this.seen;
      this.seen = frames.length;
      if (other || (grown && atEnd && !(movie && !movie.paused))) this.slide.value = this.slide.max;
      this.say();
      this.load();
    }

    @eventInput('input')
    say() {
      const { iteration, seconds } = this.frame;
      this.when.textContent = `${tr('board.at', iteration)} · ${tr('board.after', lasting(seconds))}`;
      if (!this.data!.films) this.load();
    }

    /** 열지 못했으면 보고서만 받은 것이다: 무엇을 더 받아야 하는지 말한다 */
    private tell(words: string) {
      this.gone.textContent = words;
      this.gone.hidden = !words;
      this.screen.hidden = !!words;
    }

    /** 영상은 막대를 놓을 때 읽는다 */
    @eventChange('input')
    load() {
      const { address } = this.frame;
      if (address === this.shown) return;
      this.shown = address;
      const told = { onerror: () => this.tell(tr('board.file_gone', this.shown)), [this.data!.films ? 'onloadeddata' : 'onload']: () => this.tell('') };
      if (!this.data!.films) {
        const picture = this.screen.querySelector('img') ?? this.screen.appendChild(createElement<HTMLImageElement>(w, 'img', { property: { alt: '', ...told } }));
        picture.src = address;
        return;
      }
      const movie = this.screen.querySelector('video') ?? this.screen.appendChild(createElement<HTMLVideoElement>(w, 'video', { property: { controls: true, playsInline: true, loop: true, muted: true, ...told } }));
      movie.src = address;
      movie.currentTime = 0.1;  // 틀기 전에도 첫 장면이 보이게
    }
  }

  return tagName;
};
