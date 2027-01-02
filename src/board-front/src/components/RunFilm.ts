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

    private get frame() { return this.data!.frames[Number(this.slide.value)]; }

    @onConnectedBodyLight
    render() { return '<div class="screen"></div><div class="row"><input type="range" min="0"><span class="note when"></span></div>'; }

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
      void this.load();
    }

    @eventInput('input')
    say() {
      const { iteration, seconds } = this.frame;
      this.when.textContent = `${tr('board.at', iteration)} · ${tr('board.after', lasting(seconds))}`;
      if (!this.data!.films) void this.load();
    }

    /** 영상은 막대를 놓을 때 읽는다. 통째로 받아야 아무 데나 돌려 볼 수 있다 (보드는 부분만 주지 않는다) */
    @eventChange('input')
    async load() {
      const { address } = this.frame;
      if (address === this.shown) return;
      this.shown = address;
      if (!this.data!.films) {
        const picture = this.screen.querySelector('img') ?? this.screen.appendChild(createElement<HTMLImageElement>(w, 'img'));
        picture.src = address;
        picture.alt = tr('guide.pictures.ask');
        return;
      }
      const film = await (await fetch(address)).blob();
      if (address !== this.shown) return;  // 받는 사이에 다른 것을 골랐다
      const movie = this.screen.querySelector('video') ?? this.screen.appendChild(createElement<HTMLVideoElement>(w, 'video', { attrs: { controls: '', playsinline: '', loop: '' }, property: { muted: true } })), before = movie.src;
      movie.src = URL.createObjectURL(film);
      movie.currentTime = 0.1;  // 틀기 전에도 첫 장면이 보이게
      if (before) URL.revokeObjectURL(before);
    }
  }

  return tagName;
};
