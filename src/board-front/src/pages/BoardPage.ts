// <board-page>: 왼쪽은 run 들, 오른쪽은 고른 run (<run-view>). 배우는 동안 4 초마다 새로 적힌 것만 이어 읽는다
import { elementDefine, event, onConnectedAfter, onConnectedBodyLight, query, setInterval, subscribeSwcAppMessageBehaviorConnectedDone } from '@dooboostore/simple-web-component';
import type { BoardAppBody } from '../BoardAppBody.ts';
import { progressOf, SLOTS, type RunList } from '../components/RunList.ts';
import type { RunView } from '../components/RunView.ts';
import { get, link, type Detail, type Frame, type Run, type RunData, type Series } from '../utils/api.ts';
import { tr } from '../utils/i18n.ts';
import { LANG_CHANGED } from '../utils/language.ts';
import { named } from '../utils/measures.ts';

type Found = Detail & { pictures: string[]; videos: string[] };

export default (w: Window & typeof globalThis) => {
  const tagName = 'board-page';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class BoardPage extends w.HTMLElement {
    private runs: Run[] = [];
    private chosen = '';
    private where = '';
    private trouble = '';
    private read = new Map<string, { at: number; series: Series; detail?: Found; seen: number }>();
    private slots = new Map<string, number>();  // 켠 run → 색
    private busy?: Promise<void>;
    @query('run-list') private list!: RunList;
    @query('run-view') private view!: RunView;
    @query('.title') private heading!: HTMLElement;
    @query('.place') private place!: HTMLElement;
    @query('.state') private state!: HTMLElement;
    @query('.empty') private empty!: HTMLElement;

    private get router() { return (w.document.body as unknown as BoardAppBody).router!; }

    @onConnectedBodyLight
    render() {
      return `
        <header><div><h1 class="title"></h1><p class="place"></p></div><span class="state" role="status"></span><language-select></language-select></header>
        <div class="layout"><aside><run-list></run-list></aside><main><p class="empty"></p><run-view hidden></run-view></main></div>`;
    }

    @onConnectedAfter
    start() {
      const asked = this.router.getSearchParams();
      this.chosen = asked.get('run') ?? '';
      this.view.open(asked.get('tab') ?? '');
      void this.tick();
    }

    @setInterval(4000)
    tick() {
      if (w.document.hidden) return undefined;
      return (this.busy ??= this.refresh().then(() => { this.trouble = ''; }, (error: Error) => { this.trouble = error.message; }).finally(() => { this.busy = undefined; this.draw(); }));
    }

    @event('run-list', 'choose')
    async onChoose({ detail: { name } }: CustomEvent<{ name: string }>) {
      this.chosen = name;
      this.overlay(name, true);
      this.router.replaceUpsertSearchParam({ run: [name] });
      await this.again();
    }
    @event('run-list', 'overlay')
    async onOverlay({ detail: { name, on } }: CustomEvent<{ name: string; on: boolean }>) {
      this.overlay(name, on || name === this.chosen);  // 고른 run 은 끄지 못한다
      await this.again();
    }
    /** 전체 선택은 새것부터 색이 남는 만큼 */
    @event('run-list', 'all')
    async onAll({ detail: on }: CustomEvent<boolean>) {
      for (const { name } of this.runs) this.overlay(name, on || name === this.chosen);
      await this.again();
    }
    @event('run-view', 'tab')
    onTab({ detail }: CustomEvent<string>) { this.router.replaceUpsertSearchParam({ tab: [detail] }); }

    /** 누른 것은 곧바로: 읽던 것이 끝나면 한 번 더 */
    private async again() {
      await this.busy;
      await this.tick();
    }
    private overlay(name: string, on: boolean) {
      if (!on) { this.slots.delete(name); return; }
      const taken = new Set(this.slots.values()), free = [...Array(SLOTS).keys()].find((slot) => !taken.has(slot));
      if (free !== undefined && !this.slots.has(name)) this.slots.set(name, free);
    }

    private async refresh() {
      const { task, folder, runs } = await get<{ task: string; folder: string; runs: Run[] }>('/api/runs');
      [this.runs, this.where] = [runs, `${task} / ${folder}`];
      if (!runs.length) return;
      if (!runs.some(({ name }) => name === this.chosen)) this.chosen = (runs.find(({ state }) => state === 'learning') ?? runs[0]).name;
      this.overlay(this.chosen, true);
      await Promise.all([...this.slots.keys()].map((name) => this.follow(name)));
    }

    /** 새로 적힌 줄만 이어 읽는다. 채점 · 그림은 새 줄이 있을 때만 다시 묻는다 */
    private async follow(name: string) {
      const run = this.runs.find((one) => one.name === name);
      if (!run) { this.slots.delete(name); return; }
      let known = this.read.get(name);
      if (!known || run.size! < known.at) this.read.set(name, known = { at: 0, series: {}, seen: -1 });
      if (run.size! > known.at) {
        const more = await get<{ at: number; series: Series }>('/api/log', { run: name, after: known.at });
        known.at = more.at;
        for (const [tag, points] of Object.entries(more.series)) (known.series[tag] ??= []).push(...points);
      }
      if (known.seen !== run.changed) { known.detail = await get<Found>('/api/run', { run: name }); known.seen = run.changed!; }
    }

    private data(name: string): RunData {
      const run = this.runs.find((one) => one.name === name)!, { series, detail } = this.read.get(name)!;
      const frames = (kind: 'pictures' | 'videos') => detail![kind].map((file): Frame => { const [iteration, seconds] = file.split('.')[0].split('_').map(Number); return { iteration, seconds, address: link(`/${kind}`, { run: name, name: file }) }; });
      return { ...run, ...detail!, series, pictures: frames('pictures'), videos: frames('videos') };
    }

    @subscribeSwcAppMessageBehaviorConnectedDone(LANG_CHANGED)
    draw() {
      if (!this.firstElementChild) return;
      const run = this.runs.find(({ name }) => name === this.chosen), ready = run && this.read.get(run.name)?.detail;
      w.document.title = tr('board.title');
      this.heading.textContent = run ? named(run.name)[0] : tr('board.title');
      this.place.textContent = [this.where, run && named(run.name)[1]].filter(Boolean).join(' · ');
      this.state.textContent = this.trouble ? tr('board.trouble', this.trouble) : run ? progressOf(run) : '';
      this.state.className = `state ${this.trouble ? 'bad' : run?.state ?? ''}`;
      this.list.show(this.runs, this.slots, this.chosen);
      this.empty.textContent = tr(this.runs.length || !this.where ? 'board.reading' : 'board.no_run');
      this.empty.hidden = !!ready;
      this.view.hidden = !ready;
      if (ready) this.view.show(this.data(run.name), [...this.slots.keys()].filter((name) => this.read.get(name)?.detail).map((name) => this.data(name)), (name) => this.slots.get(name) ?? 0);
    }
  }

  return tagName;
};
