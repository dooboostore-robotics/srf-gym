// 그래프마다 같은 것: 눈금 · 축 · SVG · 말풍선
import { holding, text } from '../components/shared.ts';
import { ticks } from './ticks.ts';

export const svg = (tag: string, attributes: Record<string, string | number | undefined> = {}, ...children: (Node | string)[]) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) if (value !== undefined) node.setAttribute(name, String(value));
  node.append(...children);
  return node;
};

export interface Scale { at(value: number): number; ticks: number[] }
export function scale(low: number, high: number, from: number, to: number, { log = false, count = 4 } = {}): Scale {
  if (log) {
    const [a, b] = [Math.log10(low), Math.log10(high)], powers = Array.from({ length: Math.floor(b) - Math.ceil(a) + 1 }, (_, k) => 10 ** (Math.ceil(a) + k));
    return { at: (v) => from + (Math.log10(Math.max(v, low)) - a) / (b - a || 1) * (to - from), ticks: powers.length > 1 ? powers : ticks(low, high, count).filter((v) => v > 0) };
  }
  return { at: (v) => from + (v - low) / (high - low || 1) * (to - from), ticks: ticks(low, high, count) };
}
/** 값들을 담는 범위. 눈금 하나만큼 숨통을 둔다 */
export function around(values: number[], { zero = false, log = false } = {}): [number, number] {
  let low = Math.min(...values), high = Math.max(...values);
  if (log) return [low / 1.2, high * 1.2];
  if (zero) [low, high] = [Math.min(low, 0), Math.max(high, 0)];
  if (high - low < 1e-12) { const room = Math.abs(high) * 0.1 || 1; return [low - room, high + room]; }
  const room = (high - low) * 0.06;
  return [zero && low === 0 ? 0 : low - room, zero && high === 0 ? 0 : high + room];
}

export const widthOf = (labels: string[]) => Math.max(...labels.map((label) => [...label].reduce((sum, sign) => sum + (sign.charCodeAt(0) > 0x1100 ? 12 : 6.6), 0)), 0);
export const path = (points: [number, number][]) => points.map(([x, y], k) => `${k ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join('');

/** 가로 눈금선과 그 값 */
export const grid = (y: Scale, left: number, right: number, label: (v: number) => string) => y.ticks.flatMap((v) => [
  svg('line', { class: 'grid', x1: left, x2: right, y1: y.at(v), y2: y.at(v) }), svg('text', { x: left - 8, y: y.at(v) + 4, 'text-anchor': 'end' }, label(v)),
]);
/** 세로축의 값들 (밑에) */
export const foot = (x: Scale, top: number, label: (v: number) => string, right: number) => x.ticks.filter((v) => x.at(v) <= right + 1).map((v) => svg('text', { x: x.at(v), y: top, 'text-anchor': 'middle' }, label(v)));
/** 넘으면 안 되는 값처럼 늘 그 자리에 있는 선 */
export const reference = (name: string, x1: number, y1: number, x2: number, y2: number) => [
  svg('line', { class: 'ref', x1, y1, x2, y2 }), x1 === x2 ? svg('text', { class: 'ref-name', x: x1 + 5, y: y1 + 11 }, name) : svg('text', { class: 'ref-name', x: x2, y: y2 - 5, 'text-anchor': 'end' }, name),
];

export const inked = (w: Window, color: string) => { const key = w.document.createElement('i'); key.style.background = color; return key; };
/** 값이 앞, 이름이 뒤 */
export const tipRow = (w: Window, color: string, value: string, name: string) => holding(w, 'div', '', inked(w, color), text(w, 'b', value), name);
/** 가리킨 곳 옆에. 오른쪽이 모자라면 왼쪽으로 */
export function tell(tip: HTMLElement, x: number, y: number, width: number, ...inside: Node[]) {
  tip.replaceChildren(...inside);
  tip.hidden = false;
  tip.style.top = `${y}px`;
  tip.style.left = x < width / 2 ? `${x + 14}px` : 'auto';
  tip.style.right = x < width / 2 ? 'auto' : `${width - x + 14}px`;
}
