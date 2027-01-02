import { createElement } from '@dooboostore/simple-web-component';

/** run 이름과 기록 이름은 밖에서 온 글이다: 늘 글로 넣고 HTML 로 넣지 않는다 */
export const text = <K extends keyof HTMLElementTagNameMap>(w: Window, tag: K, textContent: string, className = '') => createElement<HTMLElementTagNameMap[K]>(w, tag, { property: { textContent, className } });
export const holding = <K extends keyof HTMLElementTagNameMap>(w: Window, tag: K, className: string, ...children: (Node | string)[]) => {
  const node = createElement<HTMLElementTagNameMap[K]>(w, tag, { property: { className } });
  node.append(...children);
  return node;
};
/** 색의 표. slot 은 run 을 켤 때 정하고 끌 때까지 그대로다 */
export const colorOf = (slot: number) => `var(--s${slot + 1})`;
