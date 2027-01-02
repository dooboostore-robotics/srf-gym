import type { Rows, RunData } from '../utils/api.ts';

/** 그래프 하나. rows(): 같은 것을 표로 (표로 보기 · CSV) */
export interface Chart<Data = unknown> extends HTMLElement { show(data: Data): void; rows?(): Rows }

/** 화면의 조각 하나. 무엇을 그릴지는 views/ 의 함수가 정하고, 그리기는 as 의 요소가 한다 */
export interface Block {
  id: string;       // 같은 id 면 다시 만들지 않고 값만 바꾼다
  as: string;       // 요소의 이름
  data: unknown;
  title?: string;   // 있으면 카드에 담는다
  question?: string;
  guide?: string;   // lang 의 "guide.<이름>.what · read · good · bad · next · how"
  about?: string;   // 그 기록의 뜻
  wide?: boolean;
}
export interface Part { id: string; title?: string; note?: string; blocks: Block[] }

/** 지금 보고 있는 것 */
export interface Looking {
  run: RunData;
  runs: RunData[];           // 켠 run 모두 (run 도 그 안에)
  slotOf(name: string): number;
  field: string;             // 견주는 실력 ("passed")
  against: 'before' | 'first' | 'best';
  recent: number;            // 마지막 몇 번만 (0 = 처음부터)
  weight: number;            // 부드럽게 하는 정도
  bySteps: boolean;          // 가로축: 몇 번째 / 해 본 걸음
  tags: string[];            // '모든 기록' 에서 고른 것
  pair: [string, string];    // 관계를 볼 둘
}
export type View = (now: Looking) => Part[];
