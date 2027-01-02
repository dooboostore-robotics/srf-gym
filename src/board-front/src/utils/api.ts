// srf_gym/board.py 와 report.py 가 주는 것
export type Cell = number | string | [title: string, meaning: string];
export type Rows = Cell[][];
export type Point = [x: number, value: number];
export type Series = Record<string, Point[]>;

/** 채점 하나. 값은 세상 하나하나의 것 */
export interface Score { iteration: number | null; baseline: string | null; groups: Record<string, number[]>; values: Record<string, number[]> }
/** changed: 기록이나 채점이 마지막으로 바뀐 때 · wanted: 몇 번까지 · worlds: 동시에 배우는 세상 · steps: 한 번에 해 보는 걸음 */
export interface Run { name: string; task?: string; last: number; wanted: number | null; worlds: number | null; steps: number | null; state?: 'learning' | 'done' | 'stopped'; size?: number; changed?: number }
export interface Detail {
  main?: string[]; headline?: string[];
  measures?: Record<string, [better: number, unit: string, limit: number | null]>;
  lang?: Record<string, Record<string, string>>;
  scores: Score[]; figures: [title: string, html: string][]; settings: Record<string, string>;
}
export interface Frame { iteration: number; seconds: number; address: string }
/** run 하나의 모든 것 */
export interface RunData extends Run, Detail { series: Series; pictures: Frame[]; videos: Frame[] }

export const link = (path: string, query: Record<string, string | number> = {}) => `${path}?${new URLSearchParams(Object.entries(query).map(([k, v]) => [k, String(v)]))}`;
export async function get<T>(path: string, query: Record<string, string | number> = {}): Promise<T> {
  const response = await fetch(link(path, query));
  if (!response.ok) throw new Error(`${path} ${response.status}`);
  return response.json();
}
