import type { Point, Rows, RunData } from '../../../board-front/src/utils/api.ts';

/** srf_gym/report.py 의 section() 이 만드는 것. 있는 것만 온다 */
export interface Section {
  title: string;
  note?: string;
  rows?: Rows;
  curves?: [name: string, points: Point[]][];
  pictures?: [caption: string, address: string][];
  drawing?: string;  // 과제의 파이썬이 그린 SVG
  text?: string;
  folded?: boolean;
}
/** window.REPORT. run: 강화학습 run 하나 (보드와 같은 화면) · tiles · sections: 그 밖의 보고서 (검출기) */
type Shot = [iteration: number, seconds: number, address: string];

export interface Report { title: string; tiles: [string, string][]; sections: Section[]; run?: Omit<RunData, 'pictures' | 'videos'> & { pictures: Shot[]; videos?: Shot[] } }
