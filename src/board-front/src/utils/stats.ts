// 셈. 화면을 모른다 (tests/web/test_stats.mjs 가 시험한다)
import type { Point, Score } from './api.ts';

export const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const spread = (values: number[]) => { const m = mean(values); return Math.sqrt(mean(values.map((v) => (v - m) ** 2))); };
export const quantile = (values: number[], q: number) => {
  const sorted = [...values].sort((a, b) => a - b), at = (sorted.length - 1) * q, low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (at - low);
};
export const yesNo = (values: number[]) => values.every((v) => v === 0 || v === 1);

export interface Estimate { mean: number; low: number; high: number; n: number }
/** 평균과 95% 구간. 됐다 / 안 됐다 뿐이면 Wilson 구간: 13 판에 0 번 이어도 진짜가 0 이라는 뜻은 아니다 */
export function estimate(values: number[]): Estimate {
  const n = values.length, m = mean(values), z = 1.96;
  if (yesNo(values)) {
    const middle = (m + z * z / (2 * n)) / (1 + z * z / n), half = z / (1 + z * z / n) * Math.sqrt(m * (1 - m) / n + z * z / (4 * n * n));
    return { mean: m, low: m === 0 ? 0 : middle - half, high: m === 1 ? 1 : middle + half, n };
  }
  const half = n > 1 ? z * spread(values) / Math.sqrt(n - 1) : 0;
  return { mean: m, low: m - half, high: m + half, n };
}

export type Verdict = 'better' | 'worse' | 'same' | 'more' | 'less';
/** 같은 세상끼리 견준다. 차이가 우연으로 날 만한 크기 (표준 오차의 두 배) 안이면 비슷하다고 한다 */
export function verdict(now: number[], before: number[], better: number): Verdict {
  const change = now.map((v, i) => v - before[i]), m = mean(change), error = spread(change) / Math.sqrt(change.length);
  if (m === 0 || Math.abs(m) <= 2 * error) return 'same';
  if (!better) return m > 0 ? 'more' : 'less';
  return m * better > 0 ? 'better' : 'worse';
}
/** 좋아진 세상 · 나빠진 세상의 수 */
export const moved = (now: number[], before: number[], better: number) => now.reduce((sum, v, i) => {
  const change = (v - before[i]) * (better || 1);
  return change > 0 ? [sum[0] + 1, sum[1]] : change < 0 ? [sum[0], sum[1] + 1] : sum;
}, [0, 0]);

/** 적어도 x 를 해낸 세상의 몫 (rliable 의 performance profile) */
export function profile(values: number[], low: number, high: number, steps = 60): Point[] {
  return Array.from({ length: steps + 1 }, (_, k) => low + (high - low) * k / steps).map((x) => [x, values.filter((v) => v >= x).length / values.length]);
}

/** 지수 이동 평균, 처음 치우침을 뺀 것 (TensorBoard 와 같은 셈) */
export function smoothed(points: Point[], weight: number): Point[] {
  let sum = 0, count = 0;
  return points.map(([x, y]) => {
    sum = sum * weight + (1 - weight) * y;
    count = count * weight + 1 - weight;
    return [x, sum / count];
  });
}
/** 화면의 점보다 많으면 고르게 덜어 낸다. 처음과 마지막 것은 남긴다 */
export const thinned = <T>(points: T[], most = 300): T[] => (points.length <= most ? points : Array.from({ length: most }, (_, k) => points[Math.round(k * (points.length - 1) / (most - 1))]));
export const recentOf = (points: Point[], count: number) => mean(points.slice(-count).map(([, y]) => y));

export const trained = (scores: Score[]) => scores.filter((one): one is Score & { iteration: number } => one.iteration !== null);
export const pick = (values: number[], worlds?: number[]) => (worlds ? worlds.map((i) => values[i]) : values);
