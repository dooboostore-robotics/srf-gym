// node --test tests/web/*.mjs  (node 22.18 부터, 그 앞은 --experimental-strip-types)
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { estimate, moved, profile, quantile, smoothed, verdict } from '../../src/board-front/src/utils/stats.ts';
import { ticks } from '../../src/board-front/src/utils/ticks.ts';
import { differing } from '../../src/board-front/src/utils/settings.ts';

const close = (a, b, by = 1e-3) => assert.ok(Math.abs(a - b) < by, `${a} ≠ ${b}`);
const firsts = (n, share) => Array.from({ length: n }, (_, k) => Number(k < share));

test('95% 구간: 됐다 / 안 됐다 는 Wilson', () => {
  const none = estimate(firsts(13, 0)), half = estimate(firsts(100, 50));
  assert.equal(none.low, 0); close(none.high, 0.2281);  // 알려진 값: 13 판에 0 번
  close(half.low, 0.4038); close(half.high, 0.5962);
  const way = estimate([1, 2, 3, 4]);
  close(way.mean, 2.5); close(way.high - way.mean, 1.96 * 1.29099 / 2);
});

test('같은 세상끼리 견준다', () => {
  assert.equal(verdict(firsts(100, 60), firsts(100, 20), 1), 'better');
  assert.equal(verdict(firsts(100, 60), firsts(100, 20), -1), 'worse');
  assert.equal(verdict(firsts(100, 60), firsts(100, 20), 0), 'more');
  assert.equal(verdict(firsts(100, 21), firsts(100, 20), 1), 'same');
  assert.equal(verdict([1, 1], [1, 1], 1), 'same');
  const wobble = Array.from({ length: 100 }, (_, k) => (k % 2 ? 1 : -1) + 0.1);
  assert.equal(verdict(wobble, wobble.map(() => 0), 1), 'same');  // 평균은 올랐지만 우연으로 날 만하다
  assert.deepEqual(moved([1, 2, 3], [2, 2, 1], 1), [1, 1]);
  assert.deepEqual(moved([1, 2, 3], [2, 2, 2], -1), [1, 1]);
});

test('퍼진 모양과 부드럽게', () => {
  assert.deepEqual(profile([1, 2, 3, 4], 0, 4, 2), [[0, 1], [2, 0.75], [4, 0.25]]);
  assert.equal(quantile([4, 1, 3, 2], 0.5), 2.5);
  const flat = smoothed([[0, 5], [1, 5], [2, 5]], 0.9);  // 처음 치우침이 없다
  for (const [, y] of flat) close(y, 5);
});

test('눈금과 다른 설정', () => {
  assert.deepEqual(ticks(0, 10), [0, 2.5, 5, 7.5, 10]);
  assert.deepEqual(ticks(-0.3, 0.3, 3), [-0.2, 0, 0.2]);
  assert.deepEqual(differing([{ env: 'a: 1\nb:\n  c: 2\n' }, { env: 'a: 1\nb:\n  c: 3\n' }]), [['env.b.c', '2', '3']]);
});
