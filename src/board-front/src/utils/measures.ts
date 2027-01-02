import type { Detail } from './api.ts';
import { maybe, tr } from './i18n.ts';

/** 기록 하나를 읽는 사람에게 하는 말 (srf_gym/report.py 의 Measure 와 lang 의 글) */
export interface Measure { tag: string; title: string; about: string; better: number; unit: string; limit: number | null }

export const measureOf = (run: Detail | undefined, tag: string): Measure => {
  const [better, unit, limit] = run?.measures?.[tag] ?? [0, '', null];
  return { tag, title: tr(tag), about: maybe(`${tag}.about`), better, unit: unit === '%' ? '%' : maybe(`unit/${unit}`) || (run?.lang?.en?.[`unit/${unit}`] === '' ? '' : unit), limit };
};
export const plain = (title: string, unit = '', better = 0): Measure => ({ tag: title, title, about: '', better, unit, limit: null });

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });
export const number = (v: number) => {
  const size = Math.abs(v);
  return size >= 10000 ? compact.format(v) : size >= 1000 ? Math.round(v).toLocaleString('en') : size === 0 ? '0' : size < 1e-3 ? v.toExponential(0).replace('e-', 'e−') : String(Number(v.toPrecision(3)));
};
export const show = (v: number, { unit }: Measure) => (unit === '%' ? `${Number((v * 100).toFixed(Math.abs(v) < 0.1 && v !== 0 ? 1 : 0))}%` : `${number(v)} ${unit}`.trim());
/** 차이: 백분율은 퍼센트 포인트. 자릿수는 옆에 놓인 값 (beside) 만큼만 */
export const showChange = (v: number, measure: Measure, beside: number) => {
  const percent = measure.unit === '%', size = Math.abs(beside) || Math.abs(v) || 1;
  const said = percent ? Math.abs(v * 100).toFixed(0) : Math.abs(v).toFixed(Math.min(Math.max(2 - Math.floor(Math.log10(size)), 0), 6));
  return `${Number(said) === 0 ? '±' : v > 0 ? '+' : '−'}${Number(said)}${percent ? '%p' : ` ${measure.unit}`}`.trim();
};
export const way = ({ better }: Measure) => tr(better > 0 ? 'board.way.up' : better < 0 ? 'board.way.down' : 'board.way.none');

/** run 폴더의 이름 (<과제>/<연월일-시분초>_<이름>) → 이름과 때 */
export const named = (run: string): [title: string, when: string] => {
  const found = run.match(/^(?:(.*)\/)?(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)\d\d(?:_(.*))?$/);
  return found ? [[found[1], found[7] || tr('board.unnamed')].filter(Boolean).join(' / '), tr('board.date', Number(found[3]), Number(found[4]), `${found[5]}:${found[6]}`)] : [run, ''];
};
/** 초 → 2시간 5분 */
export const lasting = (seconds: number) => {
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? tr('board.minutes', minutes) : tr('board.hours', Math.floor(minutes / 60), minutes % 60);
};
