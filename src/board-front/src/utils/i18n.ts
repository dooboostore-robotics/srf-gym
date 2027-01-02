// 화면의 글: configs/lang/*.yaml 을 build.mjs 가 LANG_TABLES 로 넣는다. 코드에는 키만 있다 (srf-viz · data-studio 와 같은 모양)
// 과제의 글 (재는 것의 이름과 뜻) 은 run 이 갖고 온다: useTexts
type Table = Record<string, string>;
declare const LANG_TABLES: Record<string, Table>;
export type Lang = string;  // 파일 이름: en, ko
export const languages: Lang[] = Object.keys(LANG_TABLES);
export let language: Lang = 'en';
export const setLanguage = (to: Lang) => { language = to; };

let task: Record<string, Table> = {};
export const useTexts = (tables: Record<string, Table> | undefined) => { task = tables ?? {}; };

const find = (key: string) => task[language]?.[key] ?? LANG_TABLES[language]?.[key] ?? task.en?.[key];
/** 그 키의 글이 없으면 '' */
export const maybe = (key: string) => find(key) ?? '';
/** 지금 언어의 글, 값은 차례로 들어간다. %2$s = 둘째 값 */
export function tr(key: string, ...values: unknown[]): string {
  const own = find(key) ?? key;
  if (!values.length) return own;
  let next = 0;
  return own.replace(/%(?:(\d+)\$)?([s%])/g, (_all, index: string | undefined, kind: string) => (kind === '%' ? '%' : String(values[index ? Number(index) - 1 : next++])));
}
