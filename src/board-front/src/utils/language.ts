// 어느 말로 보일지: 주소의 ?lang=, 없으면 지난번에 고른 것, 없으면 브라우저의 말, 그것도 없으면 영어
import { languages, type Lang } from './i18n.ts';
import { keep, kept } from './storage.ts';

/** 말이 바뀌면 앱이 알린다. 듣는 쪽은 @subscribeSwcAppMessageBehaviorConnectedDone(LANG_CHANGED) */
export const LANG_CHANGED = 'srf-gym:lang-changed';
const LAST = 'srf-gym.lang';

export interface LangApp { chooseLanguage(): void; changeLang(lang: Lang): void }

export const firstLanguage = (asked: string | null, browser: string): Lang => {
  const known = (name: string | null) => languages.find((lang) => lang === (name ?? '').split('-')[0].toLowerCase());
  return known(asked) ?? known(kept(LAST)) ?? known(browser) ?? 'en';
};
export const rememberLanguage = (lang: Lang) => keep(LAST, lang);
