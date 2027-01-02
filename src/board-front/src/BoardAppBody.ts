import { elementDefine, SwcAppMixin, type SwcAppInterface } from '@dooboostore/simple-web-component';
import { setLanguage, type Lang } from './utils/i18n.ts';
import { firstLanguage, LANG_CHANGED, rememberLanguage, type LangApp } from './utils/language.ts';

export const boardAppBodyTagName = 'swc-app-board-body';

export interface BoardAppBody extends SwcAppInterface, LangApp {}

export const defineBoardAppBody = async (w: Window) => {
  const existing = w.customElements.get(boardAppBodyTagName);
  if (existing) return existing;

  @elementDefine(boardAppBodyTagName, { window: w, extends: 'body' })
  class BoardAppBodyImpl extends SwcAppMixin(w.HTMLBodyElement) implements BoardAppBody {
    override onConnected(): void {}
    override onDisconnected(): void {}
    override onSwcAppConnected(): void {}

    /** index.ts 가 길잡이 (router) 가 생긴 뒤, 어떤 화면보다 먼저 부른다 */
    chooseLanguage(): void { this.applyLang(firstLanguage(this.router!.getSearchParams().get('lang'), w.navigator.language)); }

    changeLang(lang: Lang): void {
      rememberLanguage(lang);
      this.router!.replaceUpsertSearchParam({ lang: [lang] });
      this.applyLang(lang);
    }

    private applyLang(lang: Lang): void {
      setLanguage(lang);
      w.document.documentElement.lang = lang;
      this.publishMessage({ type: LANG_CHANGED, data: lang });
    }
  }

  return w.customElements.whenDefined(boardAppBodyTagName);
};

export default defineBoardAppBody;
