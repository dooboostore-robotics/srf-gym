import { elementDefine, SwcAppMixin, type SwcAppInterface } from '@dooboostore/simple-web-component';
import { setLanguage, type Lang } from '../../board-front/src/utils/i18n.ts';
import { firstLanguage, LANG_CHANGED, rememberLanguage, type LangApp } from '../../board-front/src/utils/language.ts';

export const reportAppBodyTagName = 'swc-app-report-body';

export interface ReportAppBody extends SwcAppInterface, LangApp {}

export const defineReportAppBody = async (w: Window) => {
  const existing = w.customElements.get(reportAppBodyTagName);
  if (existing) return existing;

  @elementDefine(reportAppBodyTagName, { window: w, extends: 'body' })
  class ReportAppBodyImpl extends SwcAppMixin(w.HTMLBodyElement) implements ReportAppBody {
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

  return w.customElements.whenDefined(reportAppBodyTagName);
};

export default defineReportAppBody;
