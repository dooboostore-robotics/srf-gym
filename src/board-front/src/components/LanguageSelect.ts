// <language-select>: 화면의 말. configs/lang 의 파일 하나가 말 하나다
import { elementDefine, eventChangeDelegateLight, onConnectedBodyLight, subscribeSwcAppMessageBehaviorConnectedDone } from '@dooboostore/simple-web-component';
import { LANG_CHANGED, type LangApp } from '../utils/language.ts';
import { language, languages } from '../utils/i18n.ts';

export default (w: Window & typeof globalThis) => {
  const tagName = 'language-select';
  if (w.customElements.get(tagName)) return tagName;

  @elementDefine(tagName, { window: w })
  class LanguageSelect extends w.HTMLElement {
    @onConnectedBodyLight
    render() { return `<select aria-label="Language">${languages.map((code) => `<option value="${code}">${new Intl.DisplayNames([code], { type: 'language' }).of(code)}</option>`).join('')}</select>`; }

    @subscribeSwcAppMessageBehaviorConnectedDone(LANG_CHANGED)
    renderLang() { this.querySelector('select')!.value = language; }

    @eventChangeDelegateLight('select')
    onChoice(e: Event) { (w.document.body as unknown as LangApp).changeLang((e.target as HTMLSelectElement).value); }
  }

  return tagName;
};
