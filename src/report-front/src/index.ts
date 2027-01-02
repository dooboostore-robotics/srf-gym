import 'reflect-metadata';
import '@ungap/custom-elements';  // Safari 에는 is="" 가 없다. CDN 이 아니라 안에 넣는다: 인터넷이 없는 곳에서도 연다
import { serviceFactories } from './services/index.ts';
import { pageFactories } from './pages/index.ts';
import { componentFactories } from '../../board-front/src/components/index.ts';
import defineReportAppBody, { type ReportAppBody } from './ReportAppBody.ts';

const w = window;

const container = Symbol('container');
serviceFactories.forEach((service) => service(container));

await defineReportAppBody(w);

const appElement = w.document.body as unknown as ReportAppBody;
if (typeof appElement.connect === 'function') {
  await appElement.connect({ routeType: 'hash', container, window: w, onStartedLazyDefineComponent: [() => appElement.chooseLanguage(), ...componentFactories, ...pageFactories] });
} else {
  console.error('[Root] Failed to initialize SWC App: appElement.connect is not a function.');
}
