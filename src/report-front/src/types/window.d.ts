import type { Report } from './report.ts';

/**
 * Global types of the page
 */
declare global {
  interface Window {
    HTMLElement: typeof HTMLElement;
    HTMLBodyElement: typeof HTMLBodyElement;
    /** 잰 것 모두. srf_gym/report.py 가 run 마다 넣는다 */
    REPORT: Report;
  }
}

export {};
