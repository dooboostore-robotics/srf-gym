/**
 * Global types of the pages
 */
declare global {
  interface Window {
    HTMLElement: typeof HTMLElement;
    HTMLBodyElement: typeof HTMLBodyElement;
  }
}

export {};
