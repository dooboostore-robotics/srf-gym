import { StorageUtils } from '@dooboostore/core-web';

/** what this browser keeps. One that keeps nothing: the defaults, every time */
export const kept = (key: string, fallback = ''): string => { try { return StorageUtils.getLocalStorageItem(key, window) ?? fallback; } catch { return fallback; } };
export const keep = (key: string, value: string) => { try { StorageUtils.setLocalStorageItem(key, value, window); } catch { /* until the page is closed */ } };
