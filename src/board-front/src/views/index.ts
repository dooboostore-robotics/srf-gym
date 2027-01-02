import type { View } from '../types/blocks.ts';
import { compare } from './compare.ts';
import { health } from './health.ts';
import { learning } from './learning.ts';
import { overview } from './overview.ts';
import { records } from './records.ts';
import { skill } from './skill.ts';

/** 탭의 이름 (lang 의 "tab.<이름>") → 그 화면 */
export const views: Record<string, View> = { overview, skill, learning, health, compare, records };
/** 고르개 가운데 그 탭에서 쓰는 것만 보인다 */
export const filters: Record<string, string[]> = { overview: ['field', 'against'], skill: ['field', 'against', 'axis'], learning: ['recent', 'weight', 'axis'], health: ['recent', 'weight', 'axis'], compare: ['field', 'recent', 'weight', 'axis'], records: ['recent', 'weight', 'axis'] };
