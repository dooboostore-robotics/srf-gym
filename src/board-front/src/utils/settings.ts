/** run 들의 설정 (yaml) 에서 서로 다른 줄: [이름, run 마다의 값 …] */
export function differing(settings: Record<string, string>[]): string[][] {
  const every = settings.map((texts) => {
    const out: Record<string, string> = {};
    for (const [file, text] of Object.entries(texts)) {
      const path: string[] = [];
      for (const line of text.split('\n')) {
        const found = line.match(/^( *)([\w.-]+): ?(.*)$/);
        if (!found) continue;
        path.length = found[1].length / 2;
        path.push(found[2]);
        if (found[3]) out[[file, ...path].join('.')] = found[3];
      }
    }
    return out;
  });
  return [...new Set(every.flatMap(Object.keys))].filter((key) => new Set(every.map((one) => one[key])).size > 1).map((key) => [key, ...every.map((one) => one[key] ?? '–')]);
}
