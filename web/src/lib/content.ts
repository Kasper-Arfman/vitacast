// Page text lives in Markdown files under web/src/content/<page>/<part>.md, so it can be edited
// without touching code. A page shows one with <Md name="<page>/<part>" values={{ ... }} />.
// {{name}} in the text is replaced by values[name]; an unknown name fails the build, so a typo
// never reaches the site.
type MdModule = { compiledContent: () => string | Promise<string> };
const files = import.meta.glob<MdModule>("../content/**/*.md", { eager: true });

export type Values = Record<string, string | number>;

export async function md(name: string, values: Values = {}): Promise<string> {
  const file = `../content/${name}.md`;
  const mod = files[file];
  if (!mod) throw new Error(`content: no file web/src/content/${name}.md`);
  return (await mod.compiledContent()).replace(/\{\{(\w+)\}\}/g, (_, key: string) => {
    if (!(key in values)) throw new Error(`content/${name}.md: unknown placeholder {{${key}}}`);
    return String(values[key]);  // as given: format counts in the page (years must not get commas)
  });
}
