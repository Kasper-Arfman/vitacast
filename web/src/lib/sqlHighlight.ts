// Minimal SQL syntax highlighting: SQL text -> HTML with <span class="sql-…"> per token.

import { esc } from "./barchart";

const KEYWORDS = new Set([
  "select", "from", "where", "group", "by", "order", "having", "limit", "offset", "as", "and", "or",
  "not", "in", "is", "null", "like", "between", "case", "when", "then", "else", "end", "distinct",
  "pivot", "unpivot", "on", "using", "join", "left", "right", "inner", "outer", "full", "cross",
  "union", "all", "with", "asc", "desc", "true", "false", "filter", "over", "partition",
]);

// strings | quoted identifiers | comments | numbers | words | :: cast | anything else
const TOKEN = /('(?:[^']|'')*'?)|("(?:[^"]|"")*"?)|(--[^\n]*)|(\b\d+(?:\.\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)|(::)|([\s\S])/g;

export function highlightSql(sql: string): string {
  let out = "";
  for (const m of sql.matchAll(TOKEN)) {
    const [tok, str, ident, comment, num, word, cast] = m;
    const span = (cls: string) => `<span class="sql-${cls}">${esc(tok)}</span>`;
    if (str) out += span("string");
    else if (ident) out += esc(tok);
    else if (comment) out += span("comment");
    else if (num) out += span("number");
    else if (word) {
      const lower = word.toLowerCase();
      const after = sql.slice((m.index ?? 0) + word.length);
      if (KEYWORDS.has(lower)) out += span("keyword");
      else if (/^\s*\(/.test(after)) out += span("function");
      else if (sql.slice(0, m.index).endsWith("::")) out += span("type");
      else out += esc(tok);
    } else if (cast) out += span("operator");
    else out += esc(tok);
  }
  // A trailing newline needs a character after it to take up space in the <pre>.
  return out + (sql.endsWith("\n") ? " " : "");
}
