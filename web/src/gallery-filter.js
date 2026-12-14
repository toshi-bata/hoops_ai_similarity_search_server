// The Gallery's file-name search, as pure functions (no DOM), so the matching
// rules can be tested under Node.
//
// The search box takes many words at once -- typically a list of file names
// pasted from a spreadsheet or a report -- separated by commas, spaces or
// newlines. A part is shown when ANY word matches it:
//   - a word without '/' matches a part whose file name, or any other name
//     its content was uploaded under (item.aliases), contains it (case-
//     insensitive), or whose file_id starts with it. Byte-identical files share
//     one id, and the index lists only one of their names, so 989.stp is found
//     even when the part is listed as 1002.stp;
//   - a word with '/' (e.g. 'bearing/1021.stp') is matched against the paths
//     the uploading client recorded for the part (item.paths), as a case-
//     insensitive substring; a path ends in its file name, so that part of the
//     word is matched too. Both lists come from
//     GET .../parts?include_paths=true, which the searched gallery always uses. TMCAD
//     reuses names like 1021.stp across folders, so the folder is what tells
//     them apart. A backslash in a word counts as '/'.
// The tag filter is applied by the server first; this narrows its result.

// Split the box's text into words: trimmed, non-empty, de-duplicated without
// regard to case (the first spelling is kept, for the "not found" line).
export function parseSearchTerms(text) {
  const out = [];
  const seen = new Set();
  for (const raw of String(text == null ? '' : text).split(/[\s,]+/)) {
    const term = raw.trim();
    if (!term) continue;
    const key = term.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(term);
  }
  return out;
}

function normalizePath(value) {
  return String(value).replace(/\\/g, '/').toLowerCase();
}

// Does *term* match *part* ({ id, filename, paths })?
export function termMatchesPart(term, part) {
  if (!part || !term) return false;
  const word = normalizePath(term);
  if (word.includes('/')) {
    const paths = Array.isArray(part.paths) ? part.paths : [];
    return paths.some((p) => typeof p === 'string' && normalizePath(p).includes(word));
  }
  const name = typeof part.filename === 'string' ? part.filename.toLowerCase() : '';
  if (name && name.includes(word)) return true;
  const aliases = Array.isArray(part.aliases) ? part.aliases : [];
  if (aliases.some((a) => typeof a === 'string' && a.toLowerCase().includes(word))) return true;
  const id = typeof part.id === 'string' ? part.id.toLowerCase() : '';
  return Boolean(id) && id.startsWith(word);
}

// The parts matching any of *terms*, in their original order, and the terms
// that matched none of *parts* (in the order typed). No terms: every part.
export function filterPartsByTerms(parts, terms) {
  const list = Array.isArray(parts) ? parts : [];
  const words = Array.isArray(terms) ? terms : [];
  if (!words.length) return { items: list, missing: [] };
  const hit = new Set();
  const items = [];
  for (const part of list) {
    let matched = false;
    for (const term of words) {
      if (termMatchesPart(term, part)) {
        matched = true;
        hit.add(term);
        // Keep checking the remaining words only while some are unconfirmed,
        // so the "not found" list is exact without testing every pair.
        if (hit.size === words.length) break;
      }
    }
    if (matched) items.push(part);
  }
  return { items, missing: words.filter((t) => !hit.has(t)) };
}

// The part's other upload names for the properties pane ("Also uploaded as"):
// its aliases minus the listed file name, comma separated. '' unless the
// content was uploaded under at least two names.
export function otherUploadNames(part) {
  const aliases = part && Array.isArray(part.aliases) ? part.aliases : [];
  if (aliases.length < 2) return '';
  return aliases.filter((a) => a !== part.filename).join(', ');
}

// The short "not found" note beside the count: at most *max* words, then how
// many more. '' when every word matched.
export function missingTermsLabel(missing, max = 8) {
  const list = Array.isArray(missing) ? missing : [];
  if (!list.length) return '';
  const shown = list.slice(0, max).join(', ');
  return `not found: ${shown}${list.length > max ? ` (+${list.length - max} more)` : ''}`;
}