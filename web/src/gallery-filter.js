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

// Is the Shape Map's Find part text a folder/file query (e.g. 'gear/136.stp'
// or 'gear\136.stp')? Such a query is matched against the upload paths, as the
// Gallery matches a word with '/'; anything else keeps the map's own name and
// id matching.
export function isPathQuery(text) {
  return /[\\/]/.test(String(text == null ? '' : text));
}

// The ids of the *parts* ({ id, paths, ... }, as GET .../parts?include_paths=true
// returns them) whose upload paths match *text*, by the Gallery's rule
// (termMatchesPart). The whole text is one word: a folder name may hold spaces.
export function partIdsMatchingPath(parts, text) {
  const word = String(text == null ? '' : text).trim();
  const out = new Set();
  if (!word) return out;
  for (const part of Array.isArray(parts) ? parts : []) {
    if (part && typeof part.id === 'string' && termMatchesPart(word, part)) out.add(part.id);
  }
  return out;
}

// The map *points* ({ file_id, ... }) whose file id is in *fileIds*, in map
// order. The candidates Find part steps through for a path query.
export function pointsWithFileIds(points, fileIds) {
  const ids = fileIds instanceof Set ? fileIds : new Set(fileIds || []);
  if (!ids.size) return [];
  return (Array.isArray(points) ? points : []).filter((p) => p && ids.has(p.file_id));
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

// When the search box runs the search, like the map's Find part box: Enter,
// Tab or leaving the box (blur / change, and the search input's own 'search'
// event) apply the words; Esc clears them; typing does nothing, so a half-typed
// "9" never starts fetching the whole index. *event* is { type, key }.
// Returns 'apply', 'clear' or null.
export function searchActionFor(event) {
  const type = event && event.type;
  if (type === 'keydown') {
    if (event.key === 'Enter' || event.key === 'Tab') return 'apply';
    if (event.key === 'Escape') return 'clear';
    return null;
  }
  if (type === 'blur' || type === 'change' || type === 'search') return 'apply';
  return null;
}

// The whole-index part list the search narrows, fetched once per key (index
// name + tag filter) however many searches ask for it while it loads:
//   load(key, fetcher) -> the one Promise for *key*; a second call while it is
//     in flight, or after it resolved, gets the same Promise and fetches nothing.
//   The result is kept even when the search that started it is no longer the
//   latest -- the newest search is waiting on the same list. A failed fetch is
//   dropped, so the next search tries again. invalidate() forgets everything,
//   including a fetch still in flight (its result is then not kept).
//   peek(key) -> the loaded list, or undefined while missing or loading.
// Only the last key is kept once loaded: each list can hold the whole index.
export function createSharedListLoader() {
  const entries = new Map();
  return {
    load(key, fetcher) {
      const hit = entries.get(key);
      if (hit) return hit.promise;
      const entry = { done: false, value: undefined, promise: null };
      entry.promise = Promise.resolve()
        .then(fetcher)
        .then(
          (value) => {
            if (entries.get(key) === entry) {
              entry.done = true;
              entry.value = value;
              for (const [k, other] of entries) {
                if (k !== key && other.done) entries.delete(k);
              }
            }
            return value;
          },
          (err) => {
            if (entries.get(key) === entry) entries.delete(key);
            throw err;
          },
        );
      entries.set(key, entry);
      return entry.promise;
    },
    peek(key) {
      const entry = entries.get(key);
      return entry && entry.done ? entry.value : undefined;
    },
    invalidate() {
      entries.clear();
    },
  };
}

// The short "not found" note beside the count: at most *max* words, then how
// many more. '' when every word matched.
export function missingTermsLabel(missing, max = 8) {
  const list = Array.isArray(missing) ? missing : [];
  if (!list.length) return '';
  const shown = list.slice(0, max).join(', ');
  return `not found: ${shown}${list.length > max ? ` (+${list.length - max} more)` : ''}`;
}