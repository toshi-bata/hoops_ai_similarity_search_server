// Tag suggestions, the data side: grouping, default ticks, and the adopt body.
// No DOM and no imports, so tests run it under Node as it ships.
//
// A suggestion is one row of GET /similarity/index/{name}/tag-suggestions:
// { file_id, name, kind, tags, source_file_id, source_name, similarity, status }.

// A long upload path split for a tail-first caption: the file name, and the
// one parent folder to show before it ('…/' marks folders left out). The view
// drops the folder when the two do not fit, so the name is never the part cut.
// Both '/' and '\' separate folders, as recorded paths come from either OS.
export function pathLabelParts(path) {
  const segments = String(path == null ? '' : path).split(/[\\/]+/).filter(Boolean);
  const file = segments.length ? segments[segments.length - 1] : '';
  if (segments.length < 2) return { dir: '', file };
  const parent = `${segments[segments.length - 2]}/`;
  return { dir: segments.length > 2 ? `\u2026/${parent}` : parent, file };
}

// A threshold as given: 0.999 stays '0.999' and 0.85 '0.85', with no rounding
// and no padding zeros (unlike toFixed).
export function formatThreshold(value) {
  const n = Number(value);
  return value !== null && value !== '' && Number.isFinite(n) ? String(n) : '';
}

// The key a suggestion is grouped by: the exact tag set it would assign, in
// the source's own order, so "nut, M6" and "M6" are separate groups.
export function suggestionGroupKey(suggestion) {
  const tags = Array.isArray(suggestion && suggestion.tags) ? suggestion.tags : [];
  return JSON.stringify(tags);
}

// Group by tag set. Groups are ordered by size (largest first), then by label;
// inside a group the server's order (similarity, highest first) is kept.
export function groupSuggestions(suggestions) {
  const byKey = new Map();
  for (const s of Array.isArray(suggestions) ? suggestions : []) {
    if (!s || typeof s.file_id !== 'string') continue;
    const key = suggestionGroupKey(s);
    let group = byKey.get(key);
    if (!group) {
      group = { key, tags: Array.isArray(s.tags) ? [...s.tags] : [], items: [], accept: 0, review: 0 };
      byKey.set(key, group);
    }
    group.items.push(s);
    if (s.status === 'accept') group.accept += 1;
    else group.review += 1;
  }
  const groups = [...byKey.values()];
  for (const g of groups) g.label = g.tags.join(', ');
  groups.sort((a, b) => b.items.length - a.items.length || a.label.localeCompare(b.label));
  return groups;
}

// Ticked on arrival: only 'accept'. A 'review' row is something to look at
// before adopting, so it starts unticked.
export function initiallyChecked(suggestions) {
  const out = new Set();
  for (const s of Array.isArray(suggestions) ? suggestions : []) {
    if (s && s.status === 'accept' && typeof s.file_id === 'string') out.add(s.file_id);
  }
  return out;
}

// 'all' when every row of the group is ticked, 'none' when none is, else
// 'some' -- what the group's "adopt all" checkbox shows.
export function groupCheckState(group, checked) {
  let n = 0;
  for (const s of group.items) if (checked.has(s.file_id)) n += 1;
  if (n === 0) return 'none';
  return n === group.items.length ? 'all' : 'some';
}

// The body of POST .../tag-suggestions/adopt for the ticked rows.
export function adoptItems(suggestions, checked) {
  const items = [];
  for (const s of Array.isArray(suggestions) ? suggestions : []) {
    if (!s || !checked.has(s.file_id)) continue;
    items.push({
      file_id: s.file_id,
      tags: [...s.tags],
      source_file_id: s.source_file_id,
      similarity: s.similarity,
    });
  }
  return items;
}
