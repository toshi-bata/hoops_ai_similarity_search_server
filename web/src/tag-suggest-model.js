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

// thresholds=per_tag: how a row compares with its tag's own members, for the
// line under the similarity. '' when the row carries no per-tag data (global
// mode, or an older server). A row judged by the global pair (its tag has too
// few members) says so.
//   "closer than 28% of members"  /  "global thresholds"
export function rankLabel(suggestion) {
  if (!suggestion || !suggestion.thresholds_from) return '';
  if (suggestion.thresholds_from === 'global' || suggestion.tag_rank == null) return 'global thresholds';
  const pct = Math.round(Number(suggestion.tag_rank) * 100);
  return `closer than ${pct}% of members`;
}

// The tooltip of that line: the pair the row was judged by and where it came
// from.
export function rankTitle(suggestion) {
  if (!suggestion || !suggestion.thresholds_from) return '';
  const pair = `accept \u2265 ${formatThreshold(suggestion.accept_threshold)}, review \u2265 ${formatThreshold(suggestion.review_threshold)}`;
  if (suggestion.thresholds_from === 'global') {
    return `Judged by the global thresholds (${pair}): its tag has too few members for its own.`;
  }
  return (
    `Judged by "${suggestion.thresholds_from}"'s own thresholds (${pair}). ` +
    "The percentage compares this similarity with each member's similarity to its nearest member."
  );
}

// The note's head for one tag in per-tag mode, from its summary.by_tag row:
// 'Tag "x": per-tag thresholds from 137 members (median 0.85): '. '' when the
// row has no thresholds of its own.
export function perTagHead(row) {
  if (!row || row.members == null) return '';
  return `per-tag thresholds from ${row.members} members (median ${formatThreshold(row.median)}): `;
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

// Accept/review counts per tag the suggestions would assign, as the server's
// summary.by_tag: a row with several tags counts under each; most first, then
// by name. Used when the server is older and sends no by_tag.
export function tagCounts(suggestions) {
  const counts = new Map();
  for (const s of Array.isArray(suggestions) ? suggestions : []) {
    if (!s || !Array.isArray(s.tags)) continue;
    for (const tag of s.tags) {
      const row = counts.get(tag) || { tag, accept: 0, review: 0 };
      if (s.status === 'accept') row.accept += 1;
      else row.review += 1;
      counts.set(tag, row);
    }
  }
  return [...counts.values()].sort(
    (a, b) => b.accept + b.review - (a.accept + a.review) || (a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0),
  );
}

// The Tag filter's entries in name order (case-insensitive, then exact), so a
// tag is found by its name rather than by how many suggestions it has. The
// counts stay in each label. by_tag itself keeps the server's order.
export function tagOptionsByName(byTag) {
  const rows = Array.isArray(byTag) ? byTag.filter((r) => r && typeof r.tag === 'string') : [];
  return [...rows].sort((a, b) => {
    const x = a.tag.toLocaleLowerCase();
    const y = b.tag.toLocaleLowerCase();
    if (x !== y) return x < y ? -1 : 1;
    return a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0;
  });
}

// "bolt (12 / 3)": a Tag filter entry, accept count then review count.
export function tagOptionLabel(row) {
  return `${row.tag} (${row.accept} / ${row.review})`;
}

// The rows that would assign *tag* (exact name); every row when tag is empty.
export function filterByTag(suggestions, tag) {
  const rows = Array.isArray(suggestions) ? suggestions : [];
  if (!tag) return rows;
  return rows.filter((s) => s && Array.isArray(s.tags) && s.tags.includes(tag));
}

// What Adopt sends while a tag is selected: the ticked rows that are shown.
// A ticked row hidden by the filter keeps its tick but is not sent, so the
// button never writes tags the user cannot see.
export function visibleAdoptItems(suggestions, checked, tag) {
  return adoptItems(filterByTag(suggestions, tag), checked);
}

// The state after one row was adopted on its own: the row leaves the list,
// its tags' accept/review counts drop by one (a tag left with none leaves
// by_tag, in the same order as tagCounts), and the summary counts it as
// tagged. Group counts and the Adopt checked count follow from the rows, so
// they need no bookkeeping of their own. Returns the same shapes it was given
// (new objects); *removed* is the row, or null when it was not in the list.
export function withoutSuggestion({ suggestions, byTag, summary } = {}, fileId) {
  const rows = Array.isArray(suggestions) ? suggestions : [];
  const removed = rows.find((s) => s && s.file_id === fileId) || null;
  const tags = Array.isArray(byTag) ? byTag.map((r) => ({ ...r })) : [];
  const next = summary && typeof summary === 'object' ? { ...summary } : {};
  if (!removed) return { suggestions: rows, byTag: tags, summary: next, removed };
  const field = removed.status === 'accept' ? 'accept' : 'review';
  const hit = new Set(Array.isArray(removed.tags) ? removed.tags : []);
  const counted = tags
    .map((r) => (hit.has(r.tag) ? { ...r, [field]: Math.max(0, (r[field] || 0) - 1) } : r))
    .filter((r) => (r.accept || 0) + (r.review || 0) > 0)
    .sort(
      (a, b) => b.accept + b.review - (a.accept + a.review) || (a.tag < b.tag ? -1 : a.tag > b.tag ? 1 : 0),
    );
  const dec = (key) => {
    if (typeof next[key] === 'number') next[key] = Math.max(0, next[key] - 1);
  };
  dec(field);
  dec('returned');
  dec('untagged');
  if (typeof next.tagged === 'number') next.tagged += 1;
  return {
    suggestions: rows.filter((s) => s !== removed),
    byTag: counted,
    summary: next,
    removed,
  };
}