// The Suggestions tab: review tag suggestions and adopt the ticked ones.
//
// Each untagged file is offered the tags of its most similar tagged file
// (GET /similarity/index/{name}/tag-suggestions; see tag_suggest.py). Rows are
// grouped by the tag set they would assign; every row shows the untagged
// file's thumbnail, the source's thumbnail with the tags adopting would copy,
// the similarity and the status. 'accept' rows start ticked and 'review' rows
// unticked. Adopt saves the ticked rows in one request and then fetches the
// list again, because the newly tagged files are sources from then on and can
// reach files that had no close match before.
//
// The Tag filter narrows the list to the rows that would assign one tag. Ticks
// survive a change of filter, but Adopt only sends the rows on screen.
//
// Each row also has its own Accept, which adopts that row alone and takes it
// off the list in place (no refetch, so the scroll position, ticks and Tag
// stay), and Compare, which overlays the untagged file (A) on its source (B)
// in the viewer with the row's similarity.
//
// Like the Catalogue, nothing is fetched on entering the tab: Reload asks.

import * as api from './api.js';
import { withLoading } from './ui.js';
import { clientId } from './client-id.js';
import { scoreDefaults } from './score-profile.js';
import {
  groupSuggestions,
  initiallyChecked,
  groupCheckState,
  pathLabelParts,
  formatThreshold,
  rankLabel,
  rankTitle,
  perTagHead,
  tagCounts,
  tagOptionsByName,
  tagOptionLabel,
  filterByTag,
  visibleAdoptItems,
  adoptItems,
  withoutSuggestion,
} from './tag-suggest-model.js';

const $ = (id) => document.getElementById(id);

export function createTagSuggestions({ getIndexName, onOpenPart, onAdopted, onCompare } = {}) {
  let suggestions = [];
  let checked = new Set();
  let busy = false;
  let thresholdsTouched = false;
  let loadedFor = null;
  // The Tag filter: '' for all tags. When the full list came back truncated,
  // the rows of the selected tag are fetched on their own (loadedTag) so the
  // filter never shows a tag's rows partially.
  let selectedTag = '';
  let loadedTag = null;
  let fullTruncated = false;
  let tagTruncated = false;
  let byTag = [];
  let lastPayload = null;
  // Groups the user folded, by group key, so a re-render after a single
  // Accept does not open them again. Reset with the list.
  let collapsed = new Set();

  const list = $('suggest-list');
  const acceptInput = $('suggest-accept');
  const reviewInput = $('suggest-review');
  const tagSelect = $('suggest-tag');
  const perTagBox = $('suggest-per-tag');

  function thresholdsMode() {
    return perTagBox && perTagBox.checked ? 'per_tag' : undefined;
  }

  function setNote(text) {
    const el = $('suggest-note');
    if (el) el.textContent = text;
  }

  function number(input) {
    const value = Number(input && input.value);
    return input && input.value !== '' && Number.isFinite(value) ? value : undefined;
  }

  function renderAdoptButton() {
    const button = $('suggest-adopt');
    if (!button) return;
    const n = visibleAdoptItems(suggestions, checked, selectedTag).length;
    button.textContent = `Adopt checked (${n})`;
    button.disabled = busy || n === 0;
    for (const id of ['suggest-reload', 'suggest-accept', 'suggest-review', 'suggest-tag', 'suggest-per-tag']) {
      const el = $(id);
      if (el) el.disabled = busy;
    }
    // One write at a time: the rows' own Accept buttons wait as well.
    if (list) for (const el of list.querySelectorAll('.suggest-accept-one')) el.disabled = busy;
  }

  // "All tags" plus every tag with suggestions, in name order. The selection
  // is kept while its tag still has suggestions.
  function renderTagSelect() {
    if (!tagSelect) return;
    if (selectedTag && !byTag.some((row) => row.tag === selectedTag)) selectedTag = '';
    const all = document.createElement('option');
    all.value = '';
    all.textContent = 'All tags';
    const options = [all];
    for (const row of tagOptionsByName(byTag)) {
      const option = document.createElement('option');
      option.value = row.tag;
      option.textContent = tagOptionLabel(row);
      options.push(option);
    }
    tagSelect.replaceChildren(...options);
    tagSelect.value = selectedTag;
  }

  function syncGroupBox(box, group) {
    const stateNow = groupCheckState(group, checked);
    box.checked = stateNow === 'all';
    box.indeterminate = stateNow === 'some';
  }

  // A thumbnail with a two-line caption: the tail-first path, then *sub*
  // (what the file is in this row: "untagged", or the source's tags).
  function figure(name, fileId, label, sub, subTitle) {
    const fig = document.createElement('figure');
    fig.className = 'suggest-thumb';
    fig.title = `${label}: ${name || fileId}\nDouble-click to open in the viewer.`;
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.alt = '';
    img.src = api.thumbnailUrl(getIndexName(), fileId);
    // A part registered without a thumbnail still has a row to decide on.
    img.addEventListener('error', () => img.classList.add('missing'), { once: true });
    const caption = document.createElement('figcaption');
    const pathEl = document.createElement('div');
    pathEl.className = 'suggest-path';
    if (name) {
      // Tail first: the file name, then '…/parent/' to its left while both
      // fit. The spans are in reverse order so that, in the CSS row-reverse
      // wrap, the folder is what moves to the clipped second line.
      const { dir, file } = pathLabelParts(name);
      const fileEl = document.createElement('span');
      fileEl.className = 'suggest-file';
      fileEl.textContent = file || name;
      pathEl.append(fileEl);
      if (dir) {
        const dirEl = document.createElement('span');
        dirEl.className = 'suggest-dir';
        dirEl.textContent = dir;
        pathEl.append(dirEl);
      }
      pathEl.title = name;
    } else {
      pathEl.textContent = `${fileId.slice(0, 12)}\u2026`;
      pathEl.title = fileId;
    }
    const subEl = document.createElement('div');
    subEl.className = 'suggest-sub';
    subEl.textContent = sub;
    subEl.title = subTitle || sub;
    caption.append(pathEl, subEl);
    fig.append(img, caption);
    if (onOpenPart) fig.addEventListener('dblclick', () => onOpenPart(fileId, name));
    return fig;
  }

  function renderRow(s, onToggle) {
    const row = document.createElement('div');
    row.className = `suggest-row status-${s.status}`;
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = checked.has(s.file_id);
    box.addEventListener('change', () => {
      if (box.checked) checked.add(s.file_id);
      else checked.delete(s.file_id);
      onToggle();
    });
    const score = document.createElement('div');
    score.className = 'suggest-score';
    const line = document.createElement('div');
    line.className = 'suggest-score-line';
    const sim = document.createElement('span');
    sim.className = 'suggest-sim';
    sim.textContent = Number(s.similarity).toFixed(4);
    const status = document.createElement('span');
    status.className = 'suggest-status';
    status.textContent = s.status;
    line.append(sim, status);
    const rank = document.createElement('div');
    rank.className = 'suggest-rank';
    rank.textContent = rankLabel(s);
    rank.title = rankTitle(s);
    rank.hidden = !rank.textContent;
    const acceptButton = document.createElement('button');
    acceptButton.type = 'button';
    acceptButton.className = 'suggest-accept-one';
    acceptButton.textContent = 'Accept';
    acceptButton.title = `Adopt this row alone: tag it ${(s.tags || []).join(', ')}`;
    acceptButton.disabled = busy;
    acceptButton.addEventListener('click', () => { adoptOne(s, acceptButton).catch(() => {}); });
    const compareButton = document.createElement('button');
    compareButton.type = 'button';
    compareButton.className = 'suggest-compare';
    compareButton.textContent = 'Compare';
    compareButton.title = 'Overlay the untagged file (base) and its source (added) in the viewer';
    compareButton.disabled = !onCompare;
    compareButton.addEventListener('click', () => {
      if (!onCompare) return;
      onCompare(
        { fileId: s.file_id, filename: s.name || s.file_id, indexed: true },
        { fileId: s.source_file_id, filename: s.source_name || s.source_file_id, indexed: true },
        Number(s.similarity),
      );
    });
    score.append(line, rank, acceptButton, compareButton);
    const tagsText = (Array.isArray(s.tags) ? s.tags : []).join(', ');
    const source = figure(
      s.source_name, s.source_file_id, 'Tagged source',
      tagsText, `Adopting assigns: ${tagsText}`,
    );
    source.querySelector('.suggest-sub').classList.add('suggest-source-tags');
    row.append(
      box,
      figure(s.name, s.file_id, 'Untagged', 'untagged'),
      source,
      score,
    );
    return { row, box };
  }

  // keepScroll: re-render in place (after a single Accept) at the same
  // scroll position rather than from the top of a fresh list.
  function render({ keepScroll = false } = {}) {
    if (!list) return;
    const top = list.scrollTop;
    list.replaceChildren();
    for (const group of groupSuggestions(filterByTag(suggestions, selectedTag))) {
      const section = document.createElement('details');
      section.className = 'suggest-group';
      section.open = !collapsed.has(group.key);
      section.addEventListener('toggle', () => {
        if (section.open) collapsed.delete(group.key);
        else collapsed.add(group.key);
      });
      const head = document.createElement('summary');
      const all = document.createElement('input');
      all.type = 'checkbox';
      all.title = 'Adopt every suggestion in this group';
      const label = document.createElement('span');
      label.className = 'suggest-group-tags';
      label.textContent = group.label;
      const count = document.createElement('span');
      count.className = 'suggest-group-count';
      count.textContent = `${group.items.length} file(s) \u00b7 ${group.accept} accept \u00b7 ${group.review} review`;
      head.append(all, label, count);
      section.append(head);

      const boxes = [];
      const onToggle = () => {
        syncGroupBox(all, group);
        renderAdoptButton();
      };
      for (const s of group.items) {
        const { row, box } = renderRow(s, onToggle);
        boxes.push(box);
        section.append(row);
      }
      // A click on the checkbox inside <summary> must not fold the group.
      all.addEventListener('click', (event) => event.stopPropagation());
      all.addEventListener('change', () => {
        for (const s of group.items) {
          if (all.checked) checked.add(s.file_id);
          else checked.delete(s.file_id);
        }
        for (const box of boxes) box.checked = all.checked;
        onToggle();
      });
      syncGroupBox(all, group);
      list.append(section);
    }
    if (keepScroll) list.scrollTop = top;
    renderAdoptButton();
  }

  // The note under the controls. With a tag selected, the accept/review
  // counts are that tag's (from by_tag); the rest describes the whole index.
  function describe() {
    const payload = lastPayload || {};
    const s = payload.summary || {};
    let accept = s.accept || 0;
    let review = s.review || 0;
    let acceptAt = payload.accept;
    let reviewAt = payload.review;
    let head = '';
    const perTag = payload.thresholds === 'per_tag';
    if (selectedTag) {
      const row = byTag.find((r) => r.tag === selectedTag);
      accept = row ? row.accept : 0;
      review = row ? row.review : 0;
      if (perTag && row && row.members != null) {
        head = perTagHead(row);
        acceptAt = row.accept_threshold;
        reviewAt = row.review_threshold;
      }
    }
    let tail = '';
    if (selectedTag ? loadedTag === selectedTag && tagTruncated : fullTruncated) {
      tail = ` Showing the first ${suggestions.length}.`;
      if (!selectedTag) tail += ' Pick a tag to list all of its suggestions.';
    }
    return (
      (selectedTag ? `Tag "${selectedTag}": ` : '') +
      head +
      (perTag && !head
        ? `${accept} accept, ${review} review (per-tag thresholds; ` +
          `\u2265 ${formatThreshold(payload.accept)} / ${formatThreshold(payload.review)} ` +
          'for tags with too few members) '
        : `${accept} accept (\u2265 ${formatThreshold(acceptAt)}), ` +
          `${review} review (\u2265 ${formatThreshold(reviewAt)}) `) +
      `of ${s.untagged || 0} untagged file(s); ${s.below_review || 0} below review` +
      (s.no_source ? `, ${s.no_source} with no tagged file of their kind` : '') +
      `. Profile: ${payload.profile}.` +
      tail
    );
  }

  async function load() {
    const name = getIndexName();
    if (!name) {
      clear('Select an index first.');
      return;
    }
    const accept = number(acceptInput);
    const review = number(reviewInput);
    if (accept !== undefined && review !== undefined && review > accept) {
      setNote('Review must not be higher than Accept.');
      return;
    }
    busy = true;
    renderAdoptButton();
    setNote('Computing suggestions\u2026');
    try {
      // Kind stays 'any' (the server default): tagged assemblies are rare, so
      // the filter that helps is the tag one.
      const thresholds = thresholdsMode();
      const payload = await withLoading(() => api.getTagSuggestions(name, { accept, review, thresholds }));
      if (getIndexName() !== name) return;
      lastPayload = payload;
      const summary = payload.summary || {};
      fullTruncated = Boolean(summary.truncated);
      const rows = Array.isArray(payload.suggestions) ? payload.suggestions : [];
      byTag = Array.isArray(summary.by_tag) ? summary.by_tag : tagCounts(rows);
      renderTagSelect();
      suggestions = rows;
      loadedTag = null;
      tagTruncated = false;
      if (fullTruncated && selectedTag) {
        // The full list was cut short: fetch the selected tag's rows alone,
        // at the thresholds the server just resolved.
        const one = await withLoading(() => api.getTagSuggestions(name, {
          accept: payload.accept, review: payload.review, tag: selectedTag, thresholds,
        }));
        if (getIndexName() !== name) return;
        suggestions = Array.isArray(one.suggestions) ? one.suggestions : [];
        loadedTag = selectedTag;
        tagTruncated = Boolean(one.summary && one.summary.truncated);
      }
      checked = initiallyChecked(suggestions);
      collapsed = new Set();
      loadedFor = name;
      if (!thresholdsTouched) {
        if (acceptInput) acceptInput.value = String(payload.accept);
        if (reviewInput) reviewInput.value = String(payload.review);
      }
      render();
      setNote(suggestions.length ? describe() : `No suggestions. ${describe()}`);
    } catch (err) {
      clear('');
      setNote(`Could not compute suggestions: ${err && err.message ? err.message : err}`);
    } finally {
      busy = false;
      renderAdoptButton();
    }
  }

  async function adopt() {
    const name = getIndexName();
    if (!name || name !== loadedFor) return;
    const items = visibleAdoptItems(suggestions, checked, selectedTag);
    if (!items.length) return;
    busy = true;
    renderAdoptButton();
    setNote(`Saving ${items.length} file(s)\u2026`);
    let result;
    try {
      ({ data: result } = await withLoading(() =>
        api.adoptTagSuggestions(name, items, { clientId: clientId() }),
      ));
    } catch (err) {
      adoptFailed(err);
      return;
    }
    busy = false;
    const skippedIds = new Set(
      (Array.isArray(result.skipped) ? result.skipped : []).map((s) => s.part_id),
    );
    const skipped = skippedIds.size;
    const saved = `Saved tags on ${result.updated} file(s)` +
      (skipped ? `, skipped ${skipped} (tagged meanwhile or no longer registered)` : '') + '.';
    if (onAdopted) {
      const changed = items
        .filter((item) => !skippedIds.has(item.file_id))
        .map((item) => ({ id: item.file_id, tags: item.tags }));
      try {
        await onAdopted(name, changed);
      } catch {
        // The gallery refresh is a courtesy; the write already succeeded.
      }
    }
    await load();
    setNote(`${saved} ${$('suggest-note') ? $('suggest-note').textContent : ''}`);
  }

  // A failed write, whether from Adopt checked or a row's Accept: withLoading
  // has already shown the error banner; the list is left as it was.
  function adoptFailed(err) {
    busy = false;
    renderAdoptButton();
    setNote(`Could not save: ${err && err.message ? err.message : err}`);
  }

  // Adopt one row on its own, with the same request as Adopt checked (one
  // item, same client id, no If-Match). On success the row leaves the list
  // and the counts follow in place -- group headings and the Adopt checked
  // count from the rows, the Tag list and the note from withoutSuggestion --
  // so the user keeps their place. A file skipped as tagged meanwhile is
  // taken off too: it is no longer untagged either way.
  async function adoptOne(s, button) {
    const name = getIndexName();
    if (busy || !name || name !== loadedFor) return;
    const items = adoptItems([s], new Set([s.file_id]));
    busy = true;
    if (button) button.disabled = true;
    renderAdoptButton();
    setNote('Saving 1 file\u2026');
    let result;
    try {
      ({ data: result } = await withLoading(() =>
        api.adoptTagSuggestions(name, items, { clientId: clientId() }),
      ));
    } catch (err) {
      adoptFailed(err);
      return;
    }
    busy = false;
    if (getIndexName() !== name) {
      renderAdoptButton();
      return;
    }
    const skipped = (Array.isArray(result.skipped) ? result.skipped : []).length > 0;
    const next = withoutSuggestion(
      { suggestions, byTag, summary: lastPayload ? lastPayload.summary : {} },
      s.file_id,
    );
    suggestions = next.suggestions;
    byTag = next.byTag;
    if (lastPayload) lastPayload = { ...lastPayload, summary: next.summary };
    checked.delete(s.file_id);
    renderTagSelect();
    render({ keepScroll: true });
    const label = s.name || s.file_id;
    setNote(
      (skipped
        ? `Skipped ${label} (tagged meanwhile or no longer registered). `
        : `Tagged ${label}: ${(s.tags || []).join(', ')}. `) + describe(),
    );
    if (onAdopted && !skipped) {
      try {
        await onAdopted(name, [{ id: s.file_id, tags: items[0].tags }]);
      } catch {
        // The gallery refresh is a courtesy; the write already succeeded.
      }
    }
  }

  function clear(note) {
    suggestions = [];
    checked = new Set();
    collapsed = new Set();
    loadedFor = null;
    loadedTag = null;
    fullTruncated = false;
    tagTruncated = false;
    lastPayload = null;
    byTag = [];
    renderTagSelect();
    if (list) list.replaceChildren();
    renderAdoptButton();
    setNote(note || 'Press Reload to compute suggestions for this index.');
  }

  // The profile's thresholds, while the user has not typed their own.
  function applyDefaults() {
    if (thresholdsTouched) return;
    const d = scoreDefaults();
    if (acceptInput) acceptInput.value = String(d.tag_suggest_accept);
    if (reviewInput) reviewInput.value = String(d.tag_suggest_review);
  }

  for (const input of [acceptInput, reviewInput]) {
    if (input) input.addEventListener('input', () => { thresholdsTouched = true; });
  }
  // Switching the mode recomputes at once when a list is loaded: the statuses
  // and the counts both change with it.
  if (perTagBox) {
    perTagBox.addEventListener('change', () => {
      if (loadedFor) load().catch(() => {});
    });
  }
  const reload = $('suggest-reload');
  if (reload) reload.addEventListener('click', () => { load().catch(() => {}); });
  const adoptButton = $('suggest-adopt');
  if (adoptButton) adoptButton.addEventListener('click', () => { adopt().catch(() => {}); });
  if (tagSelect) {
    tagSelect.addEventListener('change', () => {
      selectedTag = tagSelect.value;
      if (!loadedFor) return;
      // The whole list is at hand: filter it here and keep every tick. When
      // it was cut short, the tag's rows are fetched instead.
      if (fullTruncated) {
        load().catch(() => {});
        return;
      }
      render();
      setNote(describe());
    });
  }
  applyDefaults();
  clear();

  return { load, clear, applyDefaults };
}
