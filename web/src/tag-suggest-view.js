// The Suggestions tab: review tag suggestions and adopt the ticked ones.
//
// Each untagged file is offered the tags of its most similar tagged file
// (GET /similarity/index/{name}/tag-suggestions; see tag_suggest.py). Rows are
// grouped by the tag set they would assign; every row shows the untagged
// file's thumbnail, the source's thumbnail, the similarity and the status.
// 'accept' rows start ticked and 'review' rows unticked. Adopt saves the
// ticked rows in one request and then fetches the list again, because the
// newly tagged files are sources from then on and can reach files that had
// no close match before.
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
  adoptItems,
  pathLabelParts,
  formatThreshold,
} from './tag-suggest-model.js';

const $ = (id) => document.getElementById(id);

export function createTagSuggestions({ getIndexName, onOpenPart, onAdopted } = {}) {
  let suggestions = [];
  let checked = new Set();
  let busy = false;
  let thresholdsTouched = false;
  let loadedFor = null;

  const list = $('suggest-list');
  const acceptInput = $('suggest-accept');
  const reviewInput = $('suggest-review');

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
    button.textContent = `Adopt checked (${checked.size})`;
    button.disabled = busy || checked.size === 0;
    for (const id of ['suggest-reload', 'suggest-accept', 'suggest-review', 'suggest-kind']) {
      const el = $(id);
      if (el) el.disabled = busy;
    }
  }

  function syncGroupBox(box, group) {
    const stateNow = groupCheckState(group, checked);
    box.checked = stateNow === 'all';
    box.indeterminate = stateNow === 'some';
  }

  function figure(name, fileId, label) {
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
    if (name) {
      // Tail first: the file name, then '…/parent/' to its left while both
      // fit. The spans are in reverse order so that, in the CSS row-reverse
      // wrap, the folder is what moves to the clipped second line.
      const { dir, file } = pathLabelParts(name);
      const fileEl = document.createElement('span');
      fileEl.className = 'suggest-file';
      fileEl.textContent = file || name;
      caption.append(fileEl);
      if (dir) {
        const dirEl = document.createElement('span');
        dirEl.className = 'suggest-dir';
        dirEl.textContent = dir;
        caption.append(dirEl);
      }
      caption.title = name;
    } else {
      caption.textContent = `${fileId.slice(0, 12)}\u2026`;
      caption.title = fileId;
    }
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
    const arrow = document.createElement('span');
    arrow.className = 'suggest-arrow';
    arrow.textContent = '\u2190';
    const sim = document.createElement('span');
    sim.className = 'suggest-sim';
    sim.textContent = Number(s.similarity).toFixed(4);
    const status = document.createElement('span');
    status.className = 'suggest-status';
    status.textContent = s.status;
    row.append(
      box,
      figure(s.name, s.file_id, 'Untagged'),
      arrow,
      figure(s.source_name, s.source_file_id, 'Tagged source'),
      sim,
      status,
    );
    return { row, box };
  }

  function render() {
    if (!list) return;
    list.replaceChildren();
    for (const group of groupSuggestions(suggestions)) {
      const section = document.createElement('details');
      section.className = 'suggest-group';
      section.open = true;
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
    renderAdoptButton();
  }

  function describe(payload) {
    const s = payload.summary || {};
    return (
      `${s.accept || 0} accept (\u2265 ${formatThreshold(payload.accept)}), ` +
      `${s.review || 0} review (\u2265 ${formatThreshold(payload.review)}) ` +
      `of ${s.untagged || 0} untagged file(s); ${s.below_review || 0} below review` +
      (s.no_source ? `, ${s.no_source} with no tagged file of their kind` : '') +
      `. Profile: ${payload.profile}.` +
      (s.truncated ? ` Showing the first ${s.returned}.` : '')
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
    const kindEl = $('suggest-kind');
    busy = true;
    renderAdoptButton();
    setNote('Computing suggestions\u2026');
    try {
      const payload = await withLoading(() =>
        api.getTagSuggestions(name, {
          accept, review, kind: kindEl ? kindEl.value : 'any',
        }),
      );
      if (getIndexName() !== name) return;
      suggestions = Array.isArray(payload.suggestions) ? payload.suggestions : [];
      checked = initiallyChecked(suggestions);
      loadedFor = name;
      if (!thresholdsTouched) {
        if (acceptInput) acceptInput.value = String(payload.accept);
        if (reviewInput) reviewInput.value = String(payload.review);
      }
      render();
      setNote(suggestions.length ? describe(payload) : `No suggestions. ${describe(payload)}`);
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
    const items = adoptItems(suggestions, checked);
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
      busy = false;
      renderAdoptButton();
      setNote(`Could not save: ${err && err.message ? err.message : err}`);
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

  function clear(note) {
    suggestions = [];
    checked = new Set();
    loadedFor = null;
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
  const reload = $('suggest-reload');
  if (reload) reload.addEventListener('click', () => { load().catch(() => {}); });
  const adoptButton = $('suggest-adopt');
  if (adoptButton) adoptButton.addEventListener('click', () => { adopt().catch(() => {}); });
  applyDefaults();
  clear();

  return { load, clear, applyDefaults };
}
