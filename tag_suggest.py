"""Tag suggestions: offer each untagged file the tags of its nearest tagged file.

The same idea as HOOPS AI 1.2's notebook 08 (classify_parts), and nothing more:
no model is trained and no SDK call is made. Each file is one vector -- the
mean of its stored body vectors, L2-normalized -- the cosine between every
untagged file and every tagged file is taken, and the best match's tags are
offered. Everything comes from the index's stored vectors and its tags.json.

One difference from the notebook: a file is only compared with tagged files of
the same kind (part with part, assembly with assembly). The thresholds were
measured on single parts, and an assembly's tag ("gearbox") is not a word for
one of its parts.

Thresholds come from the score profile (``tag_suggest_accept`` /
``tag_suggest_review``) because the cosine scale depends on the checkpoint;
see score_profile.py for the measurements behind them. At or above *accept* a
suggestion has status ``"accept"``; from *review* up to *accept*, ``"review"``;
below *review* it is not returned.

Nothing here writes. Adopting suggestions goes through
``tags.apply_suggested_tags``, the same write path as every other tag edit.

The per-file vectors are the Shape Map's unfiltered aggregate
(``shape_map.shape_map_file_vectors``), so they share its cache. The best
match of every untagged file is cached here, keyed by the index file's
(path, mtime) and the tags.json ETag: rewriting the index or editing any tag
recomputes it, and the thresholds, kind and limit are applied per request on
top of the cached matches.
"""
import logging
import threading
from collections import OrderedDict
from typing import Any, Optional

import score_profile
import shape_map
import tags
import upload_paths

logger = logging.getLogger(__name__)

KINDS = ("part", "assembly")

# Rows of untagged files multiplied against the tagged matrix at a time. At
# 2,048 dimensions and 5,000 tagged files a block is 20 MB of similarities.
_BLOCK_ROWS = 1024

_CACHE_MAX = 4
_cache: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_cache_mutex = threading.Lock()
# One build at a time: a build is a few seconds of BLAS, and two clients
# opening the screen together should share one rather than run two.
_build_mutex = threading.Lock()


def clear_cache() -> None:
    with _cache_mutex:
        _cache.clear()


def _kind_of(filemeta: dict, file_id: str) -> str:
    kind = (filemeta.get(file_id) or {}).get("kind") or "part"
    return kind if kind in KINDS else "part"


def best_matches(
    file_ids: list[str], agg, filemeta: dict, tags_map: dict[str, list[str]]
) -> dict[str, Any]:
    """The nearest same-kind tagged file of every untagged file.

    Returns ``{"matches": [(file_id, kind, source_file_id, similarity)],
    "no_source": [(file_id, kind)], "tagged": {kind: n}}``. Ties go to the first
    tagged file in *file_ids* order, which is canonical (sorted), so the
    result does not depend on how the index was registered.
    """
    import numpy as np

    agg = np.asarray(agg, dtype=np.float32)
    matches: list[tuple[str, str, str, float]] = []
    no_source: list[tuple[str, str]] = []
    tagged_by_kind: dict[str, int] = {}
    for kind in KINDS:
        src = [i for i, f in enumerate(file_ids)
               if _kind_of(filemeta, f) == kind and tags_map.get(f)]
        dst = [i for i, f in enumerate(file_ids)
               if _kind_of(filemeta, f) == kind and not tags_map.get(f)]
        tagged_by_kind[kind] = len(src)
        if not dst:
            continue
        if not src:
            no_source.extend((file_ids[i], kind) for i in dst)
            continue
        source_mat = agg[src]
        for start in range(0, len(dst), _BLOCK_ROWS):
            rows = dst[start:start + _BLOCK_ROWS]
            sims = agg[rows] @ source_mat.T
            best = np.argmax(sims, axis=1)
            for r, j in enumerate(best):
                matches.append((
                    file_ids[rows[r]], kind, file_ids[src[int(j)]],
                    float(sims[r, int(j)]),
                ))
    return {"matches": matches, "no_source": no_source, "tagged": tagged_by_kind}


def _cached_matches(name: str) -> tuple[dict[str, Any], dict[str, list[str]], dict]:
    """``(matches entry, tags_map, filemeta)`` for the index as it is now."""
    vectors = shape_map.shape_map_file_vectors(name)
    # Read tags.json directly rather than through tags_by_part: that degrades
    # an unreadable file to "no tags", which here would silently offer to tag
    # every file. TagsFileError propagates instead.
    doc, etag = tags._read_tags_document(name)
    tags_map = {pid: list(entry["tags"]) for pid, entry in doc["parts"].items()}
    key = (name, vectors["key"], etag)

    with _cache_mutex:
        entry = _cache.get(key)
        if entry is not None:
            _cache.move_to_end(key)
            return entry, tags_map, vectors["filemeta"]

    with _build_mutex:
        with _cache_mutex:
            entry = _cache.get(key)
        if entry is None:
            entry = best_matches(
                vectors["file_ids"], vectors["agg"], vectors["filemeta"], tags_map
            )
            logger.info(
                "[TAGSUGGEST] index '%s': %d untagged matched against %d tagged.",
                name, len(entry["matches"]), sum(entry["tagged"].values()),
            )
            with _cache_mutex:
                _cache[key] = entry
                _cache.move_to_end(key)
                while len(_cache) > _CACHE_MAX:
                    _cache.popitem(last=False)
    return entry, tags_map, vectors["filemeta"]


def resolve_thresholds(
    accept: Optional[float], review: Optional[float]
) -> tuple[float, float]:
    """Fill omitted thresholds from the score profile; ``review <= accept``.

    An omitted *review* never exceeds the given *accept*, so asking only for a
    lower accept still lists everything from that value up. Two given values
    in the wrong order are a ``ValueError``.
    """
    if accept is None:
        accept = score_profile.default("tag_suggest_accept")
    if review is None:
        review = min(score_profile.default("tag_suggest_review"), accept)
    if review > accept:
        raise ValueError(f"review ({review}) must not exceed accept ({accept}).")
    return float(accept), float(review)


def _display_name(file_id: str, paths: dict, filemeta: dict) -> Optional[str]:
    recorded = paths.get(file_id)
    if recorded:
        return recorded[0]
    return (filemeta.get(file_id) or {}).get("filename")


def _tag_counts(listed: list[tuple[str, str, str, float]], tags_map: dict, accept: float) -> list[dict[str, Any]]:
    """Accept/review counts per tag the listed suggestions would assign.

    A suggestion with several tags counts once under each. Most suggestions
    first, then by tag name, so it can be offered as a filter as it stands.
    """
    counts: dict[str, list[int]] = {}
    for _fid, _kind, source, sim in listed:
        for tag in tags_map.get(source, []):
            pair = counts.setdefault(tag, [0, 0])
            pair[0 if sim >= accept else 1] += 1
    rows = [{"tag": t, "accept": a, "review": r} for t, (a, r) in counts.items()]
    rows.sort(key=lambda row: (-(row["accept"] + row["review"]), row["tag"]))
    return rows


def compute_tag_suggestions(
    name: str,
    accept: Optional[float] = None,
    review: Optional[float] = None,
    kind: str = "any",
    limit: Optional[int] = None,
    tag: Optional[str] = None,
) -> dict[str, Any]:
    """Suggestions for the untagged files of an index, highest similarity first.

    See the module docstring for the method. *kind* restricts which untagged
    files are listed (``"part"``, ``"assembly"`` or ``"any"``); *limit* caps
    the list, and the summary always counts the whole population.

    *tag* keeps only the suggestions that would assign that tag (exact name).
    The summary's ``accept`` / ``review`` / ``returned`` / ``truncated`` then
    count that tag's suggestions; ``by_tag`` always counts every tag, so a
    client can offer the other tags while one is selected.

    Raises ``KeyError`` when the index does not exist, ``ValueError`` for
    thresholds in the wrong order, and ``tags.TagsFileError`` when tags.json
    cannot be read.
    """
    accept, review = resolve_thresholds(accept, review)
    kind = kind if kind in KINDS else "any"
    tag = tag or None
    entry, tags_map, filemeta = _cached_matches(name)

    listed: list[tuple[str, str, str, float]] = []
    below = 0
    for match in entry["matches"]:
        if kind != "any" and match[1] != kind:
            continue
        if match[3] >= review:
            listed.append(match)
        else:
            below += 1
    no_source = sum(1 for _f, k in entry["no_source"] if kind in ("any", k))
    listed.sort(key=lambda m: (-m[3], m[0]))
    by_tag = _tag_counts(listed, tags_map, accept)
    n_untagged = below + len(listed) + no_source
    if tag is not None:
        listed = [m for m in listed if tag in tags_map.get(m[2], [])]
    n_accept = sum(1 for m in listed if m[3] >= accept)
    total = len(listed)
    if limit is not None and limit >= 0:
        listed = listed[:limit]

    paths = upload_paths.paths_for(
        [m[0] for m in listed] + [m[2] for m in listed]
    )
    suggestions = [
        {
            "file_id": fid,
            "name": _display_name(fid, paths, filemeta),
            "kind": file_kind,
            "tags": list(tags_map.get(source, [])),
            "source_file_id": source,
            "source_name": _display_name(source, paths, filemeta),
            "similarity": round(sim, 6),
            "status": "accept" if sim >= accept else "review",
        }
        for fid, file_kind, source, sim in listed
    ]
    profile = score_profile.current_profile()
    return {
        "index": name,
        "profile": profile["name"],
        "accept": accept,
        "review": review,
        "kind": kind,
        "tag": tag,
        "summary": {
            "untagged": n_untagged,
            "tagged": sum(n for k, n in entry["tagged"].items() if kind in ("any", k)),
            "accept": n_accept,
            "review": total - n_accept,
            "below_review": below,
            "no_source": no_source,
            "returned": len(suggestions),
            "truncated": len(suggestions) < total,
            "by_tag": by_tag,
        },
        "suggestions": suggestions,
    }
