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

Per-tag thresholds (``thresholds="per_tag"``). One pair of thresholds does not
fit every tag: members of a simple tag (bolts, pins) are near-identical, so
their nearest member is close to 1.0, while members of a complex tag (brackets,
gears) can sit 0.6-0.85 from their nearest member. In this mode each tag's
thresholds are read off its own members: for every member, the cosine to the
nearest OTHER member of the same tag and kind. That is the same quantity a
suggestion's similarity is (an untagged file to its nearest tagged file), so
the two compare directly. *accept* is the tag's 10th percentile of that value
and *review* its minimum (never below ``PER_TAG_REVIEW_FLOOR``). A tag with
fewer than ``PER_TAG_MIN_MEMBERS`` members of the kind keeps the global pair.
Each suggestion also reports ``tag_rank``: the fraction of the tag's members
whose nearest member is less similar than this suggestion is to its source.
Cluster cohesion is not used: it measures distance to a centroid, which is
lower by construction and blurs a tag made of several distinct families.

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

# Per-tag thresholds (see the module docstring). A tag needs this many members
# of a kind before its own distribution is trusted; fewer, and the global
# thresholds apply. The floor keeps a tag with one stray member from listing
# everything.
PER_TAG_MIN_MEMBERS = 5
PER_TAG_ACCEPT_QUANTILE = 0.10
PER_TAG_REVIEW_FLOOR = 0.30
THRESHOLD_MODES = ("global", "per_tag")
# Float noise: identical shapes come out at 0.99999994 against a 1.0 quantile.
_EPS = 1e-6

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


def tag_stats(
    file_ids: list[str], agg, filemeta: dict, tags_map: dict[str, list[str]]
) -> dict[tuple[str, str], list[float]]:
    """Each tag's nearest-member similarities, per kind.

    Returns ``{(kind, tag): sorted [cosine of each member to its nearest other
    member]}`` for every tag with at least two members of that kind. A file
    with several tags is a member of each.
    """
    import numpy as np

    agg = np.asarray(agg, dtype=np.float32)
    members: dict[tuple[str, str], list[int]] = {}
    for i, f in enumerate(file_ids):
        for t in tags_map.get(f) or []:
            members.setdefault((_kind_of(filemeta, f), t), []).append(i)
    out: dict[tuple[str, str], list[float]] = {}
    for key, rows in members.items():
        if len(rows) < 2:
            continue
        g = agg[rows]
        nearest = np.full(len(rows), -1.0, dtype=np.float32)
        for start in range(0, len(rows), _BLOCK_ROWS):
            sims = g[start:start + _BLOCK_ROWS] @ g.T
            for r in range(sims.shape[0]):
                sims[r, start + r] = -1.0
            nearest[start:start + sims.shape[0]] = sims.max(axis=1)
        out[key] = sorted(float(x) for x in nearest)
    return out


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile of an ascending list (numpy's default)."""
    n = len(sorted_values)
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def per_tag_thresholds(
    stats: dict[tuple[str, str], list[float]], accept: float, review: float
) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(kind, tag): {accept, review, members, median, nearest}}`` for tags
    with enough members; the rest use the global *accept* / *review*."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, values in stats.items():
        n = len(values)
        if n < PER_TAG_MIN_MEMBERS:
            continue
        tag_accept = _quantile(values, PER_TAG_ACCEPT_QUANTILE)
        tag_review = min(max(values[0], PER_TAG_REVIEW_FLOOR), tag_accept)
        out[key] = {
            "accept": round(tag_accept, 4),
            "review": round(tag_review, 4),
            "members": n,
            "median": round(_quantile(values, 0.5), 4),
            "nearest": values,
        }
    return out


def _tag_rank(values: list[float], sim: float) -> float:
    """Fraction of members whose nearest member is less similar than *sim*."""
    import bisect

    return round(bisect.bisect_left(values, sim + _EPS) / len(values), 4)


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
            entry["tag_stats"] = tag_stats(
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


def _tag_counts(listed: list[dict[str, Any]], tags_map: dict, per_tag: Optional[dict] = None) -> list[dict[str, Any]]:
    """Accept/review counts per tag the listed suggestions would assign.

    A suggestion with several tags counts once under each, with its own
    status. Most suggestions first, then by tag name, so it can be offered as a
    filter as it stands. With *per_tag* (``{tag: thresholds}``), a tag's row
    also carries the thresholds it was judged by.
    """
    counts: dict[str, list[int]] = {}
    for row in listed:
        for tag in tags_map.get(row["source"], []):
            pair = counts.setdefault(tag, [0, 0])
            pair[0 if row["status"] == "accept" else 1] += 1
    rows = []
    for t, (a, r) in counts.items():
        item: dict[str, Any] = {"tag": t, "accept": a, "review": r}
        th = (per_tag or {}).get(t)
        if th is not None:
            item.update({
                "members": th["members"],
                "accept_threshold": th["accept"],
                "review_threshold": th["review"],
                "median": th["median"],
            })
        rows.append(item)
    rows.sort(key=lambda row: (-(row["accept"] + row["review"]), row["tag"]))
    return rows


def _reference(source_tags: list[str], kind: str, table: dict) -> Optional[tuple[str, dict]]:
    """The tag whose thresholds judge a suggestion: of the source's tags with
    their own thresholds, the one with the most members (ties: first listed)."""
    best = None
    for t in source_tags:
        th = table.get((kind, t))
        if th is not None and (best is None or th["members"] > best[1]["members"]):
            best = (t, th)
    return best


def compute_tag_suggestions(
    name: str,
    accept: Optional[float] = None,
    review: Optional[float] = None,
    kind: str = "any",
    limit: Optional[int] = None,
    tag: Optional[str] = None,
    thresholds: str = "global",
) -> dict[str, Any]:
    """Suggestions for the untagged files of an index, highest similarity first.

    See the module docstring for the method. *kind* restricts which untagged
    files are listed (``"part"``, ``"assembly"`` or ``"any"``); *limit* caps
    the list, and the summary always counts the whole population.

    *tag* keeps only the suggestions that would assign that tag (exact name).
    The summary's ``accept`` / ``review`` / ``returned`` / ``truncated`` then
    count that tag's suggestions; ``by_tag`` always counts every tag, so a
    client can offer the other tags while one is selected.

    *thresholds* is ``"global"`` (one accept/review pair for every tag, the
    behaviour before per-tag thresholds existed) or ``"per_tag"`` (each tag's
    own pair, from its members; *accept* / *review* then apply only to tags
    with too few members). Each suggestion reports the pair it was judged by.

    Raises ``KeyError`` when the index does not exist, ``ValueError`` for
    thresholds in the wrong order or an unknown mode, and
    ``tags.TagsFileError`` when tags.json cannot be read.
    """
    if thresholds not in THRESHOLD_MODES:
        raise ValueError(f"thresholds must be one of {', '.join(THRESHOLD_MODES)}.")
    accept, review = resolve_thresholds(accept, review)
    kind = kind if kind in KINDS else "any"
    tag = tag or None
    entry, tags_map, filemeta = _cached_matches(name)
    table = (
        per_tag_thresholds(entry.get("tag_stats") or {}, accept, review)
        if thresholds == "per_tag" else {}
    )

    # The tolerance only in per-tag mode, so "global" decides exactly as before.
    eps = _EPS if thresholds == "per_tag" else 0.0
    listed: list[dict[str, Any]] = []
    below = 0
    for fid, file_kind, source, sim in entry["matches"]:
        if kind != "any" and file_kind != kind:
            continue
        ref = _reference(tags_map.get(source, []), file_kind, table)
        if ref is None:
            row_accept, row_review, rank, origin = accept, review, None, "global"
        else:
            th = ref[1]
            row_accept, row_review = th["accept"], th["review"]
            rank, origin = _tag_rank(th["nearest"], sim), ref[0]
        if sim + eps < row_review:
            below += 1
            continue
        listed.append({
            "fid": fid, "kind": file_kind, "source": source, "sim": sim,
            "status": "accept" if sim + eps >= row_accept else "review",
            "accept": row_accept, "review": row_review,
            "rank": rank, "origin": origin,
        })
    no_source = sum(1 for _f, k in entry["no_source"] if kind in ("any", k))
    listed.sort(key=lambda m: (-m["sim"], m["fid"]))
    # by_tag's thresholds: the tag's own pair for the kind listed (parts first
    # when kind is "any", since tags with their own pair are nearly all parts).
    by_tag_th: dict[str, dict] = {}
    for (k, t), th in table.items():
        if kind in ("any", k) and (t not in by_tag_th or k == "part"):
            by_tag_th[t] = th
    by_tag = _tag_counts(listed, tags_map, by_tag_th)
    n_untagged = below + len(listed) + no_source
    if tag is not None:
        listed = [m for m in listed if tag in tags_map.get(m["source"], [])]
    n_accept = sum(1 for m in listed if m["status"] == "accept")
    total = len(listed)
    if limit is not None and limit >= 0:
        listed = listed[:limit]

    paths = upload_paths.paths_for(
        [m["fid"] for m in listed] + [m["source"] for m in listed]
    )
    suggestions = []
    for m in listed:
        row = {
            "file_id": m["fid"],
            "name": _display_name(m["fid"], paths, filemeta),
            "kind": m["kind"],
            "tags": list(tags_map.get(m["source"], [])),
            "source_file_id": m["source"],
            "source_name": _display_name(m["source"], paths, filemeta),
            "similarity": round(m["sim"], 6),
            "status": m["status"],
        }
        if thresholds == "per_tag":
            row.update({
                "accept_threshold": m["accept"],
                "review_threshold": m["review"],
                "thresholds_from": m["origin"],
                "tag_rank": m["rank"],
            })
        suggestions.append(row)
    profile = score_profile.current_profile()
    result = {
        "index": name,
        "profile": profile["name"],
        "accept": accept,
        "review": review,
        "kind": kind,
        "tag": tag,
        "thresholds": thresholds,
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
    if thresholds == "per_tag":
        result["per_tag"] = {
            "min_members": PER_TAG_MIN_MEMBERS,
            "accept_quantile": PER_TAG_ACCEPT_QUANTILE,
            "review_floor": PER_TAG_REVIEW_FLOOR,
        }
    return result
