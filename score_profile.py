"""Score profiles: default similarity thresholds that follow the loaded checkpoint.

Different embedding checkpoints put cosine similarity on very different scales.
HOOPS AI 1.2's SIGNAL v3 (``HOOPS_Embeddings_SIGNAL_v3.ckpt``) ranks parts at
least as well as 1.1's v2 (``..._SIGNAL-preview.ckpt``) -- measured on 4,572
tagged single parts of tmcad: P@10 0.797 -> 0.831, mAP 0.559 -> 0.633 -- but its
scores are far lower: the median similarity between parts of DIFFERENT kinds is
0.497 under v2 and 0.033 under v3. A threshold tuned for one checkpoint is
therefore meaningless for the other, so every default threshold the server and
its clients use is looked up here, from the profile of the checkpoint in use.

Two profiles, named as in hoops_ai_qt_sandbox (46b37d0):

* ``v3``     -- the checkpoint file name contains ``SIGNAL_v3`` (any case).
* ``legacy`` -- anything else (v2 / SIGNAL-preview / an unrecognised file), and
  also when no checkpoint can be resolved, which keeps the values this server
  used before profiles existed.

The profile is chosen once per process: the checkpoint cannot change without a
restart (the encoder is a process-wide singleton). A loaded encoder's own
checkpoint always wins over the resolved name, because that is what actually
produced the vectors being scored.

Only defaults live here. A value a caller passes explicitly is always used as
given.
"""

import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROFILE_V3 = "v3"
PROFILE_LEGACY = "legacy"
_V3_MARKER = "signal_v3"

# Part-to-part cosine thresholds mapped from v2 to v3 by rank: each pair keeps
# the same top share of ALL part pairs of the 4,572 tagged single parts of tmcad
# (i.e. a v2 threshold and its v3 value pass the same fraction of pairs).
# (1.0, 1.0) is added as the upper anchor: an identical shape scores 1 in both.
V2_TO_V3_PAIR_COSINE = (
    (0.60, 0.12),
    (0.70, 0.23),
    (0.75, 0.31),
    (0.80, 0.42),
    (0.85, 0.59),
    (0.90, 0.80),
    (0.92, 0.87),
    (0.95, 0.93),
    (1.00, 1.00),
)


def v2_to_v3_pair_cosine(value: float) -> float:
    """Map a v2 part-to-part cosine threshold to v3 by the table above.

    Values between two rows are interpolated linearly. Below 0.60 the mapping
    was not measured, so it is refused rather than extrapolated.
    """
    v = float(value)
    table = V2_TO_V3_PAIR_COSINE
    if not table[0][0] <= v <= table[-1][0]:
        raise ValueError(
            f"{v} is outside the measured v2 range {table[0][0]}..{table[-1][0]}."
        )
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= v <= x1:
            return y0 + (y1 - y0) * (v - x0) / (x1 - x0)
    return table[-1][1]  # pragma: no cover - the range check makes this unreachable


def v2_to_v3_cohesion(value: float) -> float:
    """Estimate the v3 value of a v2 cohesion threshold (UNMEASURED).

    Cohesion is the mean cosine of each member to its group's centroid, over
    L2-normalised vectors. For such vectors that mean equals ``|m|`` (the norm
    of the mean vector), and ``|m|^2`` is the mean of all member-pair cosines
    with self-pairs included: ``1/n + (1 - 1/n) * mean_pair_cosine``. For the
    large groups that make a catalogue entry the ``1/n`` term is negligible, so
    cohesion ~ sqrt(mean pair cosine). This squares the v2 threshold, maps the
    pair cosine with :func:`v2_to_v3_pair_cosine` and takes the root again.

    Approximate twice over: the table maps individual pairs by rank, and the
    mean of a group's pairs does not map exactly as one pair does. It is a
    provisional value until cohesion is measured under v3.
    """
    return math.sqrt(v2_to_v3_pair_cosine(float(value) ** 2))


# The defaults each profile supplies. Keys are the API field names.
#
# * part_search_min / part_search_default -- the client's Min similarity range
#   floor and starting value for part search (part-to-part cosine). v3 values
#   are straight from the table (0.60 -> 0.12, 0.75 -> 0.31).
# * assembly_search_min / assembly_search_default -- the same for assembly
#   search, whose score is a blend of matched-body geometry and bag-of-parts
#   composition, not a cosine. v3 assembly scores have not been measured; the
#   floor drops to 0.0 so nothing is hidden, and the start uses the part value
#   (both as hoops_ai_qt_sandbox does).
# * assembly_sim_thresh -- the body-to-body cosine a pair must reach to be
#   matched by the assembly matcher: a pair cosine, so 0.80 -> 0.42 by the table.
# * catalogue_threshold -- the cohesion a tree node needs to stand as a family.
#   Not a pair cosine; see v2_to_v3_cohesion: 0.95 -> 0.8993, rounded to 0.90.
# * tag_suggest_accept / tag_suggest_review -- tag suggestions (tag_suggest.py):
#   the cosine between an untagged file's mean vector and its nearest tagged
#   file's. At or above accept a suggestion is pre-checked; from review up to
#   accept it is listed for review; below review it is not listed. MEASURED for
#   both profiles, not read off the table: leave-one-out over the tagged single
#   parts of tmcad-v12 (4,572 parts, 152 tags). v3: 98.5% correct at >= 0.85
#   (74% of parts), 92.7% at 0.80-0.85. v2: 98.9% at >= 0.94 (73% of parts),
#   about 98% at 0.92-0.94.
_PROFILES: dict[str, dict[str, Any]] = {
    PROFILE_LEGACY: {
        "label": "legacy (v2 / SIGNAL-preview / other)",
        "defaults": {
            "part_search_min": 0.60,
            "part_search_default": 0.75,
            "assembly_search_min": 0.40,
            "assembly_search_default": 0.75,
            "assembly_sim_thresh": 0.80,
            "catalogue_threshold": 0.95,
            "tag_suggest_accept": 0.94,
            "tag_suggest_review": 0.92,
        },
        "provisional": [],
    },
    PROFILE_V3: {
        "label": "SIGNAL v3",
        "defaults": {
            "part_search_min": 0.12,
            "part_search_default": 0.31,
            "assembly_search_min": 0.0,
            "assembly_search_default": 0.31,
            "assembly_sim_thresh": 0.42,
            "catalogue_threshold": 0.90,
            "tag_suggest_accept": 0.85,
            "tag_suggest_review": 0.80,
        },
        "provisional": [
            "assembly_search_min",
            "assembly_search_default",
            "catalogue_threshold",
        ],
    },
}

# One-element tuple once resolved: (checkpoint file name or None,). None until
# the first lookup. Failures are cached too, so a server without a checkpoint
# does not log the same resolution error on every request.
_resolved: Optional[tuple] = None


def profile_name_for_checkpoint(ckpt_name: Optional[str]) -> str:
    """``"v3"`` when the file name contains ``SIGNAL_v3`` (any case), else legacy."""
    if ckpt_name and _V3_MARKER in str(ckpt_name).lower():
        return PROFILE_V3
    return PROFILE_LEGACY


def _current_checkpoint_name() -> Optional[str]:
    """File name of the checkpoint in use, or None when none can be resolved."""
    global _resolved
    import embeddings

    loaded = embeddings._embedder_ckpt_path
    if loaded is not None:
        return loaded.name
    if _resolved is None:
        try:
            name: Optional[str] = embeddings.resolve_checkpoint_path().name
        except Exception as exc:
            logger.warning(
                "[SCORE] No checkpoint could be resolved (%s); using the %s score profile.",
                exc, PROFILE_LEGACY,
            )
            name = None
        _resolved = (name,)
        logger.info(
            "[SCORE] Score profile: %s (checkpoint %s).",
            profile_name_for_checkpoint(name), name or "unresolved",
        )
    return _resolved[0]


def profile(name: str) -> dict[str, Any]:
    """The named profile as a fresh dict: name, label, defaults, provisional."""
    spec = _PROFILES[name]
    return {
        "name": name,
        "label": spec["label"],
        "defaults": dict(spec["defaults"]),
        "provisional": list(spec["provisional"]),
    }


def current_profile() -> dict[str, Any]:
    """The profile of the checkpoint in use (legacy when none resolves)."""
    return profile(profile_name_for_checkpoint(_current_checkpoint_name()))


def default(key: str) -> float:
    """One default of the current profile, e.g. ``default("catalogue_threshold")``."""
    return float(current_profile()["defaults"][key])
