"""MCP server that drives the HOOPS AI similarity search server.

Runs in its own light environment (``mcp``, ``httpx`` and ``Pillow`` for
thumbnail sheets) and talks to the
similarity server over HTTP. It never imports HOOPS AI. When the similarity
server is not running it can start ``main.py`` itself (see ``ensure_server``).

Configuration comes from environment variables; see ``load_config``.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlparse

import httpx
from mcp.server.fastmcp import FastMCP, Image

HERE = Path(__file__).resolve().parent

# Output limits: most tools answer with a few KB; search_similar with a large k
# is the exception (summary_only keeps it small).
MAX_FILES_COMPARE = 20
MAX_PAIRS = 100
MAX_LIST = 100
MAX_SEARCH_K = 500
# Widest unfiltered shortlist an untagged-only search asks for.
SEARCH_FETCH_MAX = 5000
MAX_IDS_PER_CALL = 500
MAX_REGISTER_FILES = 500
MAX_VARIANTS = 19
# Tool calls should return within about a minute; heavy work is a job.
DEFAULT_TIMEOUT = 50.0
PAGE = 2000
REPORT_CHARS = 6000
# In-process caches. The parts listing is shared with other clients, so it
# lives briefly; maps, trees and catalogues depend on the embeddings and live
# longer. Tag edits made through this process patch or drop them at once.
PARTS_TTL = 300.0
MAP_TTL = 1800.0
SUGGEST_TTL = 300.0
CACHE_ENTRIES = 8
SUGGEST_FETCH = 100000

# Mirrors storage.CAD_ALLOWED_EXTENSIONS of the similarity server. It is only
# used to pick CAD files out of a folder; the server remains the authority.
CAD_EXTENSIONS = frozenset({
    ".3ds", ".3mf", ".3dxml", ".sat", ".sab", ".dgn", ".dwg", ".dxf", ".dwf",
    ".dwfx", ".model", ".dlv", ".exp", ".session", ".catpart", ".catproduct",
    ".catshape", ".catdrawing", ".cgr", ".dae", ".prt", ".neu", ".asm", ".xas",
    ".xpr", ".fbx", ".gltf", ".glb", ".arc", ".unv", ".mf1", ".pkg", ".ifc",
    ".ifczip", ".igs", ".iges", ".ipt", ".iam", ".jt", ".kmz", ".nwd", ".prc",
    ".x_t", ".xmt", ".x_b", ".xmt_txt", ".rvt", ".3dm", ".stp", ".step",
    ".stpz", ".stl", ".par", ".pwd", ".psm", ".sldprt", ".sldasm", ".sldfpp",
    ".u3d", ".vda", ".wrl", ".vrml", ".obj", ".xv3", ".xv0", ".hsf",
})

mcp = FastMCP("hoops-ai-similarity")


class SimError(RuntimeError):
    """A short, user-facing failure message."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    url: str = "http://127.0.0.1:8000"
    repo: Path = HERE.parent
    python: Optional[str] = None
    autostart: bool = True
    startup_timeout: float = 180.0
    work_dir: Path = HERE / "work"
    logs_dir: Path = HERE / "logs"
    state_dir: Path = HERE / ".state"

    @property
    def port(self) -> int:
        return urlparse(self.url).port or 8000

    @property
    def is_local(self) -> bool:
        return (urlparse(self.url).hostname or "") in ("127.0.0.1", "localhost", "::1")

    @property
    def state_file(self) -> Path:
        return self.state_dir / "server.json"


def load_config(env: Optional[dict] = None) -> Config:
    env = os.environ if env is None else env
    cfg = Config()
    cfg.url = (env.get("HOOPS_SIM_URL") or cfg.url).rstrip("/")
    if env.get("HOOPS_SIM_REPO"):
        cfg.repo = Path(env["HOOPS_SIM_REPO"])
    cfg.python = env.get("HOOPS_SIM_PYTHON") or None
    cfg.autostart = (env.get("HOOPS_SIM_AUTOSTART", "1").strip().lower()
                     not in ("0", "false", "no", "off"))
    try:
        cfg.startup_timeout = float(env.get("HOOPS_SIM_STARTUP_TIMEOUT") or 180)
    except ValueError:
        pass
    if env.get("HOOPS_SIM_WORK_DIR"):
        cfg.work_dir = Path(env["HOOPS_SIM_WORK_DIR"])
    return cfg


CONFIG = load_config()

# Test seams: a transport for httpx, the process launcher and the sleeper.
_transport: Optional[httpx.BaseTransport] = None
_popen = subprocess.Popen
_sleep = time.sleep


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(base_url=CONFIG.url, timeout=timeout, transport=_transport)


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        detail = body.get("detail", body) if isinstance(body, dict) else body
    except ValueError:
        detail = resp.text
    return str(detail)[:300]


def _http(method: str, path: str, *, timeout: float = DEFAULT_TIMEOUT, **kw) -> httpx.Response:
    """One request without the server check; raises SimError on any failure."""
    try:
        with _client(timeout) as c:
            resp = c.request(method, path, **kw)
    except httpx.TimeoutException as exc:
        raise SimError(f"Timed out calling {method} {path}") from exc
    except httpx.RequestError as exc:
        raise SimError(f"Network error calling {path}: {exc}") from exc
    if resp.status_code >= 400:
        raise SimError(f"HTTP {resp.status_code} from {path}: {_detail(resp)}")
    return resp


def api(method: str, path: str, *, timeout: float = DEFAULT_TIMEOUT, **kw) -> Any:
    """Check the server is up (starting it if allowed), then return the JSON."""
    ensure_server()
    return _http(method, path, timeout=timeout, **kw).json()


# ---------------------------------------------------------------------------
# Server management
# ---------------------------------------------------------------------------


def _alive() -> bool:
    try:
        with _client(3.0) as c:
            return c.get("/similarity/index/list").status_code == 200
    except httpx.HTTPError:
        return False


def _read_state() -> Optional[dict]:
    try:
        return json.loads(CONFIG.state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _launch() -> tuple:
    """Start ``main.py`` directly (not through a wrapper) and record its PID.

    main.py opts itself and its embedding workers out of Windows EcoQoS at
    import time, so it has to be the process that is started.
    """
    main_py = CONFIG.repo / "main.py"
    if not main_py.is_file():
        raise SimError(f"main.py not found in HOOPS_SIM_REPO ({CONFIG.repo}).")
    CONFIG.logs_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.state_dir.mkdir(parents=True, exist_ok=True)
    log_path = CONFIG.logs_dir / f"server_{datetime.now():%Y%m%d_%H%M%S}.log"
    cmd = [CONFIG.python, str(main_py), "--host", "127.0.0.1", "--port", str(CONFIG.port)]
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    else:
        kwargs["start_new_session"] = True
    with open(log_path, "ab") as log:
        proc = _popen(cmd, cwd=str(CONFIG.repo), stdin=subprocess.DEVNULL,
                      stdout=log, stderr=subprocess.STDOUT, **kwargs)
    CONFIG.state_file.write_text(
        json.dumps({"pid": proc.pid, "url": CONFIG.url, "log": str(log_path),
                    "started_at": datetime.now().isoformat(timespec="seconds")}),
        encoding="utf-8")
    return proc, log_path


def ensure_server() -> None:
    """Return once the similarity server answers; start it when allowed."""
    if _alive():
        return
    if not CONFIG.autostart:
        raise SimError(f"The similarity server is not running at {CONFIG.url} "
                       "and HOOPS_SIM_AUTOSTART is off.")
    if not CONFIG.python:
        raise SimError(f"The similarity server is not running at {CONFIG.url}. "
                       "Set HOOPS_SIM_PYTHON to enable automatic start.")
    if not CONFIG.is_local:
        raise SimError(f"The similarity server at {CONFIG.url} is not running and "
                       "cannot be started automatically (the URL is not local).")
    proc, log_path = _launch()
    deadline = time.monotonic() + CONFIG.startup_timeout
    while time.monotonic() < deadline:
        if _alive():
            return
        if proc.poll() is not None:
            raise SimError(f"The server exited with code {proc.returncode} while "
                           f"starting. See {log_path}")
        _sleep(2.0)
    raise SimError(f"The server did not answer within {CONFIG.startup_timeout:g} s. "
                   f"It may still be starting. See {log_path}")


@mcp.tool()
def server_status() -> dict:
    """Report whether the similarity server answers, and what MCP started."""
    out: dict = {"url": CONFIG.url, "running": _alive()}
    state = _read_state()
    if state:
        out["started_by_mcp"] = {"pid": state.get("pid"), "log": state.get("log")}
    return out


@mcp.tool()
def start_server() -> dict:
    """Start the similarity server if it is not already running."""
    was_running = _alive()
    try:
        ensure_server()
    except SimError as exc:
        return {"running": False, "error": str(exc)}
    out = {"url": CONFIG.url, "running": True, "already_running": was_running}
    state = _read_state()
    if state and not was_running:
        out.update(pid=state.get("pid"), log=state.get("log"))
    return out


def _kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


@mcp.tool()
def stop_server() -> dict:
    """Stop the server, but only one that this MCP server started itself."""
    state = _read_state()
    if not state or not state.get("pid"):
        return {"stopped": False,
                "message": "No server started by this MCP server is recorded. "
                           "A server started another way is left running."}
    if not _alive():
        CONFIG.state_file.unlink(missing_ok=True)
        return {"stopped": False, "message": "The recorded server is not running; "
                                             "the stale record was removed."}
    _kill_tree(int(state["pid"]))
    CONFIG.state_file.unlink(missing_ok=True)
    return {"stopped": True, "pid": state["pid"]}


# ---------------------------------------------------------------------------
# STEP transforms
# ---------------------------------------------------------------------------


def _real(x: float) -> str:
    s = repr(float(x))
    if "e" in s:
        mant, exp = s.split("e")
        s = f"{mant if '.' in mant else mant + '.'}E{exp}"
    return s


def _rotation(deg: float, axis: str):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return lambda x, y, z: (x, c * y - s * z, s * y + c * z)
    if axis == "y":
        return lambda x, y, z: (c * x + s * z, y, -s * x + c * z)
    return lambda x, y, z: (c * x - s * y, s * x + c * y, z)


def transform_step_text(text: str, translate=(0.0, 0.0, 0.0), rotate_deg: float = 0.0,
                        axis: str = "z") -> tuple:
    """Rotate about an axis through the origin, then translate.

    Only 3-coordinate CARTESIAN_POINTs move and only 3-component DIRECTIONs
    turn. Two-coordinate points (pcurves in parameter space) are left alone.
    Returns ``(text, points_changed, points_kept, directions_changed)``.
    """
    rot = _rotation(rotate_deg, axis)
    tx, ty, tz = (float(v) for v in translate)
    counts = {"p": 0, "k": 0, "d": 0}

    def make(kind: str, moves: bool):
        pat = re.compile(r"\b(" + kind + r"\s*\(\s*'[^']*'\s*,\s*\()([^()]*)(\))", re.S)

        def rep(m):
            vals = [v.strip() for v in m.group(2).split(",")]
            if len(vals) != 3:
                counts["k"] += moves
                return m.group(0)
            x, y, z = rot(*(float(v) for v in vals))
            if moves:
                x, y, z = x + tx, y + ty, z + tz
                counts["p"] += 1
            else:
                counts["d"] += 1
            return f"{m.group(1)} {_real(x)}, {_real(y)}, {_real(z)} {m.group(3)}"

        return pat, rep

    out = text
    for kind, moves in (("CARTESIAN_POINT", True), ("DIRECTION", False)):
        pat, rep = make(kind, moves)
        out = pat.sub(rep, out)
    return out, counts["p"], counts["k"], counts["d"]


def _num(v: float) -> str:
    return f"{v:g}".replace("-", "m").replace(".", "p")


def make_copy(path: str, translate=(0, 0, 0), rotate_deg: float = 0.0,
              axis: str = "z") -> Path:
    src = Path(path)
    if src.suffix.lower() not in (".stp", ".step"):
        raise SimError("Only .stp / .step files can be transformed.")
    if not src.is_file():
        raise SimError(f"File not found: {src}")
    if axis not in ("x", "y", "z"):
        raise SimError("axis must be 'x', 'y' or 'z'.")
    if len(translate) != 3:
        raise SimError("translate must have three numbers.")
    parts = []
    if any(float(v) for v in translate):
        parts.append("t" + "_".join(_num(float(v)) for v in translate))
    if rotate_deg:
        parts.append(f"r{_num(float(rotate_deg))}{axis}")
    tag = "__".join(parts) or "copy"
    text = src.read_bytes().decode("latin-1")
    out, *_ = transform_step_text(text, translate, float(rotate_deg), axis)
    CONFIG.work_dir.mkdir(parents=True, exist_ok=True)
    dst = CONFIG.work_dir / f"{src.stem}__{tag}{src.suffix}"
    dst.write_bytes(out.encode("latin-1"))
    return dst


@mcp.tool()
def make_transformed_copy(path: str, translate: list[float] = [0, 0, 0],
                          rotate_deg: float = 0, axis: str = "z") -> dict:
    """Write a translated / rotated copy of a STEP file into the work folder.

    Rotation is about an axis (x, y or z) through the origin and happens
    before the translation. Only .stp / .step files are accepted.
    """
    try:
        dst = make_copy(path, translate, rotate_deg, axis)
    except SimError as exc:
        return {"error": str(exc)}
    return {"path": str(dst)}


# ---------------------------------------------------------------------------
# Verification tools
# ---------------------------------------------------------------------------


def upload_path(path: str, timeout: float = DEFAULT_TIMEOUT) -> tuple:
    """Register a file that is on the server machine; return (file_id, filename)."""
    data = api("POST", "/files/upload-from-path", params={"file_path": path},
               timeout=timeout)
    files = data.get("files") or []
    if not files:
        errs = data.get("errors") or []
        raise SimError(f"Upload failed for {path}: {str(errs)[:200]}")
    return files[0]["file_id"], files[0].get("filename") or Path(path).name


def _compare(ids: list, timeout: float) -> dict:
    return api("POST", "/similarity/compare", params={"file_ids": ",".join(ids)},
               timeout=max(timeout, 1.0))


def _score_profile() -> Optional[dict]:
    """The score profile of the server's checkpoint, or None when unknown.

    Similarity scores are on a checkpoint-dependent scale: under SIGNAL v3
    (HOOPS AI 1.2) two parts of different kinds score around 0.03 and 0.31 is
    the default "similar" line, where v2 put them around 0.50 and 0.75. The
    server reports which scale it uses (GET /client-config); it is attached to
    every result that carries scores so the numbers can be read correctly.
    Not cached, because the server may be restarted with another checkpoint.
    Call only after a request has already confirmed the server is up. An
    older server without the field, or any failure, gives None.
    """
    try:
        cfg = _http("GET", "/client-config", timeout=10.0).json()
    except (SimError, ValueError):
        return None
    prof = cfg.get("score_profile") if isinstance(cfg, dict) else None
    if not isinstance(prof, dict) or not isinstance(prof.get("defaults"), dict):
        return None
    return {"name": prof.get("name"), "defaults": prof["defaults"],
            "provisional": list(prof.get("provisional") or [])}


def _with_profile(result: dict) -> dict:
    prof = _score_profile()
    if prof is not None:
        result["score_profile"] = prof
    return result


def _summarise_pairs(data: dict) -> dict:
    names = [f["filename"] for f in data.get("files", [])]
    pairs = sorted(data.get("pairs", []), key=lambda p: -p["score"])
    out = [{"a": names[p["a"]], "b": names[p["b"]], "score": round(p["score"], 4)}
           for p in pairs[:MAX_PAIRS]]
    res: dict = {"files": names, "pairs": out, "total_pairs": len(pairs),
                 "truncated": len(pairs) > MAX_PAIRS}
    if data.get("errors"):
        res["errors"] = [str(e)[:200] for e in data["errors"][:5]]
    return res


@mcp.tool()
def compare_parts(paths: list[str], timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Compare CAD files (paths on the server machine) by embedding similarity.

    Returns the pairs, highest similarity first, and ``score_profile``: the
    checkpoint's score scale and default thresholds (``part_search_default``
    is the usual "similar" line for a pair). Returns what it has, with
    ``timed_out`` set, when ``timeout`` seconds pass first.
    """
    if not 2 <= len(paths) <= MAX_FILES_COMPARE:
        return {"error": f"Give between 2 and {MAX_FILES_COMPARE} files."}
    deadline = time.monotonic() + timeout
    ids: list = []
    try:
        for p in paths:
            if time.monotonic() >= deadline:
                return {"timed_out": True, "uploaded": len(ids), "requested": len(paths)}
            ids.append(upload_path(p, deadline - time.monotonic())[0])
        data = _compare(ids, deadline - time.monotonic())
    except SimError as exc:
        if "Timed out" in str(exc):
            return {"timed_out": True, "uploaded": len(ids), "requested": len(paths)}
        return {"error": str(exc)}
    return _with_profile(_summarise_pairs(data))


@mcp.tool()
def embed_part(path: str, include_vector: bool = False) -> dict:
    """Embed one CAD file and return the model, dimension and body count.

    The embed endpoint reports no oriented bounding box; the vector is
    returned only when ``include_vector`` is true.
    """
    try:
        fid, name = upload_path(path)
        data = api("POST", "/similarity/embed",
                   params={"file_id": fid, "include_vector": str(include_vector).lower()})
    except SimError as exc:
        return {"error": str(exc)}
    out = {k: data.get(k) for k in ("filename", "model_name", "dim", "num_bodies", "cached")}
    out["filename"] = out["filename"] or name
    if include_vector and data.get("vector") is not None:
        out["vector"] = [round(v, 6) for v in data["vector"]]
    return out


@mcp.tool()
def translation_stability(path: str, shifts: list[list[float]] = [[1, 0, 0], [50, 0, 0], [0, 50, 0], [0, 0, 50]],
                          rotations_deg: list[float] = [],
                          timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Score the original STEP file against shifted / rotated (about z) copies."""
    variants = [("shift " + ",".join(f"{v:g}" for v in s), {"translate": s}) for s in shifts]
    variants += [(f"rotate {r:g} deg z", {"rotate_deg": r}) for r in rotations_deg]
    if not variants or len(variants) > MAX_VARIANTS:
        return {"error": f"Give between 1 and {MAX_VARIANTS} shifts and rotations in total."}
    deadline = time.monotonic() + timeout
    rows: list = []
    try:
        copies = [make_copy(path, **kw) for _, kw in variants]
        ids = [upload_path(path, deadline - time.monotonic())[0]]
        for c in copies:
            if time.monotonic() >= deadline:
                return {"timed_out": True, "uploaded": len(ids) - 1, "variants": len(copies)}
            ids.append(upload_path(str(c), deadline - time.monotonic())[0])
        data = _compare(ids, deadline - time.monotonic())
    except SimError as exc:
        if "Timed out" in str(exc):
            return {"timed_out": True, "variants": len(variants)}
        return {"error": str(exc)}
    score = {}
    for p in data.get("pairs", []):
        if p["a"] == 0:
            score[p["b"]] = p["score"]
        elif p["b"] == 0:
            score[p["a"]] = p["score"]
    for i, (label, _) in enumerate(variants, start=1):
        s = score.get(i)
        rows.append({"variant": label, "score": None if s is None else round(s, 4)})
    return {"file": Path(path).name, "scores": rows}


# ---------------------------------------------------------------------------
# Index search
# ---------------------------------------------------------------------------


def _ix(index: str) -> str:
    return f"/similarity/index/{quote(index, safe='')}"


def _limited(limit: int) -> int:
    return max(1, min(int(limit), MAX_LIST))


@mcp.tool()
def list_indexes() -> dict:
    """List the indexes with their part counts."""
    try:
        items = api("GET", "/similarity/index/list")
    except SimError as exc:
        return {"error": str(exc)}
    out = [{"name": i["name"], "count": i.get("count"), "last_modified": i.get("last_modified")}
           for i in items[:MAX_LIST]]
    return {"indexes": out, "total": len(items), "has_more": len(items) > MAX_LIST}


@mcp.tool()
def index_stats(index: str) -> dict:
    """File, body and assembly counts of one index."""
    try:
        return api("GET", f"{_ix(index)}/stats")
    except SimError as exc:
        return {"error": str(exc)}


@mcp.tool()
def model_consistency(index: str) -> dict:
    """Check whether an index was built with the current checkpoint and HOOPS AI version.

    The first call after the server starts hashes the checkpoint and can be slow.
    """
    try:
        d = api("GET", f"{_ix(index)}/model-consistency", timeout=120)
    except SimError as exc:
        return {"error": str(exc)}
    return {
        "index": index,
        "status": d.get("status"),
        "sdk_status": d.get("sdk_status"),
        "current_ckpt_sha256": str(d.get("current_ckpt_sha256") or "")[:12],
        "current_hoops_ai_version": d.get("current_hoops_ai_version"),
        "total_files": d.get("total_files"),
        "matching_files": d.get("matching_files"),
        "mismatching_files": d.get("mismatching_files"),
        "unknown_files": d.get("unknown_files"),
        "sdk_matching_files": d.get("sdk_matching_files"),
        "sdk_mismatching_files": d.get("sdk_mismatching_files"),
        "sdk_unknown_files": d.get("sdk_unknown_files"),
    }


def _tagged_ids(index: str) -> Optional[set]:
    """Ids of the parts carrying a tag, from the cached listing; None if unreadable."""
    try:
        return {pid for pid, it in _parts_index(index).items() if it.get("tags")}
    except (SimError, AttributeError, KeyError, TypeError):
        return None


def _search_hits(index: str, fid: str, k: int, mode: str, kind: str,
                 untagged_only: bool) -> list:
    route = "search" if mode == "part" else "search-assembly"
    params: dict = {"file_id": fid}
    if kind != "any":
        params["kind"] = kind
    tagged = _tagged_ids(index) if untagged_only else None
    if untagged_only and tagged is None:
        params["tagged"] = False
    if tagged is None:
        params["top_k"] = k
        return api("POST", f"{_ix(index)}/{route}", params=params).get("hits", [])[:k]
    # The server's tag filter over-fetches at most 200 candidates
    # (index_registry._TAG_FILTER_OVERFETCH_MAX), so tagged=false can never
    # return more than 200 hits. Rank unfiltered instead and drop tagged parts
    # here, widening the shortlist until k untagged hits are found, the ranking
    # runs out, or every tagged part could have been skipped.
    ceiling = min(k + len(tagged), SEARCH_FETCH_MAX)
    fetch = min(max(2 * k, k + 50), ceiling)
    while True:
        params["top_k"] = fetch
        hits = api("POST", f"{_ix(index)}/{route}", params=params).get("hits", [])
        kept = [h for h in hits if h.get("id") not in tagged]
        if len(kept) >= k or len(hits) < fetch or fetch >= ceiling:
            return kept[:k]
        fetch = min(fetch * 2, ceiling)


def _known_tags(index: str) -> dict:
    """{part_id: tags} from the cached listing; empty when it cannot be read."""
    try:
        return {pid: list(it.get("tags") or []) for pid, it in _parts_index(index).items()}
    except (SimError, AttributeError, KeyError, TypeError):
        return {}


def _score_range(scores: list) -> dict:
    if not scores:
        return {"min": None, "max": None}
    return {"min": round(min(scores), 4), "max": round(max(scores), 4)}


@mcp.tool()
def search_similar(index: str, path: Optional[str] = None, part_id: Optional[str] = None,
                   k: int = 20, mode: str = "part", min_score: Optional[float] = None,
                   untagged_only: bool = False, kind: str = "any",
                   summary_only: bool = False) -> dict:
    """Find parts (mode "part") or assemblies (mode "assembly") similar to a query.

    Give either ``path`` (a file on the server machine) or ``part_id``. The
    server applies its checkpoint's default thresholds; ``score_profile`` in
    the result tells how to read the scores (``part_search_default`` /
    ``assembly_search_default`` is the usual "similar" line).

    ``k`` is at most 500. ``min_score`` drops hits scoring below it.
    ``untagged_only`` keeps hits without any tag: the ranking is read without
    a filter and tagged parts are skipped here, so up to ``k`` untagged hits
    come back even when many better-ranked parts are tagged (the server's own
    tagged=false filter stops at 200 candidates). ``kind`` ("any", "part",
    "assembly") filters hits in mode "part". Each hit carries its ``tags``.
    ``summary_only`` returns no hits, only ``count``, ``score`` (min, max,
    median) and ``tags`` (hits per tag) with ``untagged`` -- use it to size a
    neighbourhood before ``tag_search_results``.
    """
    if bool(path) == bool(part_id):
        return {"error": "Give exactly one of path or part_id."}
    if mode not in ("part", "assembly"):
        return {"error": "mode must be 'part' or 'assembly'."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'any', 'part' or 'assembly'."}
    if kind != "any" and mode == "assembly":
        return {"error": "kind applies to mode 'part' only."}
    k = max(1, min(int(k), MAX_SEARCH_K))
    try:
        fid = part_id or upload_path(path)[0]
        raw = _search_hits(index, fid, k, mode, kind, untagged_only)
    except SimError as exc:
        return {"error": str(exc)}
    if min_score is not None:
        raw = [h for h in raw if h["score"] >= float(min_score)]
    known = _known_tags(index) if raw else {}
    hits = []
    for h in raw:
        row = {"part_id": h["id"], "filename": (h.get("metadata") or {}).get("filename"),
               "score": round(h["score"], 4), "tags": known.get(h["id"], [])}
        if mode == "assembly":
            row["coverage"] = round(h.get("coverage", 0.0), 4)
        hits.append(row)
    if summary_only:
        scores = sorted(h["score"] for h in raw)
        tags, untagged = _tag_counts(h["tags"] for h in hits)
        median = None
        if scores:
            mid = len(scores) // 2
            median = scores[mid] if len(scores) % 2 else (scores[mid - 1] + scores[mid]) / 2
        return _with_profile({
            "count": len(hits),
            "score": {**_score_range(scores),
                      "median": None if median is None else round(median, 4)},
            "tags": tags[:MAX_LIST], "untagged": untagged})
    return _with_profile({"hits": hits, "count": len(hits)})


def _part_row(it: dict, include_paths: bool = False) -> dict:
    row = {"part_id": it["id"], "filename": it.get("filename"), "kind": it.get("kind"),
           "bodies": it.get("bodies"), "tags": it.get("tags") or []}
    if include_paths:
        row["paths"] = it.get("paths") or []
    return row


# -- caches ------------------------------------------------------------------

# index -> (stamp, {part_id: listing item with paths})
_parts_cache: dict = {}
# (index, *args) -> (stamp, compact response)
_map_cache: dict = {}
_tree_cache: dict = {}
_catalogue_cache: dict = {}
_suggest_cache: dict = {}


def _cache_get(cache: dict, key, ttl: float):
    hit = cache.get(key)
    if hit is not None and time.monotonic() - hit[0] < ttl:
        return hit[1]
    cache.pop(key, None)
    return None


def _cache_put(cache: dict, key, value):
    cache.pop(key, None)
    cache[key] = (time.monotonic(), value)
    while len(cache) > CACHE_ENTRIES:
        cache.pop(next(iter(cache)))
    return value


def _parts_index(index: str, refresh: bool = False) -> dict:
    """{part_id: listing item} of the whole index, cached for PARTS_TTL."""
    if not refresh:
        hit = _cache_get(_parts_cache, index, PARTS_TTL)
        if hit is not None:
            return hit
    found, done = _scan_parts(index, lambda i: True, {"include_paths": True},
                              time.monotonic() + DEFAULT_TIMEOUT)
    if not done:
        raise SimError(f"Listing index '{index}' did not finish in time; try again.")
    return _cache_put(_parts_cache, index, {i["id"]: i for i in found})


def _patch_tags(index: str, part_ids, op) -> None:
    """Apply ``op(tags) -> tags`` to cached copies after a tag edit.

    The parts listing and the map points carry tags and are patched in place.
    Suggestions and catalogues are derived from the tags, so they are dropped.
    """
    ids = set(part_ids)
    hit = _parts_cache.get(index)
    if hit is not None:
        for pid in ids:
            item = hit[1].get(pid)
            if item is not None:
                item["tags"] = op(list(item.get("tags") or []))
    for key, (_, data) in _map_cache.items():
        if key[0] == index:
            for p in data["points"]:
                if p["file_id"] in ids:
                    p["tags"] = op(list(p.get("tags") or []))
    for cache in (_suggest_cache, _catalogue_cache):
        for key in [k for k in cache if k[0] == index]:
            del cache[key]


def _scan_parts(index: str, match, extra: dict, deadline: float) -> tuple:
    """Page through the listing; return (matches, finished)."""
    found, offset = [], 0
    while True:
        if time.monotonic() >= deadline:
            return found, False
        page = api("GET", f"{_ix(index)}/parts", timeout=max(deadline - time.monotonic(), 1.0),
                   params={"offset": offset, "limit": PAGE, **extra})
        items = page.get("items", [])
        found.extend(i for i in items if match(i))
        offset += len(items)
        if not items or offset >= page.get("total", 0):
            return found, True


@mcp.tool()
def list_parts(index: str, tag: Optional[str] = None, filename: Optional[str] = None,
               limit: int = 50, offset: int = 0, kind: Optional[str] = None,
               tagged: Optional[bool] = None, include_paths: bool = False) -> dict:
    """List registered parts, optionally filtered by tag and by file name text.

    ``kind`` ("part" or "assembly") and ``tagged`` (true = only tagged, false =
    only untagged) filter on the server. ``include_paths`` adds each part's
    upload paths (``paths``, e.g. "gear/136.stp"). Page with ``offset`` while
    ``has_more`` is true; at most 100 rows per call.
    """
    limit, offset = _limited(limit), max(0, int(offset))
    if kind not in (None, "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or omitted."}
    extra: dict = {"tags": tag} if tag else {}
    if kind:
        extra["kind"] = kind
    if tagged is not None:
        extra["tagged"] = bool(tagged)
    if include_paths:
        extra["include_paths"] = True
    try:
        if not filename:
            page = api("GET", f"{_ix(index)}/parts",
                       params={"offset": offset, "limit": limit, **extra})
            total = page.get("total", 0)
            return {"parts": [_part_row(i, include_paths) for i in page.get("items", [])],
                    "total": total, "offset": offset,
                    "has_more": offset + len(page.get("items", [])) < total}
        needle = filename.lower()
        found, done = _scan_parts(
            index, lambda i: needle in (i.get("filename") or "").lower(), extra,
            time.monotonic() + DEFAULT_TIMEOUT)
    except SimError as exc:
        return {"error": str(exc)}
    window = found[offset:offset + limit]
    out = {"parts": [_part_row(i, include_paths) for i in window], "total": len(found),
           "offset": offset, "has_more": offset + len(window) < len(found)}
    if not done:
        out["note"] = "Scan stopped at the time limit; the total is a lower bound."
    return out


@mcp.tool()
def get_part(index: str, part_id: str) -> dict:
    """Metadata of one part: file name, kind, body count, tags, upload paths and so on.

    The API has no single-part lookup, so the first call reads the whole
    listing of the index and keeps it for about five minutes; later calls
    answer from it. Tag edits made through this MCP server update it at once.
    The oriented bounding box is not exposed by the listing.
    """
    try:
        hit = _parts_cache.get(index)
        was_cached = hit is not None and time.monotonic() - hit[0] < PARTS_TTL
        it = _parts_index(index).get(part_id)
        if it is None and was_cached:
            # Possibly registered since the cached listing was read.
            it = _parts_index(index, refresh=True).get(part_id)
    except SimError as exc:
        return {"error": str(exc)}
    if it is None:
        return {"error": f"Part {part_id} not found in index '{index}'."}
    return {**_part_row(it, True), "registered_at": it.get("registered_at"),
            "has_thumbnail": bool(it.get("thumbnail_url"))}


@mcp.tool()
def get_part_thumbnail(index: str, part_id: str):
    """The stored PNG thumbnail of a part."""
    try:
        ensure_server()
        resp = _http("GET", f"{_ix(index)}/parts/{quote(part_id, safe='')}/thumbnail")
    except SimError as exc:
        return {"error": str(exc)}
    return Image(data=resp.content, format="png")


# ---------------------------------------------------------------------------
# Tags (no irreversible operations are exposed)
# ---------------------------------------------------------------------------


def _ids(part_ids: list[str]) -> list:
    return [p.strip() for p in part_ids if p and p.strip()][:MAX_IDS_PER_CALL]


@mcp.tool()
def list_tags(index: str) -> dict:
    """Tags in use in an index with their part counts."""
    try:
        data = api("GET", f"{_ix(index)}/tags")
    except SimError as exc:
        return {"error": str(exc)}
    return {"tags": data["tags"][:MAX_LIST], "total": data["total"],
            "has_more": len(data["tags"]) > MAX_LIST}


@mcp.tool()
def parts_by_tag(index: str, tag: str, limit: int = 50, offset: int = 0) -> dict:
    """Parts carrying a tag."""
    return list_parts(index, tag=tag, limit=limit, offset=offset)


@mcp.tool()
def set_part_tags(index: str, part_id: str, tags: list[str]) -> dict:
    """Replace the whole tag set of one part."""
    try:
        out = api("PUT", f"{_ix(index)}/parts/{quote(part_id, safe='')}/tags",
                  json={"tags": tags})
    except SimError as exc:
        return {"error": str(exc)}
    if isinstance(out, dict) and isinstance(out.get("tags"), list):
        saved = list(out["tags"])
        _patch_tags(index, [out.get("part_id") or part_id], lambda _: list(saved))
    return out


def _bulk(method: str, index: str, tag: str, part_ids: list[str]) -> dict:
    ids = _ids(part_ids)
    if not ids:
        return {"error": "No part_ids given."}
    try:
        out = api(method, f"{_ix(index)}/tags/{quote(tag, safe='')}/parts",
                  json={"part_ids": ids})
    except SimError as exc:
        return {"error": str(exc)}
    if isinstance(out, dict):
        name = out.get("tag") or tag.strip()
        skipped = {s.get("part_id") for s in out.get("skipped") or [] if isinstance(s, dict)}
        if method == "POST":
            op = lambda t: t if name in t else t + [name]  # noqa: E731
        else:
            op = lambda t: [x for x in t if x != name]  # noqa: E731
        _patch_tags(index, [i for i in ids if i not in skipped], op)
    return out


@mcp.tool()
def tag_parts(index: str, tag: str, part_ids: list[str]) -> dict:
    """Add a tag to several parts."""
    return _bulk("POST", index, tag, part_ids)


@mcp.tool()
def untag_parts(index: str, tag: str, part_ids: list[str]) -> dict:
    """Remove one tag from several parts."""
    return _bulk("DELETE", index, tag, part_ids)


# ---------------------------------------------------------------------------
# Clusters, tree, catalogue and tag suggestions (read only)
# ---------------------------------------------------------------------------


def _r(value, digits: int = 4):
    return None if value is None else round(float(value), digits)


def _tag_counts(tag_lists) -> tuple:
    """([{tag, count}] most first, untagged count); a part counts once per tag."""
    counts: dict = {}
    untagged = 0
    for tags in tag_lists:
        if not tags:
            untagged += 1
            continue
        for t in set(tags):
            counts[t] = counts.get(t, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    return [{"tag": t, "count": n} for t, n in ordered], untagged


def _page(rows: list, limit: int, offset: int) -> tuple:
    limit, offset = _limited(limit), max(0, int(offset))
    window = rows[offset:offset + limit]
    return ({"total": len(rows), "offset": offset,
             "has_more": offset + len(window) < len(rows)}, window)


def _map_data(index: str, clustering: str, n_clusters: int, kind: str,
              outlier_threshold: float) -> dict:
    key = (index, clustering, int(n_clusters), kind, round(float(outlier_threshold), 4))
    hit = _cache_get(_map_cache, key, MAP_TTL)
    if hit is not None:
        return hit
    d = api("POST", f"{_ix(index)}/map", params={
        "n_clusters": key[2], "kind": kind, "clustering": clustering,
        "outlier_threshold": key[4], "include_tags": True, "color_by": "cluster"})
    # Coordinates are dropped: the tools never return them.
    points = [{"file_id": p["file_id"], "filename": p.get("filename"),
               "cluster": int(p.get("cluster", -1)), "sim": p.get("sim"),
               "tags": list(p.get("tags") or [])} for p in d.get("points") or []]
    groups = {}
    for g in d.get("groups") or []:
        k = str(g.get("key") or "")
        if k.startswith("cluster:"):
            try:
                groups[int(k.split(":", 1)[1])] = {"cohesion": g.get("cohesion"),
                                                   "centre": g.get("centre_file_id")}
            except ValueError:
                continue
    return _cache_put(_map_cache, key, {"points": points, "groups": groups,
                                        "clusters": d.get("clusters")})


def _cluster_summary(c: int, members: list, data: dict, names: dict) -> dict:
    tags, untagged = _tag_counts(p["tags"] for p in members)
    g = data["groups"].get(c, {})
    centre = g.get("centre")
    return {"cluster": c + 1 if c >= 0 else -1, "api_cluster": c, "count": len(members),
            "cohesion": _r(g.get("cohesion")),
            "centre": {"part_id": centre, "filename": names.get(centre)} if centre else None,
            "top_tags": tags[:3], "untagged": untagged}


@mcp.tool()
def map_clusters(index: str, clustering: str = "kmeans", n_clusters: int = 256,
                 kind: str = "part", outlier_threshold: float = 0.0,
                 cluster: Optional[int] = None, limit: int = 100, offset: int = 0) -> dict:
    """Clusters of the Shape Map (K-means or Ward) with their tag make-up.

    Without ``cluster``: one row per cluster, largest first. ``cluster`` is the
    number the web UI shows ("Cluster 12"); ``api_cluster`` is the API value,
    always ``cluster - 1``. Each row has count, cohesion, the centre part
    (part_id, filename), the three most frequent tags and the untagged count.
    ``outliers`` is the size of the Outliers group when ``outlier_threshold``
    (0 = off) split one off.

    With ``cluster`` (the UI number, or -1 for Outliers): its members, most
    typical first (``sim`` = cosine to the cluster centroid; 1.0 for Outliers).

    Both lists page with ``limit`` (at most 100) and ``offset`` while
    ``has_more`` is true. Same arguments give the same clusters: the answer is
    cached here, and tag edits made through this server are reflected at once.
    ``kind`` is "part" (default), "assembly" or "any"; ``n_clusters`` is at
    most 1024. The first map of an index can take a while; if the call times
    out, call again (the server keeps computing and caches it).
    """
    if clustering not in ("kmeans", "ward", "average"):
        return {"error": "clustering must be 'kmeans', 'ward' or 'average'."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    try:
        data = _map_data(index, clustering, n_clusters, kind, outlier_threshold)
    except SimError as exc:
        return {"error": str(exc)}
    by_c: dict = {}
    for p in data["points"]:
        by_c.setdefault(p["cluster"], []).append(p)
    names = {p["file_id"]: p["filename"] for p in data["points"]}
    head = {"index": index, "clustering": clustering, "n_clusters": data["clusters"],
            "kind": kind, "parts": len(data["points"])}
    if cluster is None:
        rows = [_cluster_summary(c, m, data, names) for c, m in by_c.items() if c >= 0]
        rows.sort(key=lambda r: (-r["count"], r["api_cluster"]))
        page, window = _page(rows, limit, offset)
        out = {**head, "clusters": window, **page}
        if by_c.get(-1):
            out["outliers"] = len(by_c[-1])
        return out
    c = -1 if int(cluster) == -1 else int(cluster) - 1
    members = by_c.get(c) if int(cluster) == -1 or int(cluster) >= 1 else None
    if not members:
        return {"error": f"No cluster {cluster} on this map: clusters are numbered "
                         f"1..{data['clusters']} as in the UI, and -1 is Outliers."}
    ordered = sorted(members, key=lambda p: -(p["sim"] if p["sim"] is not None else -2.0))
    page, window = _page(ordered, limit, offset)
    return {**head, "cluster": _cluster_summary(c, members, data, names),
            "members": [{"part_id": p["file_id"], "filename": p["filename"],
                         "sim": _r(p["sim"]), "tags": list(p["tags"])} for p in window],
            **page}


def _tree_data(index: str, kind: str, k_max: int, clustering: str) -> dict:
    key = (index, kind, int(k_max), clustering)
    hit = _cache_get(_tree_cache, key, MAP_TTL)
    if hit is not None:
        return hit
    d = api("POST", f"{_ix(index)}/map/tree",
            params={"kind": kind, "k_max": key[2], "clustering": clustering})
    nodes = {int(n["id"]): n for n in d.get("nodes") or []}
    children: dict = {}
    root = None
    for nid, n in nodes.items():
        parent = int(n.get("parent", -1))
        if parent == -1:
            root = nid
        elif parent in nodes:
            children.setdefault(parent, []).append(nid)
    if root is None:
        raise SimError(f"The tree of index '{index}' has no root.")
    for kids in children.values():
        kids.sort(key=lambda k: (-int(nodes[k].get("count") or 0), k))
    # Depth as the web UI labels it: the root is L1.
    depth, stack = {root: 1}, [root]
    while stack:
        nid = stack.pop()
        for kid in children.get(nid, []):
            depth[kid] = depth[nid] + 1
            stack.append(kid)
    # A node holds every file whose deepest node lies under it.
    leaf = [int(x) for x in d.get("leaf") or []]
    members: dict = {nid: [] for nid in nodes}
    for i, nid in enumerate(leaf):
        steps = 0
        while nid in members and steps <= len(nodes):
            members[nid].append(i)
            nid = int(nodes[nid].get("parent", -1))
            steps += 1
    file_ids = list(d.get("file_ids") or [])
    return _cache_put(_tree_cache, key, {
        "nodes": nodes, "children": children, "root": root, "depth": depth,
        "members": members, "leaf": leaf, "file_ids": file_ids,
        "pos": {f: i for i, f in enumerate(file_ids)},
        "k_max": d.get("k_max"), "count": d.get("count")})


@mcp.tool()
def map_tree(index: str, node: Optional[int] = None, include_members: bool = False,
             limit: int = 100, offset: int = 0, kind: str = "part", k_max: int = 2048,
             part_id: Optional[str] = None, clustering: str = "ward") -> dict:
    """Browse the Ward tree of an index one node at a time.

    Without ``node`` the root is shown. ``node`` gives its id, ``depth`` (the
    root is 1, the same as the "L1", "L2" ... labels of the web UI's tree),
    count, cohesion, centre part, ``parent`` (null at the root), its children
    (largest first, at most 100; ``children_total`` counts them all) with their
    three most frequent tags, and the node's own tag counts (top 10,
    ``tags_total`` distinct tags, ``untagged``). Pass a child's id as ``node``
    to go down, ``parent`` to go up.

    ``include_members`` adds the node's parts (part_id, filename, tags), paged
    with ``limit`` (at most 100) and ``offset`` while ``has_more`` is true.

    ``part_id`` instead returns the chain of nodes holding that part, from the
    root down to the deepest one, each with ``same_tag`` = how many of the
    node's members share at least one of the part's tags (null when the part
    is untagged). Read it to choose how deep a node to tag from: ``same_tag``
    close to ``count`` means the node is still one family.

    The tree is cached here. Tags and file names come from the parts listing
    (cached for about five minutes; tag edits made through this server are
    reflected at once).
    """
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    if clustering not in ("ward", "average"):
        return {"error": "clustering must be 'ward' or 'average'."}
    try:
        t = _tree_data(index, kind, k_max, clustering)
        parts = _parts_index(index)
    except SimError as exc:
        return {"error": str(exc)}
    nodes, fids = t["nodes"], t["file_ids"]

    def tags_at(i: int) -> list:
        it = parts.get(fids[i])
        return list(it.get("tags") or []) if it else []

    def name_of(fid):
        it = parts.get(fid)
        return it.get("filename") if it else None

    def centre(n: dict):
        fid = n.get("centre")
        return {"part_id": fid, "filename": n.get("filename") or name_of(fid)} if fid else None

    head = {"index": index, "parts": t["count"], "k_max": t["k_max"]}
    if part_id:
        i = t["pos"].get(part_id)
        if i is None:
            return {"error": f"Part {part_id} is not in this tree (kind={kind})."}
        mine = set(tags_at(i))
        chain, nid = [], t["leaf"][i] if i < len(t["leaf"]) else None
        while nid in nodes and len(chain) <= len(nodes):
            n = nodes[nid]
            same = (sum(1 for j in t["members"][nid] if mine & set(tags_at(j)))
                    if mine else None)
            chain.append({"id": nid, "depth": t["depth"].get(nid), "count": n.get("count"),
                          "cohesion": _r(n.get("cohesion")), "same_tag": same})
            nid = int(n.get("parent", -1))
        chain.reverse()
        return {**head, "part": {"part_id": part_id, "filename": name_of(part_id),
                                 "tags": sorted(mine)}, "path": chain}

    nid = t["root"] if node is None else int(node)
    if nid not in nodes:
        return {"error": f"No node {node} in this tree."}
    n = nodes[nid]
    tag_rows, untagged = _tag_counts(tags_at(i) for i in t["members"][nid])
    kids = t["children"].get(nid, [])
    child_rows = []
    for k in kids[:MAX_LIST]:
        kn = nodes[k]
        kt, ku = _tag_counts(tags_at(i) for i in t["members"][k])
        child_rows.append({"id": k, "depth": t["depth"].get(k), "count": kn.get("count"),
                           "cohesion": _r(kn.get("cohesion")),
                           "centre_filename": (centre(kn) or {}).get("filename"),
                           "top_tags": kt[:3], "untagged": ku})
    parent = int(n.get("parent", -1))
    out = {**head,
           "node": {"id": nid, "depth": t["depth"].get(nid), "count": n.get("count"),
                    "cohesion": _r(n.get("cohesion")), "height": _r(n.get("height")),
                    "centre": centre(n), "parent": None if parent == -1 else parent},
           "children": child_rows, "children_total": len(kids),
           "tags": tag_rows[:10], "tags_total": len(tag_rows), "untagged": untagged}
    if include_members:
        page, window = _page(t["members"][nid], limit, offset)
        out["members"] = [{"part_id": fids[i], "filename": name_of(fids[i]),
                           "tags": tags_at(i)} for i in window]
        out.update(page)
    return out


@mcp.tool()
def map_catalogue(index: str, threshold: Optional[float] = None, k_max: int = 2048,
                  kind: str = "part", min_parts: int = 1, min_reached_parts: int = 5,
                  family_kind: Optional[str] = None, family: Optional[int] = None,
                  limit: int = 100, offset: int = 0, clustering: str = "ward") -> dict:
    """Families of an index: the Ward tree cut wherever cohesion reaches ``threshold``.

    Without ``family``: one row per family, largest first, with id, ``kind``
    ("confident": cohesive over at least ``min_reached_parts`` members;
    "small": cohesive but fewer; "mixed": never cohesive), count, cohesion,
    height, centre part, ``tagged_parts`` and up to three of its tags.
    ``family_kind`` keeps one kind only. ``threshold`` defaults to the score
    profile's; ``stats`` summarises the whole cut.

    With ``family`` (an id from the list): its members (part_id, filename,
    tags). Both lists page with ``limit`` (at most 100) and ``offset`` while
    ``has_more`` is true. Family ids are node ids of the same tree as
    ``map_tree`` with the same ``k_max``.
    """
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    if family_kind not in (None, "confident", "small", "mixed"):
        return {"error": "family_kind must be 'confident', 'small', 'mixed' or omitted."}
    key = (index, None if threshold is None else round(float(threshold), 4), int(k_max),
           kind, int(min_parts), int(min_reached_parts), clustering)
    try:
        data = _cache_get(_catalogue_cache, key, MAP_TTL)
        if data is None:
            params = {"k_max": key[2], "kind": kind, "min_parts": key[4],
                      "min_reached_parts": key[5], "clustering": clustering}
            if threshold is not None:
                params["threshold"] = key[1]
            d = api("POST", f"{_ix(index)}/map/catalogue", params=params)
            groups = sorted(d.get("groups") or [],
                            key=lambda g: (-int(g.get("count") or 0), int(g.get("id", 0))))
            data = _cache_put(_catalogue_cache, key, {
                "threshold": d.get("threshold"), "total_parts": d.get("total_parts"),
                "omitted_by_min_parts": d.get("omitted_by_min_parts"),
                "stats": d.get("stats"), "groups": groups})
        parts = _parts_index(index) if family is not None else {}
    except SimError as exc:
        return {"error": str(exc)}
    head = {"index": index, "threshold": data["threshold"], "k_max": int(k_max),
            "total_parts": data["total_parts"],
            "omitted_by_min_parts": data["omitted_by_min_parts"]}
    if family is not None:
        g = next((g for g in data["groups"] if int(g.get("id", -1)) == int(family)), None)
        if g is None:
            return {"error": f"No family {family} in this catalogue."}
        page, window = _page(list(g.get("file_ids") or []), limit, offset)
        rows = []
        for fid in window:
            it = parts.get(fid) or {}
            rows.append({"part_id": fid, "filename": it.get("filename"),
                         "tags": list(it.get("tags") or [])})
        return {**head, "family": {"id": g.get("id"), "kind": g.get("kind"),
                                   "count": g.get("count"), "cohesion": _r(g.get("cohesion"))},
                "members": rows, **page}
    groups = [g for g in data["groups"] if family_kind is None or g.get("kind") == family_kind]
    page, window = _page(groups, limit, offset)
    rows = [{"id": g.get("id"), "kind": g.get("kind"), "count": g.get("count"),
             "cohesion": _r(g.get("cohesion")), "height": _r(g.get("height")),
             "reached": g.get("reached"),
             "centre": ({"part_id": g.get("centre_file_id"),
                         "filename": g.get("centre_filename")}
                        if g.get("centre_file_id") else None),
             "tagged_parts": g.get("tagged_parts"), "tags": list(g.get("tags") or [])[:3]}
            for g in window]
    return {**head, "stats": data["stats"], "families": rows, **page}


@mcp.tool()
def tag_suggestions(index: str, tag: Optional[str] = None, thresholds: str = "per_tag",
                    status: Optional[str] = None, kind: str = "part",
                    accept: Optional[float] = None, review: Optional[float] = None,
                    limit: int = 100, offset: int = 0) -> dict:
    """Tags suggested for untagged parts: the tags of each one's most similar tagged part.

    Each row: part_id, filename (upload path when known), the ``tags`` adopting
    it would assign, ``similarity``, ``status`` ("accept" = at or above the
    accept threshold, "review" = between review and accept), the ``source``
    part it came from (part_id, filename), and with thresholds="per_tag" the
    ``accept_threshold`` / ``review_threshold`` it was judged by and
    ``tag_rank`` (share of the tag's own members whose nearest member is less
    similar than this row). Highest similarity first.

    ``tag`` keeps the suggestions of that tag (exact name); ``status`` keeps
    "accept" or "review" rows. ``accept`` / ``review`` override the thresholds
    (with per_tag they apply only to tags with fewer than 5 members). Page with
    ``limit`` (at most 100) and ``offset`` while ``has_more`` is true; the full
    list is fetched once and cached here, and dropped when tags are edited
    through this server.

    ``summary`` counts the whole index. ``summary.by_tag`` (members, thresholds,
    median) is given for ``tag`` only, or without ``tag`` for the tags on the
    returned page. Nothing is written: adopt a suggestion with ``tag_parts``.
    """
    if thresholds not in ("global", "per_tag"):
        return {"error": "thresholds must be 'global' or 'per_tag'."}
    if status not in (None, "accept", "review"):
        return {"error": "status must be 'accept', 'review' or omitted."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    key = (index, tag, thresholds, kind,
           None if accept is None else float(accept), None if review is None else float(review))
    try:
        d = _cache_get(_suggest_cache, key, SUGGEST_TTL)
        if d is None:
            params: dict = {"thresholds": thresholds, "kind": kind, "limit": SUGGEST_FETCH}
            for name, value in (("tag", tag), ("accept", key[4]), ("review", key[5])):
                if value is not None:
                    params[name] = value
            d = _cache_put(_suggest_cache, key,
                           api("GET", f"{_ix(index)}/tag-suggestions", params=params))
    except SimError as exc:
        return {"error": str(exc)}
    rows = [s for s in d.get("suggestions") or [] if status is None or s.get("status") == status]
    page, window = _page(rows, limit, offset)
    out_rows = [{"part_id": s.get("file_id"), "filename": s.get("name"),
                 "tags": list(s.get("tags") or []), "similarity": _r(s.get("similarity")),
                 "status": s.get("status"),
                 "source": {"part_id": s.get("source_file_id"),
                            "filename": s.get("source_name")},
                 "accept_threshold": _r(s.get("accept_threshold")),
                 "review_threshold": _r(s.get("review_threshold")),
                 "tag_rank": _r(s.get("tag_rank"))} for s in window]
    summary = dict(d.get("summary") or {})
    by_tag = summary.pop("by_tag", None) or []
    wanted = {tag} if tag else {t for r in out_rows for t in r["tags"]}
    summary["by_tag"] = [b for b in by_tag if b.get("tag") in wanted]
    return {"index": index, "profile": d.get("profile"), "thresholds": d.get("thresholds"),
            "accept": d.get("accept"), "review": d.get("review"), "kind": d.get("kind"),
            "tag": tag, "summary": summary, "suggestions": out_rows, **page}


# ---------------------------------------------------------------------------
# Bulk tagging by node, cluster, suggestion or search (untagged parts only)
# ---------------------------------------------------------------------------

MAX_RETURN_IDS = 100


def _check_tag(tag: str) -> Optional[str]:
    """The server's rules for a tag name, checked here so dry runs agree."""
    t = (tag or "").strip()
    if not t:
        return "tag must not be empty."
    if "/" in t or "\\" in t:
        return "tag must not contain '/' or '\\'."
    if len(t) > 64:
        return "tag must be at most 64 characters."
    return None


def _tag_untagged(index: str, tag: str, candidates, kind: str, dry_run: bool,
                  return_ids: bool) -> tuple:
    """Tag the untagged parts of the right kind among *candidates*.

    Returns (summary, tagged ids). A real run re-reads the listing first, so a
    part tagged elsewhere since the cache was filled is still skipped (one
    part, one tag); a dry run answers from the cache.
    """
    tag = tag.strip()
    ids = list(dict.fromkeys(c for c in candidates if c))
    parts = _parts_index(index, refresh=not dry_run)
    targets, other_tags, skipped_kind, missing = [], [], 0, 0
    for pid in ids:
        it = parts.get(pid)
        if it is None:
            missing += 1
        elif kind != "any" and it.get("kind") != kind:
            skipped_kind += 1
        elif it.get("tags"):
            other_tags.append(it["tags"])
        else:
            targets.append(pid)
    by_tag, _ = _tag_counts(other_tags)
    out: dict = {"index": index, "tag": tag, "dry_run": bool(dry_run),
                 "requested": len(ids), "tagged": len(targets),
                 "skipped_already_tagged": {"count": len(other_tags), "by_tag": by_tag[:5]},
                 "skipped_kind": skipped_kind}
    if missing:
        out["skipped_not_found"] = missing
    done = list(targets)
    if not dry_run and targets:
        done, refused = [], []
        for start in range(0, len(targets), MAX_IDS_PER_CALL):
            chunk = targets[start:start + MAX_IDS_PER_CALL]
            res = _bulk("POST", index, tag, chunk)
            if "error" in res:
                out["error"] = res["error"]
                out["not_attempted"] = len(targets) - start
                break
            gone = {s.get("part_id") for s in res.get("skipped") or [] if isinstance(s, dict)}
            refused += [s for s in res.get("skipped") or [] if isinstance(s, dict)]
            done += [p for p in chunk if p not in gone]
        out["tagged"] = len(done)
        if refused:
            reasons: dict = {}
            for s in refused:
                reasons[str(s.get("reason"))] = reasons.get(str(s.get("reason")), 0) + 1
            out["skipped_by_server"] = {"count": len(refused), "reasons": reasons}
    if return_ids:
        out["tagged_ids"] = done[:MAX_RETURN_IDS]
        out["tagged_ids_truncated"] = len(done) > MAX_RETURN_IDS
    return out, done


@mcp.tool()
def tag_tree_node(index: str, node: int, tag: str, kind: str = "part", k_max: int = 2048,
                  dry_run: bool = False, return_ids: bool = False) -> dict:
    """Tag every untagged part of one node of the Ward tree (as map_tree shows it).

    ``node`` is a node id from map_tree with the same ``kind`` and ``k_max``;
    all of its members are candidates, the way "Tag..." on a tree row works in
    the web UI. See map_tree(part_id=...) to choose the depth first.

    Only parts without any tag are tagged: a part that already has a tag
    (another one or this one) is skipped and counted, never overwritten. Run
    with dry_run=true first to see how many parts it would tag. The answer is
    counts only (requested, tagged, skipped_already_tagged with its top 5
    tags, skipped_kind); return_ids=true adds up to 100 of the tagged ids.
    Undo with untag_parts.
    """
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    bad = _check_tag(tag)
    if bad:
        return {"error": bad}
    try:
        t = _tree_data(index, kind, k_max, "ward")
        if int(node) not in t["nodes"]:
            return {"error": f"No node {node} in this tree."}
        fids = t["file_ids"]
        out, _ = _tag_untagged(index, tag, [fids[i] for i in t["members"][int(node)]],
                               kind, dry_run, return_ids)
    except SimError as exc:
        return {"error": str(exc)}
    return {**out, "node": int(node), "depth": t["depth"].get(int(node))}


@mcp.tool()
def tag_cluster(index: str, cluster: int, tag: str, clustering: str = "kmeans",
                n_clusters: int = 256, outlier_threshold: float = 0.0, kind: str = "part",
                min_sim: Optional[float] = None, dry_run: bool = False,
                return_ids: bool = False) -> dict:
    """Tag the untagged members of one Shape Map cluster (as map_clusters shows it).

    ``cluster`` is the UI number (1-based, same as map_clusters); Outliers
    (-1) cannot be tagged as a unit. Pass the same clustering, n_clusters,
    outlier_threshold and kind as the map_clusters call it came from.
    ``min_sim`` keeps only members whose cosine to the cluster centroid is at
    least that value; ``below_min_sim`` counts the rest.

    Only parts without any tag are tagged: a part that already has a tag
    (another one or this one) is skipped and counted, never overwritten. Run
    with dry_run=true first to see how many parts it would tag. The answer is
    counts only (requested, tagged, skipped_already_tagged with its top 5
    tags, skipped_kind); return_ids=true adds up to 100 of the tagged ids.
    Undo with untag_parts.
    """
    if clustering not in ("kmeans", "ward", "average"):
        return {"error": "clustering must be 'kmeans', 'ward' or 'average'."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    if int(cluster) < 1:
        return {"error": "cluster is the UI number, 1 or more; Outliers cannot be tagged."}
    bad = _check_tag(tag)
    if bad:
        return {"error": bad}
    try:
        data = _map_data(index, clustering, n_clusters, kind, outlier_threshold)
        members = [p for p in data["points"] if p["cluster"] == int(cluster) - 1]
        if not members:
            return {"error": f"No cluster {cluster} on this map: clusters are numbered "
                             f"1..{data['clusters']} as in the UI."}
        kept = members
        if min_sim is not None:
            kept = [p for p in members
                    if p["sim"] is not None and p["sim"] >= float(min_sim)]
        kept.sort(key=lambda p: -(p["sim"] if p["sim"] is not None else -2.0))
        out, _ = _tag_untagged(index, tag, [p["file_id"] for p in kept],
                               kind, dry_run, return_ids)
    except SimError as exc:
        return {"error": str(exc)}
    out = {**out, "cluster": int(cluster), "members": len(members)}
    if min_sim is not None:
        out["below_min_sim"] = len(members) - len(kept)
    return out


@mcp.tool()
def adopt_suggestions(index: str, tag: str, status: str = "accept",
                      max_parts: Optional[int] = None, min_similarity: Optional[float] = None,
                      thresholds: str = "per_tag", kind: str = "part",
                      dry_run: bool = False, return_ids: bool = False) -> dict:
    """Adopt the tag suggestions of one tag in a single call (as tag_suggestions lists them).

    Rows whose suggested tags include ``tag`` are adopted: ``status="accept"``
    takes accept rows only, ``"review"`` takes accept and review rows.
    ``min_similarity`` drops rows below it; ``max_parts`` keeps the most
    similar ones only. Only ``tag`` is assigned. ``similarity`` gives the
    lowest and highest similarity of the rows tagged (would be, in a dry run).
    The cached suggestions of the index are dropped after a real run.

    Only parts without any tag are tagged: a part that already has a tag
    (another one or this one) is skipped and counted, never overwritten. Run
    with dry_run=true first to see how many parts it would tag. The answer is
    counts only (requested, tagged, skipped_already_tagged with its top 5
    tags, skipped_kind); return_ids=true adds up to 100 of the tagged ids.
    Undo with untag_parts.
    """
    if status not in ("accept", "review"):
        return {"error": "status must be 'accept' or 'review'."}
    if thresholds not in ("global", "per_tag"):
        return {"error": "thresholds must be 'global' or 'per_tag'."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    bad = _check_tag(tag)
    if bad:
        return {"error": bad}
    name = tag.strip()
    listed = tag_suggestions(index, tag=name, thresholds=thresholds, kind=kind, limit=1)
    if "error" in listed:
        return listed
    hit = _suggest_cache.get((index, name, thresholds, kind, None, None))
    d = hit[1] if hit else {}
    wanted = ("accept",) if status == "accept" else ("accept", "review")
    rows = [s for s in d.get("suggestions") or []
            if name in (s.get("tags") or []) and s.get("status") in wanted
            and (min_similarity is None
                 or (s.get("similarity") or 0.0) >= float(min_similarity))]
    rows.sort(key=lambda s: -(s.get("similarity") or 0.0))
    if max_parts is not None:
        rows = rows[:max(0, int(max_parts))]
    sim = {s.get("file_id"): float(s.get("similarity") or 0.0) for s in rows}
    try:
        out, done = _tag_untagged(index, name, [s.get("file_id") for s in rows],
                                  kind, dry_run, return_ids)
    except SimError as exc:
        return {"error": str(exc)}
    return {**out, "status": status,
            "similarity": _score_range([sim[p] for p in done if p in sim])}


@mcp.tool()
def tag_search_results(index: str, part_id: str, tag: str, k: int = 200,
                       min_score: Optional[float] = None, kind: str = "part",
                       dry_run: bool = False, return_ids: bool = False) -> dict:
    """Tag the untagged parts most similar to one part (search_similar, untagged hits).

    Searches with ``part_id`` as the query (``k`` at most 500) for untagged
    hits and tags those scoring at least ``min_score``; omitted, the score
    profile's ``part_search_default`` is used. Check the neighbourhood first
    with search_similar(summary_only=true, untagged_only=true). ``score``
    gives the lowest and highest score of the hits taken; the query part
    itself is not tagged.

    Only parts without any tag are tagged: a part that already has a tag
    (another one or this one) is skipped and counted, never overwritten. Run
    with dry_run=true first to see how many parts it would tag. The answer is
    counts only (requested, tagged, skipped_already_tagged with its top 5
    tags, skipped_kind); return_ids=true adds up to 100 of the tagged ids.
    Undo with untag_parts.
    """
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    bad = _check_tag(tag)
    if bad:
        return {"error": bad}
    k = max(1, min(int(k), MAX_SEARCH_K))
    try:
        raw = _search_hits(index, part_id, k, "part", kind, True)
    except SimError as exc:
        return {"error": str(exc)}
    if min_score is None:
        prof = _score_profile()
        min_score = (prof or {}).get("defaults", {}).get("part_search_default")
        if min_score is None:
            return {"error": "The server reports no score profile; give min_score."}
    hits = [h for h in raw if h["id"] != part_id and h["score"] >= float(min_score)]
    try:
        out, _ = _tag_untagged(index, tag, [h["id"] for h in hits], kind, dry_run, return_ids)
    except SimError as exc:
        return {"error": str(exc)}
    return {**out, "query": part_id, "min_score": round(float(min_score), 4),
            "hits": len(raw), "score": _score_range([h["score"] for h in hits])}


# ---------------------------------------------------------------------------
# Thumbnail sheets (read only)
# ---------------------------------------------------------------------------

SHEET_MAX = 100
SHEET_WORKERS = 8
SHEET_GAP = 2
# A PNG sheet larger than this is sent as JPEG instead.
SHEET_JPEG_ABOVE = 1_500_000
THUMB_CACHE_ENTRIES = 400
# (index, part_id) -> PNG bytes; thumbnails of a part id never change.
_thumb_cache: dict = {}
_thumb_lock = threading.Lock()


def _thumb_bytes(index: str, part_id: str) -> Optional[bytes]:
    key = (index, part_id)
    with _thumb_lock:
        data = _thumb_cache.get(key)
    if data is not None:
        return data
    try:
        data = _http("GET", f"{_ix(index)}/parts/{quote(part_id, safe='')}/thumbnail").content
    except SimError:
        return None
    if not data:
        return None
    with _thumb_lock:
        _thumb_cache[key] = data
        while len(_thumb_cache) > THUMB_CACHE_ENTRIES:
            _thumb_cache.pop(next(iter(_thumb_cache)))
    return data


def _sheet_font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # Pillow < 10.1 or no FreeType
        return ImageFont.load_default()


def _compose_sheet(images: list, first: int, columns: int, cell: int) -> tuple:
    """Lay *images* (PNG bytes or None) out in a grid numbered from *first*.

    Returns (bytes, "png" or "jpeg"). A missing or unreadable thumbnail is a
    grey cell; every cell gets its number in the top-left corner.
    """
    from PIL import Image as PILImage, ImageDraw
    cols = max(1, min(columns, len(images)))
    rows = math.ceil(len(images) / cols)
    sheet = PILImage.new("RGB", (cols * cell + (cols + 1) * SHEET_GAP,
                                 rows * cell + (rows + 1) * SHEET_GAP), (64, 64, 64))
    draw = ImageDraw.Draw(sheet)
    font = _sheet_font(max(11, cell // 9))
    for i, data in enumerate(images):
        x = SHEET_GAP + (i % cols) * (cell + SHEET_GAP)
        y = SHEET_GAP + (i // cols) * (cell + SHEET_GAP)
        tile = None
        if data:
            try:
                with PILImage.open(io.BytesIO(data)) as src:
                    im = src.convert("RGBA")
                scale = min(cell / im.width, cell / im.height)
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                               PILImage.LANCZOS)
                tile = PILImage.new("RGB", (cell, cell), (255, 255, 255))
                tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2), im)
            except (OSError, ValueError):
                tile = None
        if tile is None:
            tile = PILImage.new("RGB", (cell, cell), (170, 170, 170))
        sheet.paste(tile, (x, y))
        label = str(first + i)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        pad = 3
        draw.rectangle([x, y, x + right - left + 2 * pad, y + bottom - top + 2 * pad],
                       fill=(0, 0, 0))
        draw.text((x + pad - left, y + pad - top), label, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    if buf.tell() <= SHEET_JPEG_ABOVE:
        return buf.getvalue(), "png"
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    return buf.getvalue(), "jpeg"


def _sheet_candidates(index: str, part_ids, tag, node, cluster, suggest_tag, kind: str,
                      k_max: int, clustering: str, n_clusters: int,
                      outlier_threshold: float, status, thresholds: str) -> tuple:
    """(ordered part ids, {part_id: sim}, selection label) for thumbnail_sheet.

    Raises ValueError for a bad selection and SimError for a failed call.
    """
    if part_ids:
        ids = list(dict.fromkeys(p.strip() for p in part_ids if p and p.strip()))
        if len(ids) > SHEET_MAX:
            raise ValueError(f"part_ids takes at most {SHEET_MAX} ids.")
        return ids, {}, {"part_ids": len(ids)}
    if tag:
        name = tag.strip()
        ids = [pid for pid, it in _parts_index(index).items() if name in (it.get("tags") or [])]
        return ids, {}, {"tag": name}
    if node is not None:
        t = _tree_data(index, kind, k_max, "ward")
        if int(node) not in t["nodes"]:
            raise ValueError(f"No node {node} in this tree.")
        return ([t["file_ids"][i] for i in t["members"][int(node)]], {},
                {"node": int(node), "depth": t["depth"].get(int(node)), "k_max": int(k_max)})
    if cluster is not None:
        if clustering not in ("kmeans", "ward", "average"):
            raise ValueError("clustering must be 'kmeans', 'ward' or 'average'.")
        c = int(cluster)
        if c == 0 or c < -1:
            raise ValueError("cluster is the UI number (1 or more), or -1 for Outliers.")
        data = _map_data(index, clustering, n_clusters, kind, outlier_threshold)
        api_c = -1 if c == -1 else c - 1
        members = [p for p in data["points"] if p["cluster"] == api_c]
        if not members:
            raise ValueError(f"No cluster {cluster} on this map: clusters are numbered "
                             f"1..{data['clusters']} as in the UI, and -1 is Outliers.")
        members.sort(key=lambda p: -(p["sim"] if p["sim"] is not None else -2.0))
        return ([p["file_id"] for p in members], {p["file_id"]: p["sim"] for p in members},
                {"cluster": c, "clustering": clustering, "n_clusters": data["clusters"]})
    name = suggest_tag.strip()
    if status not in (None, "accept", "review"):
        raise ValueError("status must be 'accept', 'review' or omitted.")
    if thresholds not in ("global", "per_tag"):
        raise ValueError("thresholds must be 'global' or 'per_tag'.")
    listed = tag_suggestions(index, tag=name, thresholds=thresholds, kind=kind, limit=1)
    if "error" in listed:
        raise SimError(listed["error"])
    hit = _suggest_cache.get((index, name, thresholds, kind, None, None))
    rows = [s for s in (hit[1] if hit else {}).get("suggestions") or []
            if name in (s.get("tags") or []) and (status is None or s.get("status") == status)]
    rows.sort(key=lambda s: -(s.get("similarity") or 0.0))
    return ([s.get("file_id") for s in rows],
            {s.get("file_id"): s.get("similarity") for s in rows},
            {"suggest_tag": name, "status": status})


@mcp.tool()
def thumbnail_sheet(index: str, part_ids: Optional[list[str]] = None,
                    tag: Optional[str] = None, node: Optional[int] = None,
                    cluster: Optional[int] = None, suggest_tag: Optional[str] = None,
                    kind: str = "part", limit: int = 48, offset: int = 0,
                    columns: int = 8, cell: int = 160, untagged_only: bool = False,
                    k_max: int = 2048, clustering: str = "kmeans", n_clusters: int = 256,
                    outlier_threshold: float = 0.0, status: Optional[str] = None,
                    thresholds: str = "per_tag"):
    """Many part thumbnails in one numbered image, to check tags by eye.

    Choose the parts with exactly one of:
      * ``part_ids`` -- up to 100 ids, in the order given;
      * ``tag`` -- the parts carrying that tag;
      * ``node`` -- a node of the Ward tree as map_tree shows it (``k_max``);
      * ``cluster`` -- a Shape Map cluster as map_clusters shows it: the UI
        number (1-based), or -1 for Outliers, with the same ``clustering``,
        ``n_clusters`` and ``outlier_threshold``; most typical first;
      * ``suggest_tag`` -- parts tag_suggestions proposes that tag for
        (``status`` "accept" / "review" / omitted, ``thresholds``); most
        similar first.
    ``kind`` (default "part"; "assembly" or "any") and ``untagged_only`` narrow
    the choice further.

    The answer is an image (PNG, or JPEG when it would be large) and a JSON
    table. Each cell carries its number in the top-left corner; ``parts`` maps
    each number ``n`` to part_id, filename, ``path`` (first upload path),
    ``tags`` and, for clusters and suggestions, ``sim``. A grey cell has no
    thumbnail (``thumbnail`` is false). Numbers run on across pages: page with
    ``limit`` (default 48, at most 100) and ``offset`` while ``has_more`` is
    true; ``total`` counts the whole selection.

    Always read the part_id from the table before calling untag_parts or
    tag_parts; never guess it from the picture. ``columns`` (default 8) and
    ``cell`` (pixels per cell, 96-256, default 160) set the layout: the more
    cells in one sheet, the smaller each is and the less detail it shows
    (spur vs helical gears, blind vs pipe flanges), so for close calls use a
    smaller ``limit`` or a larger ``cell``. Nothing is written.
    """
    given = [part_ids, tag, node, cluster, suggest_tag]
    if sum(1 for g in given if g not in (None, "", [])) != 1:
        return {"error": "Give exactly one of part_ids, tag, node, cluster or suggest_tag."}
    if kind not in ("any", "part", "assembly"):
        return {"error": "kind must be 'part', 'assembly' or 'any'."}
    limit = max(1, min(int(limit), SHEET_MAX))
    offset = max(0, int(offset))
    columns = max(1, min(int(columns), 20))
    cell = max(96, min(int(cell), 256))
    try:
        ids, sims, selection = _sheet_candidates(
            index, part_ids, tag, node, cluster, suggest_tag, kind, k_max, clustering,
            n_clusters, outlier_threshold, status, thresholds)
        parts = _parts_index(index)
    except (ValueError, SimError) as exc:
        return {"error": str(exc)}
    kept, not_found, skipped_kind, skipped_tagged = [], [], 0, 0
    for pid in ids:
        it = parts.get(pid)
        if it is None:
            not_found.append(pid)
        elif kind != "any" and it.get("kind") != kind:
            skipped_kind += 1
        elif untagged_only and it.get("tags"):
            skipped_tagged += 1
        else:
            kept.append(it)
    window = kept[offset:offset + limit]
    out: dict = {"index": index, "selection": selection, "kind": kind,
                 "total": len(kept), "offset": offset,
                 "has_more": offset + len(window) < len(kept),
                 "skipped_kind": skipped_kind}
    if untagged_only:
        out["skipped_tagged"] = skipped_tagged
    if not_found:
        out["not_found"] = not_found[:MAX_LIST]
    if not window:
        out["parts"] = []
        return out
    try:
        ensure_server()
    except SimError as exc:
        return {"error": str(exc)}

    def fetch(it):
        return _thumb_bytes(index, it["id"]) if it.get("thumbnail_url") else None

    with ThreadPoolExecutor(max_workers=SHEET_WORKERS) as pool:
        images = list(pool.map(fetch, window))
    try:
        data, fmt = _compose_sheet(images, offset + 1, columns, cell)
    except ImportError:
        return {"error": "Pillow is not installed in the MCP environment (uv sync)."}
    rows = []
    for n, (it, img) in enumerate(zip(window, images), start=offset + 1):
        row = {"n": n, "part_id": it["id"], "filename": it.get("filename"),
               "path": (it.get("paths") or [None])[0], "tags": list(it.get("tags") or []),
               "thumbnail": img is not None}
        if it["id"] in sims:
            row["sim"] = _r(sims[it["id"]])
        rows.append(row)
    out.update({"columns": max(1, min(columns, len(window))), "cell": cell,
                "format": fmt, "parts": rows})
    return [Image(data=data, format=fmt), out]



# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@mcp.tool()
def create_index(name: str) -> dict:
    """Create an empty index (lowercase letters, digits, "_" and "-")."""
    try:
        return api("POST", "/similarity/index/create", params={"name": name})
    except SimError as exc:
        return {"error": str(exc)}


def collect_paths(paths: Optional[list], folder: Optional[str], recursive: bool) -> list:
    found = [str(p) for p in (paths or [])]
    if folder:
        root = Path(folder)
        if not root.is_dir():
            raise SimError(f"Folder not found: {root}")
        it = root.rglob("*") if recursive else root.glob("*")
        found += sorted(str(p) for p in it
                        if p.is_file() and p.suffix.lower() in CAD_EXTENSIONS)
    return found


@mcp.tool()
def register_files(index: str, paths: Optional[list[str]] = None,
                   folder: Optional[str] = None, recursive: bool = False,
                   retry_timeouts: bool = True) -> dict:
    """Start a background job that registers files in an index.

    Files are paths on the server machine. At most 500 files are taken per
    call and the call stops uploading after about 50 s; call again for the
    rest (re-uploads are harmless). With retry_timeouts (the default) the job
    retries files that timed out in a second pass with fewer workers and a
    longer time limit. The job is not awaited: use job_status.
    """
    try:
        files = collect_paths(paths, folder, recursive)
        if not files:
            return {"error": "No files to register."}
        batch = files[:MAX_REGISTER_FILES]
        deadline = time.monotonic() + DEFAULT_TIMEOUT
        ids, failed = [], []
        for p in batch:
            if time.monotonic() >= deadline:
                break
            try:
                ids.append(upload_path(p, max(deadline - time.monotonic(), 1.0))[0])
            except SimError as exc:
                failed.append({"path": p, "error": str(exc)[:200]})
        if not ids:
            return {"error": "No file could be uploaded.", "failed": failed[:5]}
        job = api("POST", f"{_ix(index)}/jobs/add",
                  json={"file_ids": ids, "retry_timeouts": bool(retry_timeouts)})
    except SimError as exc:
        return {"error": str(exc)}
    done = len(ids) + len(failed)
    return {"job_id": job.get("job_id"), "status": job.get("status"),
            "submitted": len(ids), "upload_failed": len(failed), "failed": failed[:5],
            "not_processed": len(files) - done}


@mcp.tool()
def job_status(index: str, job_id: str) -> dict:
    """Status and progress of a registration job."""
    try:
        d = api("GET", f"{_ix(index)}/jobs/{quote(job_id, safe='')}")
    except SimError as exc:
        return {"error": str(exc)}
    keep = ("job_id", "status", "progress", "summary", "detail", "created_at",
            "started_at", "finished_at")
    out = {k: d.get(k) for k in keep}
    out["current_pass"] = (d.get("progress") or {}).get("current_pass", 1)
    passes = (d.get("summary") or {}).get("passes") or []
    out["passes"] = [
        {k: p.get(k) for k in ("pass", "workers", "time_limit", "submitted",
                               "added", "failed", "retryable", "seconds")}
        for p in passes if isinstance(p, dict)
    ]
    errs = d.get("errors") or []
    out["error_count"] = len(errs)
    out["errors"] = [str(e)[:200] for e in errs[:5]]
    return out


def _failed_section(text: str) -> str:
    keep, in_failed = [], False
    for line in text.splitlines():
        if line.startswith("["):
            in_failed = line.startswith("[FAILED")
        if line.startswith("#") or in_failed:
            keep.append(line)
    return "\n".join(keep)


@mcp.tool()
def job_report(index: str, job_id: str, only_failed: bool = True) -> dict:
    """The text report of a finished job (header and failed files by default)."""
    try:
        ensure_server()
        text = _http("GET", f"{_ix(index)}/jobs/{quote(job_id, safe='')}/report").text
    except SimError as exc:
        return {"error": str(exc)}
    if only_failed:
        text = _failed_section(text)
    return {"report": text[:REPORT_CHARS], "truncated": len(text) > REPORT_CHARS}


if __name__ == "__main__":
    mcp.run()
