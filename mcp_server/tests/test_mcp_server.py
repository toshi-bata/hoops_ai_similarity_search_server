"""Tests for mcp_server/server.py. HTTP is mocked; no server is started."""

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

# server.py imports the MCP SDK; skip cleanly where it is not installed.
pytest.importorskip("mcp", reason="the MCP SDK is not installed (pip install -r requirements-dev.txt)")

SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"


@pytest.fixture()
def srv(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("hoops_sim_mcp_server", SERVER_PY)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    mod.CONFIG = mod.Config(
        work_dir=tmp_path / "work", logs_dir=tmp_path / "logs",
        state_dir=tmp_path / "state", repo=tmp_path)
    (tmp_path / "main.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(mod, "_sleep", lambda s: None)
    return mod


def _transport(handler):
    return httpx.MockTransport(handler)


class FakeProc:
    pid = 4242
    returncode = None

    def poll(self):
        return None


# -- ensure_server -----------------------------------------------------------


def test_ensure_server_alive_does_not_launch(srv):
    srv._transport = _transport(lambda r: httpx.Response(200, json=[]))
    srv._popen = lambda *a, **k: pytest.fail("must not launch")
    srv.ensure_server()


def test_ensure_server_launches_main_py_directly(srv):
    calls = {"launched": None, "n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["launched"] is None:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=[])

    def popen(cmd, **kw):
        calls["launched"] = (cmd, kw)
        return FakeProc()

    srv._transport = _transport(handler)
    srv._popen = popen
    srv.CONFIG.python = "venv-python"
    srv.CONFIG.url = "http://127.0.0.1:8123"
    srv.ensure_server()

    cmd, kw = calls["launched"]
    assert cmd[0] == "venv-python"
    assert Path(cmd[1]).name == "main.py"
    assert cmd[2:] == ["--host", "127.0.0.1", "--port", "8123"]
    assert kw["cwd"] == str(srv.CONFIG.repo)
    assert ("creationflags" in kw) == (sys.platform == "win32")
    assert kw.get("start_new_session") is (sys.platform != "win32" or None)
    state = json.loads(srv.CONFIG.state_file.read_text(encoding="utf-8"))
    assert state["pid"] == 4242
    assert Path(state["log"]).parent == srv.CONFIG.logs_dir


def test_ensure_server_autostart_off(srv):
    srv._transport = _transport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x")))
    srv.CONFIG.python = "venv-python"
    srv.CONFIG.autostart = False
    srv._popen = lambda *a, **k: pytest.fail("must not launch")
    with pytest.raises(srv.SimError, match="AUTOSTART"):
        srv.ensure_server()


def test_ensure_server_without_python_says_not_running(srv):
    srv._transport = _transport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x")))
    with pytest.raises(srv.SimError, match="not running"):
        srv.ensure_server()


def test_stop_server_ignores_servers_it_did_not_start(srv):
    srv._transport = _transport(lambda r: httpx.Response(200, json=[]))
    out = srv.stop_server()
    assert out["stopped"] is False


# -- make_transformed_copy ---------------------------------------------------

STEP = (
    "#1=CARTESIAN_POINT('',(1.,2.,3.));\n"
    "#2=CARTESIAN_POINT('',(0.5,0.25));\n"
    "#3=DIRECTION('',(1.,0.,0.));\n"
)


def test_translate_moves_3d_points_only(srv, tmp_path):
    src = tmp_path / "a.stp"
    src.write_text(STEP, encoding="latin-1")
    out = srv.make_transformed_copy(str(src), translate=[10, 20, 30])
    text = Path(out["path"]).read_text(encoding="latin-1")
    assert "( 11.0, 22.0, 33.0 )" in text
    assert "(0.5,0.25)" in text
    assert "( 1.0, 0.0, 0.0 )" in text
    assert Path(out["path"]).parent == srv.CONFIG.work_dir


def test_rotate_turns_direction_and_point(srv, tmp_path):
    src = tmp_path / "a.step"
    src.write_text(STEP, encoding="latin-1")
    out = srv.make_transformed_copy(str(src), rotate_deg=90, axis="z")
    text = Path(out["path"]).read_text(encoding="latin-1")
    new, *_ = srv.transform_step_text(STEP, rotate_deg=90, axis="z")
    assert text == new
    assert "(0.5,0.25)" in text
    # DIRECTION (1,0,0) becomes (~0, 1, 0)
    line = [l for l in text.splitlines() if "DIRECTION" in l][0]
    vals = [float(v) for v in line.split("(", 2)[2].split(")")[0].split(",")]
    assert vals[0] == pytest.approx(0.0, abs=1e-12)
    assert vals[1] == pytest.approx(1.0)


def test_only_step_files_are_accepted(srv, tmp_path):
    src = tmp_path / "a.igs"
    src.write_text(STEP, encoding="latin-1")
    assert "error" in srv.make_transformed_copy(str(src))


# -- output limits -----------------------------------------------------------


def test_compare_rejects_more_than_twenty_files(srv):
    out = srv.compare_parts([f"f{i}.stp" for i in range(21)])
    assert "error" in out


def test_compare_pairs_are_sorted_and_capped(srv):
    n = 20
    files = [{"index": i, "filename": f"f{i}.stp"} for i in range(n)]
    pairs = [{"a": a, "b": b, "score": 0.5 + (a * n + b) / 10000}
             for a in range(n) for b in range(a + 1, n)]

    def handler(request):
        if request.url.path == "/similarity/compare":
            return httpx.Response(200, json={"files": files, "pairs": pairs})
        if request.url.path == "/files/upload-from-path":
            return httpx.Response(200, json={"files": [{"file_id": "x", "filename": "f"}]})
        return httpx.Response(200, json=[])

    srv._transport = _transport(handler)
    out = srv.compare_parts([f"f{i}.stp" for i in range(n)])
    assert len(out["pairs"]) == srv.MAX_PAIRS
    assert out["total_pairs"] == 190 and out["truncated"] is True
    scores = [p["score"] for p in out["pairs"]]
    assert scores == sorted(scores, reverse=True)


# -- score profile -----------------------------------------------------------

V3_PROFILE = {
    "name": "v3", "label": "SIGNAL v3",
    "defaults": {"part_search_min": 0.12, "part_search_default": 0.31,
                 "assembly_search_min": 0.0, "assembly_search_default": 0.31,
                 "assembly_sim_thresh": 0.42, "catalogue_threshold": 0.9},
    "provisional": ["assembly_search_min"],
}


def _search_handler(seen, client_config):
    def handler(request):
        path = request.url.path
        if path == "/client-config":
            if client_config is None:
                return httpx.Response(404, json={"detail": "Not Found"})
            return httpx.Response(200, json=client_config)
        if path.endswith("/search") or path.endswith("/search-assembly"):
            seen["params"] = dict(request.url.params)
            return httpx.Response(200, json={"hits": [
                {"id": "p1", "score": 0.31234, "metadata": {"filename": "a.stp"}}]})
        return httpx.Response(200, json=[])
    return handler


def test_search_carries_the_score_profile_and_sends_no_threshold(srv):
    seen = {}
    srv._transport = _transport(_search_handler(seen, {"demo": False, "score_profile": V3_PROFILE}))
    out = srv.search_similar("idx", part_id="q", mode="assembly")
    assert out["count"] == 1
    assert out["score_profile"]["name"] == "v3"
    assert out["score_profile"]["defaults"]["assembly_sim_thresh"] == 0.42
    assert out["score_profile"]["provisional"] == ["assembly_search_min"]
    # The server's profile decides the threshold; the tool must not pin one.
    assert "sim_thresh" not in seen["params"]


def test_search_without_a_profile_omits_the_field(srv):
    for cfg in (None, {"demo": False}):
        srv._transport = _transport(_search_handler({}, cfg))
        out = srv.search_similar("idx", part_id="q")
        assert out["count"] == 1
        assert "score_profile" not in out


def test_list_parts_limit_is_capped(srv):
    seen = {}

    def handler(request):
        if request.url.path.endswith("/parts"):
            seen["limit"] = request.url.params["limit"]
            return httpx.Response(200, json={"total": 0, "offset": 0, "limit": 100, "items": []})
        return httpx.Response(200, json=[])

    srv._transport = _transport(handler)
    srv.list_parts("idx", limit=100000)
    assert seen["limit"] == str(srv.MAX_LIST)


def test_http_error_is_summarised(srv):
    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "Index 'nope' not found"})

    srv._transport = _transport(handler)
    out = srv.index_stats("nope")
    assert "HTTP 404" in out["error"] and "not found" in out["error"]


def test_model_consistency_trims_checkpoint_and_reports_sdk(srv):
    body = {
        "name": "idx", "current_ckpt_sha256": "a" * 64, "total_files": 3,
        "matching_files": 3, "mismatching_files": 0, "unknown_files": 0,
        "status": "match", "current_hoops_ai_version": "1.2.0",
        "sdk_matching_files": 1, "sdk_mismatching_files": 1,
        "sdk_unknown_files": 1, "sdk_status": "partial_mismatch",
    }

    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        assert request.url.path == "/similarity/index/idx/model-consistency"
        return httpx.Response(200, json=body)

    srv._transport = _transport(handler)
    out = srv.model_consistency("idx")
    assert out["current_ckpt_sha256"] == "a" * 12
    assert out["status"] == "match" and out["sdk_status"] == "partial_mismatch"
    assert out["current_hoops_ai_version"] == "1.2.0"
    assert out["sdk_mismatching_files"] == 1 and out["sdk_unknown_files"] == 1


def _register_handler(sent):
    def handler(request):
        if request.url.path == "/files/upload-from-path":
            return httpx.Response(200, json={"files": [{"file_id": "x", "filename": "f"}]})
        if request.url.path.endswith("/jobs/add"):
            sent.update(json.loads(request.content))
            return httpx.Response(202, json={"job_id": "j1", "status": "queued"})
        return httpx.Response(200, json=[])
    return handler


@pytest.mark.parametrize("kwargs,expected", [({}, True), ({"retry_timeouts": False}, False)])
def test_register_files_sends_retry_timeouts(srv, kwargs, expected):
    sent = {}
    srv._transport = _transport(_register_handler(sent))
    out = srv.register_files("idx", paths=["a.stp"], **kwargs)
    assert out["job_id"] == "j1"
    assert sent["retry_timeouts"] is expected


def test_job_status_reports_current_pass_and_passes(srv):
    body = {
        "job_id": "j1", "status": "running", "errors": [],
        "progress": {"phase": "retry", "current_pass": 2},
        "summary": {"passes": [{"pass": 1, "workers": 8, "time_limit": 120,
                                "submitted": 10, "added": 8, "failed": 2,
                                "retryable": 2, "seconds": 5.0, "extra": "x"}]},
    }

    def handler(request):
        if request.url.path.endswith("/jobs/j1"):
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=[])

    srv._transport = _transport(handler)
    out = srv.job_status("idx", "j1")
    assert out["current_pass"] == 2
    assert out["passes"] == [{"pass": 1, "workers": 8, "time_limit": 120,
                              "submitted": 10, "added": 8, "failed": 2,
                              "retryable": 2, "seconds": 5.0}]


# -- parts listing and cache -------------------------------------------------


def _listing_handler(seen, items):
    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/parts") and "/tags/" not in request.url.path:
            seen.append(dict(request.url.params))
            return httpx.Response(200, json={"total": len(items), "offset": 0,
                                             "limit": 2000, "items": items})
        if request.url.path.endswith("/tags/gear/parts"):
            body = json.loads(request.content)
            return httpx.Response(200, json={"tag": "gear", "updated": 1,
                                             "skipped": [{"part_id": body["part_ids"][-1],
                                                          "reason": "not_registered"}]})
        if request.url.path.endswith("/parts/a/tags"):
            return httpx.Response(200, json={"part_id": "a", "tags": ["x", "y"]})
        return httpx.Response(404, json={"detail": "unexpected"})
    return handler


def _item(pid, tags=(), name=None, paths=None):
    return {"id": pid, "filename": name or f"{pid}.stp", "kind": "part", "bodies": 1,
            "tags": list(tags), "paths": paths, "thumbnail_url": None}


def test_list_parts_passes_kind_tagged_and_paths(srv):
    seen = []
    srv._transport = _transport(_listing_handler(seen, [_item("a", paths=["gear/a.stp"])]))
    out = srv.list_parts("idx", kind="part", tagged=False, include_paths=True)
    assert seen[0]["kind"] == "part" and seen[0]["tagged"] == "false"
    assert seen[0]["include_paths"] == "true"
    assert out["parts"][0]["paths"] == ["gear/a.stp"]
    assert "paths" not in srv.list_parts("idx")["parts"][0]
    assert "kind" not in seen[1] and "tagged" not in seen[1]


def test_get_part_is_cached_and_follows_tag_edits(srv):
    seen = []
    srv._transport = _transport(_listing_handler(
        seen, [_item("a", paths=["gear/a.stp"]), _item("b")]))
    assert srv.get_part("idx", "a")["paths"] == ["gear/a.stp"]
    assert seen[0]["limit"] == "2000"
    assert srv.get_part("idx", "b")["filename"] == "b.stp"
    assert len(seen) == 1
    srv.tag_parts("idx", "gear", ["a", "b"])
    assert srv.get_part("idx", "a")["tags"] == ["gear"]
    assert srv.get_part("idx", "b")["tags"] == []  # skipped by the server
    srv.set_part_tags("idx", "a", ["x", "y"])
    assert srv.get_part("idx", "a")["tags"] == ["x", "y"]
    assert len(seen) == 1


def test_get_part_refetches_once_for_an_unknown_id(srv):
    seen = []
    srv._transport = _transport(_listing_handler(seen, [_item("a")]))
    srv.get_part("idx", "a")
    assert "error" in srv.get_part("idx", "zzz")
    assert len(seen) == 2


# -- map_clusters ------------------------------------------------------------


def _map_body():
    pts = [
        {"file_id": "a", "filename": "a.stp", "x": 1, "y": 2, "z": 3, "cluster": 0,
         "sim": 0.9, "tags": ["gear"]},
        {"file_id": "b", "filename": "b.stp", "x": 1, "y": 2, "z": 3, "cluster": 1,
         "sim": 0.5, "tags": []},
        {"file_id": "c", "filename": "c.stp", "x": 1, "y": 2, "z": 3, "cluster": 1,
         "sim": 0.95, "tags": ["gear", "spur"]},
        {"file_id": "d", "filename": "d.stp", "x": 1, "y": 2, "z": 3, "cluster": 1,
         "sim": 0.7, "tags": ["spur"]},
        {"file_id": "e", "filename": "e.stp", "x": 1, "y": 2, "z": 3, "cluster": -1,
         "sim": 1.0, "tags": []},
    ]
    groups = [
        {"key": "cluster:0", "label": "Cluster 1", "rgb": [0, 0, 0], "count": 1,
         "offset": 0, "node_name": "n0", "cohesion": 0.8, "centre_file_id": "a"},
        {"key": "cluster:1", "label": "Cluster 2", "rgb": [0, 0, 0], "count": 3,
         "offset": 1, "node_name": "n1", "cohesion": 0.6, "centre_file_id": "c"},
        {"key": "outliers", "label": "Outliers", "rgb": [0, 0, 0], "count": 1,
         "offset": 4, "node_name": "n2"},
    ]
    return {"index": "idx", "count": 5, "clusters": 2, "dims": 3, "points": pts,
            "groups": groups, "legend": []}


def _map_handler(calls):
    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/map"):
            calls.append(dict(request.url.params))
            return httpx.Response(200, json=_map_body())
        if request.url.path.endswith("/tags/new/parts"):
            return httpx.Response(200, json={"tag": "new", "updated": 1, "skipped": []})
        return httpx.Response(404, json={"detail": "unexpected"})
    return handler


def test_map_clusters_lists_clusters_with_ui_numbers(srv):
    calls = []
    srv._transport = _transport(_map_handler(calls))
    out = srv.map_clusters("idx", limit=1)
    assert calls[0]["include_tags"] == "true" and calls[0]["n_clusters"] == "256"
    assert calls[0]["kind"] == "part" and calls[0]["clustering"] == "kmeans"
    assert out["total"] == 2 and out["has_more"] and out["outliers"] == 1
    top = out["clusters"][0]
    assert top["cluster"] == 2 and top["api_cluster"] == 1 and top["count"] == 3
    assert top["centre"] == {"part_id": "c", "filename": "c.stp"}
    assert top["top_tags"] == [{"tag": "spur", "count": 2}, {"tag": "gear", "count": 1}]
    assert top["untagged"] == 1 and top["cohesion"] == 0.6
    assert srv.map_clusters("idx", limit=1, offset=1)["clusters"][0]["cluster"] == 1
    assert len(calls) == 1


def test_map_clusters_members_are_sorted_paged_and_follow_tags(srv):
    calls = []
    srv._transport = _transport(_map_handler(calls))
    out = srv.map_clusters("idx", cluster=2, limit=2)
    assert [m["part_id"] for m in out["members"]] == ["c", "d"]
    assert out["has_more"] and out["total"] == 3
    assert "x" not in out["members"][0]
    srv.tag_parts("idx", "new", ["b"])
    out = srv.map_clusters("idx", cluster=2, offset=2)
    assert out["members"] == [{"part_id": "b", "filename": "b.stp", "sim": 0.5,
                               "tags": ["new"]}]
    assert srv.map_clusters("idx", cluster=-1)["members"][0]["part_id"] == "e"
    assert "error" in srv.map_clusters("idx", cluster=9)
    assert "error" in srv.map_clusters("idx", cluster=0)
    assert len(calls) == 1


# -- map_tree ----------------------------------------------------------------


def _tree_handler(calls, items):
    tree = {
        "index": "idx", "count": 4, "k_max": 2048, "levels": [1, 2, 3],
        "file_ids": ["a", "b", "c", "d"], "leaf": [2, 2, 3, 1],
        "nodes": [
            {"id": 0, "parent": -1, "level": 0, "count": 4, "height": 2.0,
             "cohesion": 0.5, "centre": "a", "filename": "a.stp"},
            {"id": 1, "parent": 0, "level": 1, "count": 1, "height": 0.0,
             "cohesion": None, "centre": "d", "filename": "d.stp"},
            {"id": 4, "parent": 0, "level": 1, "count": 3, "height": 1.0,
             "cohesion": 0.7, "centre": "b", "filename": "b.stp"},
            {"id": 2, "parent": 4, "level": 2, "count": 2, "height": 0.5,
             "cohesion": 0.9, "centre": "a", "filename": "a.stp"},
            {"id": 3, "parent": 4, "level": 2, "count": 1, "height": 0.0,
             "cohesion": None, "centre": "c", "filename": "c.stp"},
        ],
    }

    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/map/tree"):
            calls.append(dict(request.url.params))
            return httpx.Response(200, json=tree)
        if request.url.path.endswith("/parts"):
            return httpx.Response(200, json={"total": len(items), "offset": 0,
                                             "limit": 2000, "items": items})
        return httpx.Response(404, json={"detail": "unexpected"})
    return handler


def test_map_tree_root_children_and_members(srv):
    calls = []
    items = [_item("a", ["gear"]), _item("b", ["gear"]), _item("c"), _item("d", ["nut"])]
    srv._transport = _transport(_tree_handler(calls, items))
    out = srv.map_tree("idx")
    assert calls[0] == {"kind": "part", "k_max": "2048", "clustering": "ward"}
    assert out["node"]["id"] == 0 and out["node"]["depth"] == 1
    assert out["node"]["parent"] is None
    assert [c["id"] for c in out["children"]] == [4, 1]
    assert out["children"][0]["top_tags"] == [{"tag": "gear", "count": 2}]
    assert out["children"][0]["untagged"] == 1 and out["children"][0]["depth"] == 2
    assert out["tags"][0] == {"tag": "gear", "count": 2} and out["untagged"] == 1
    sub = srv.map_tree("idx", node=4, include_members=True, limit=2)
    assert sub["node"]["parent"] == 0 and sub["node"]["count"] == 3
    assert [m["part_id"] for m in sub["members"]] == ["a", "b"] and sub["has_more"]
    assert sub["members"][0] == {"part_id": "a", "filename": "a.stp", "tags": ["gear"]}
    assert "members" not in out
    assert len(calls) == 1


def test_map_tree_path_of_a_part(srv):
    calls = []
    items = [_item("a", ["gear"]), _item("b", ["gear"]), _item("c"), _item("d", ["nut"])]
    srv._transport = _transport(_tree_handler(calls, items))
    out = srv.map_tree("idx", part_id="a")
    assert [(s["id"], s["depth"], s["same_tag"]) for s in out["path"]] == [
        (0, 1, 2), (4, 2, 2), (2, 3, 2)]
    assert out["part"]["tags"] == ["gear"]
    assert srv.map_tree("idx", part_id="c")["path"][0]["same_tag"] is None
    assert "error" in srv.map_tree("idx", part_id="zzz")


# -- tag_suggestions ---------------------------------------------------------


def _suggest_handler(calls):
    def row(fid, tag, sim, status):
        return {"file_id": fid, "name": f"dir/{fid}.stp", "kind": "part", "tags": [tag],
                "source_file_id": "s" + fid, "source_name": f"s{fid}.stp",
                "similarity": sim, "status": status, "accept_threshold": 0.9,
                "review_threshold": 0.8, "thresholds_from": tag, "tag_rank": 0.5}

    body = {
        "index": "idx", "profile": "v3", "accept": 0.85, "review": 0.8, "kind": "part",
        "tag": None, "thresholds": "per_tag", "per_tag": {"min_members": 5},
        "summary": {"untagged": 9, "tagged": 3, "accept": 2, "review": 1,
                    "below_review": 6, "no_source": 0, "returned": 3, "truncated": False,
                    "by_tag": [{"tag": "gear", "accept": 1, "review": 1, "members": 7,
                                "accept_threshold": 0.9, "review_threshold": 0.8,
                                "median": 0.93},
                               {"tag": "nut", "accept": 1, "review": 0, "members": 4}]},
        "suggestions": [row("a", "gear", 0.97, "accept"), row("b", "nut", 0.95, "accept"),
                        row("c", "gear", 0.85, "review")],
    }

    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/tag-suggestions"):
            calls.append(dict(request.url.params))
            return httpx.Response(200, json=body)
        if request.url.path.endswith("/tags/gear/parts"):
            return httpx.Response(200, json={"tag": "gear", "updated": 1, "skipped": []})
        return httpx.Response(404, json={"detail": "unexpected"})
    return handler


def test_tag_suggestions_filter_page_and_summary(srv):
    calls = []
    srv._transport = _transport(_suggest_handler(calls))
    out = srv.tag_suggestions("idx", status="accept", limit=1)
    assert calls[0]["thresholds"] == "per_tag" and calls[0]["kind"] == "part"
    assert int(calls[0]["limit"]) >= 10000 and "tag" not in calls[0]
    assert out["total"] == 2 and out["has_more"]
    first = out["suggestions"][0]
    assert first["part_id"] == "a" and first["filename"] == "dir/a.stp"
    assert first["source"] == {"part_id": "sa", "filename": "sa.stp"}
    assert first["tag_rank"] == 0.5 and first["accept_threshold"] == 0.9
    assert [b["tag"] for b in out["summary"]["by_tag"]] == ["gear"]
    assert out["summary"]["untagged"] == 9
    again = srv.tag_suggestions("idx", status="accept", offset=1)
    assert again["suggestions"][0]["part_id"] == "b" and not again["has_more"]
    assert len(calls) == 1
    srv.tag_parts("idx", "gear", ["a"])
    srv.tag_suggestions("idx")
    assert len(calls) == 2


def test_tag_suggestions_by_tag_for_the_requested_tag(srv):
    calls = []
    srv._transport = _transport(_suggest_handler(calls))
    out = srv.tag_suggestions("idx", tag="nut", accept=0.9, thresholds="global")
    assert calls[0]["tag"] == "nut" and calls[0]["accept"] == "0.9"
    assert [b["tag"] for b in out["summary"]["by_tag"]] == ["nut"]
    assert "error" in srv.tag_suggestions("idx", status="maybe")


# -- map_catalogue -----------------------------------------------------------


def test_map_catalogue_families_and_members(srv):
    calls = []
    body = {"index": "idx", "threshold": 0.9, "k_max": 2048, "total_parts": 5,
            "omitted_by_min_parts": 0, "stats": {"groups": 2},
            "groups": [
                {"id": 7, "count": 2, "cohesion": 0.95, "height": 0.1, "level": 3,
                 "kind": "small", "reached": True, "tagged_parts": 0, "tags": [],
                 "centre_file_id": "a", "centre_filename": "a.stp", "file_ids": ["a", "b"]},
                {"id": 3, "count": 3, "cohesion": 0.91, "height": 0.2, "level": 2,
                 "kind": "confident", "reached": True, "tagged_parts": 1,
                 "tags": ["gear", "t2", "t3", "t4"], "centre_file_id": "c",
                 "centre_filename": "c.stp", "file_ids": ["c", "d", "e"]},
            ]}
    items = [_item(p) for p in "abcde"]

    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/map/catalogue"):
            calls.append(dict(request.url.params))
            return httpx.Response(200, json=body)
        if request.url.path.endswith("/parts"):
            return httpx.Response(200, json={"total": 5, "offset": 0, "limit": 2000,
                                             "items": items})
        return httpx.Response(404, json={"detail": "unexpected"})

    srv._transport = _transport(handler)
    out = srv.map_catalogue("idx")
    assert "threshold" not in calls[0] and calls[0]["k_max"] == "2048"
    assert [f["id"] for f in out["families"]] == [3, 7]
    assert out["families"][0]["tags"] == ["gear", "t2", "t3"]
    assert "file_ids" not in out["families"][0]
    assert [f["id"] for f in srv.map_catalogue("idx", family_kind="small")["families"]] == [7]
    fam = srv.map_catalogue("idx", family=3, limit=2)
    assert [m["part_id"] for m in fam["members"]] == ["c", "d"] and fam["has_more"]
    assert len(calls) == 1


# -- bulk tagging --------------------------------------------------------------


class FakeSim:
    """A tiny stateful similarity server: listing, bulk tag, map, tree, search."""

    def __init__(self, parts, profile=None):
        self.parts = {p["id"]: p for p in parts}
        self.posts = []
        self.listings = 0
        self.map_points = []
        self.tree = None
        self.suggestions = []
        self.suggest_calls = 0
        self.hits = []
        self.search_params = None
        self.search_calls = []
        self.thumbs = {}
        self.thumb_calls = []
        self.profile = profile

    def __call__(self, request):
        path = request.url.path
        if path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if path == "/client-config":
            if self.profile is None:
                return httpx.Response(404, json={"detail": "Not Found"})
            return httpx.Response(200, json={"score_profile": self.profile})
        if "/tags/" in path and path.endswith("/parts") and request.method == "POST":
            tag = path.split("/tags/")[1].split("/")[0]
            ids = json.loads(request.content)["part_ids"]
            self.posts.append(list(ids))
            for pid in ids:
                self.parts[pid]["tags"] = self.parts[pid]["tags"] + [tag]
            return httpx.Response(200, json={"tag": tag, "updated": len(ids), "skipped": []})
        if path.endswith("/parts"):
            self.listings += 1
            items = [dict(p, tags=list(p["tags"])) for p in self.parts.values()]
            return httpx.Response(200, json={"total": len(items), "offset": 0,
                                             "limit": 2000, "items": items})
        if path.endswith("/map"):
            return httpx.Response(200, json={"index": "idx", "count": len(self.map_points),
                                             "clusters": 2, "dims": 3, "groups": [],
                                             "legend": [], "points": self.map_points})
        if path.endswith("/map/tree"):
            return httpx.Response(200, json=self.tree)
        if path.endswith("/tag-suggestions"):
            self.suggest_calls += 1
            return httpx.Response(200, json={
                "index": "idx", "profile": "v3", "accept": 0.85, "review": 0.8,
                "kind": "part", "tag": request.url.params.get("tag"),
                "thresholds": "per_tag", "summary": {}, "suggestions": self.suggestions})
        if path.endswith("/search"):
            self.search_params = dict(request.url.params)
            self.search_calls.append(self.search_params)
            hits = self.hits[:int(self.search_params["top_k"])]
            return httpx.Response(200, json={"hits": hits, "count": len(hits)})
        if path.endswith("/thumbnail"):
            pid = path.split("/parts/")[1].split("/")[0]
            self.thumb_calls.append(pid)
            if pid in self.thumbs:
                return httpx.Response(200, content=self.thumbs[pid],
                                      headers={"content-type": "image/png"})
            return httpx.Response(404, json={"detail": "no thumbnail"})
        return httpx.Response(404, json={"detail": "unexpected " + path})


def _part(pid, tags=(), kind="part"):
    return {"id": pid, "filename": f"{pid}.stp", "kind": kind, "bodies": 1,
            "tags": list(tags), "paths": [], "thumbnail_url": None}


def _small_tree():
    return {"index": "idx", "count": 4, "k_max": 2048, "levels": [1, 2],
            "file_ids": ["a", "b", "c", "d"], "leaf": [1, 1, 1, 2],
            "nodes": [
                {"id": 0, "parent": -1, "level": 0, "count": 4, "height": 1.0,
                 "cohesion": 0.5, "centre": "a", "filename": "a.stp"},
                {"id": 1, "parent": 0, "level": 1, "count": 3, "height": 0.5,
                 "cohesion": 0.8, "centre": "b", "filename": "b.stp"},
                {"id": 2, "parent": 0, "level": 1, "count": 1, "height": 0.0,
                 "cohesion": None, "centre": "d", "filename": "d.stp"},
            ]}


def test_tag_tree_node_skips_tagged_parts_and_dry_run_writes_nothing(srv):
    fake = FakeSim([_part("a", ["nut"]), _part("b"), _part("c"), _part("d", kind="assembly")])
    fake.tree = _small_tree()
    srv._transport = _transport(fake)
    dry = srv.tag_tree_node("idx", 0, "gear", dry_run=True)
    assert fake.posts == []
    assert dry["dry_run"] and dry["requested"] == 4 and dry["tagged"] == 2
    assert dry["skipped_already_tagged"] == {"count": 1, "by_tag": [{"tag": "nut", "count": 1}]}
    assert dry["skipped_kind"] == 1 and dry["depth"] == 1
    assert "tagged_ids" not in dry
    out = srv.tag_tree_node("idx", 0, "gear", return_ids=True)
    assert fake.posts == [["b", "c"]]
    assert out["tagged"] == 2 and out["tagged_ids"] == ["b", "c"]
    assert not out["tagged_ids_truncated"]
    assert srv.get_part("idx", "b")["tags"] == ["gear"]
    assert srv.get_part("idx", "a")["tags"] == ["nut"]
    again = srv.tag_tree_node("idx", 1, "gear")
    assert again["tagged"] == 0 and again["skipped_already_tagged"]["count"] == 3
    assert fake.posts == [["b", "c"]]
    assert "error" in srv.tag_tree_node("idx", 99, "gear")


def test_real_run_rereads_the_listing_so_parts_tagged_elsewhere_are_skipped(srv):
    fake = FakeSim([_part("a"), _part("b"), _part("c"), _part("d")])
    fake.tree = _small_tree()
    srv._transport = _transport(fake)
    assert srv.tag_tree_node("idx", 1, "gear", dry_run=True)["tagged"] == 3
    fake.parts["b"]["tags"] = ["other"]  # tagged in the web app meanwhile
    out = srv.tag_tree_node("idx", 1, "gear")
    assert fake.posts == [["a", "c"]] and out["tagged"] == 2
    assert out["skipped_already_tagged"]["by_tag"] == [{"tag": "other", "count": 1}]


def test_tag_cluster_splits_writes_by_500_and_filters_by_min_sim(srv):
    ids = [f"p{i:04d}" for i in range(1200)]
    fake = FakeSim([_part(p) for p in ids] + [_part("x")])
    fake.map_points = [{"file_id": p, "filename": p, "x": 0, "y": 0, "z": 0, "cluster": 0,
                        "sim": 0.9, "tags": []} for p in ids]
    fake.map_points.append({"file_id": "x", "filename": "x", "x": 0, "y": 0, "z": 0,
                            "cluster": 0, "sim": 0.2, "tags": []})
    srv._transport = _transport(fake)
    out = srv.tag_cluster("idx", 1, "gear", min_sim=0.5, return_ids=True)
    assert [len(c) for c in fake.posts] == [500, 500, 200]
    assert out["tagged"] == 1200 and out["below_min_sim"] == 1 and out["members"] == 1201
    assert len(out["tagged_ids"]) == 100 and out["tagged_ids_truncated"]
    assert fake.parts["x"]["tags"] == []
    clusters = srv.map_clusters("idx")["clusters"]
    assert clusters[0]["top_tags"] == [{"tag": "gear", "count": 1200}]
    assert clusters[0]["untagged"] == 1
    assert "error" in srv.tag_cluster("idx", -1, "gear")
    assert "error" in srv.tag_cluster("idx", 5, "gear")
    assert "error" in srv.tag_cluster("idx", 1, "a/b")


def _suggestion(pid, tag, sim, status):
    return {"file_id": pid, "name": f"{pid}.stp", "kind": "part", "tags": [tag],
            "source_file_id": "s", "source_name": "s.stp", "similarity": sim,
            "status": status}


def test_adopt_suggestions_filters_by_status_similarity_and_max_parts(srv):
    fake = FakeSim([_part(p) for p in "abcdef"] + [_part("t", ["gear"])])
    fake.suggestions = [
        _suggestion("a", "gear", 0.97, "accept"), _suggestion("b", "gear", 0.93, "accept"),
        _suggestion("c", "gear", 0.90, "accept"), _suggestion("d", "gear", 0.82, "review"),
        _suggestion("e", "nut", 0.99, "accept"), _suggestion("t", "gear", 0.95, "accept"),
    ]
    srv._transport = _transport(fake)
    dry = srv.adopt_suggestions("idx", "gear", dry_run=True)
    assert fake.posts == [] and dry["tagged"] == 3 and dry["requested"] == 4
    assert dry["skipped_already_tagged"]["count"] == 1
    assert dry["similarity"] == {"min": 0.9, "max": 0.97}
    assert srv.adopt_suggestions("idx", "gear", status="review", dry_run=True)["tagged"] == 4
    assert srv.adopt_suggestions("idx", "gear", min_similarity=0.92,
                                 dry_run=True)["tagged"] == 2
    calls = fake.suggest_calls
    out = srv.adopt_suggestions("idx", "gear", status="review", max_parts=2)
    assert fake.suggest_calls == calls
    assert fake.posts == [["a"]]  # t (0.95) is already tagged
    assert out["requested"] == 2 and out["similarity"] == {"min": 0.97, "max": 0.97}
    srv.tag_suggestions("idx", tag="gear")
    assert fake.suggest_calls == calls + 1  # the cache was dropped by the write
    assert "error" in srv.adopt_suggestions("idx", "gear", status="maybe")


def test_search_similar_filters_summarises_and_adds_tags(srv):
    fake = FakeSim([_part("a", ["gear"]), _part("b"), _part("c", ["gear"])])
    fake.hits = [{"id": "a", "score": 0.9, "metadata": {"filename": "a.stp"}},
                 {"id": "b", "score": 0.6, "metadata": {"filename": "b.stp"}},
                 {"id": "c", "score": 0.3, "metadata": {"filename": "c.stp"}}]
    srv._transport = _transport(fake)
    out = srv.search_similar("idx", part_id="q", k=1000, min_score=0.5, kind="part",
                             untagged_only=True)
    # Tagged hits are dropped here, not by the server's capped tagged=false.
    assert fake.search_params["top_k"] == "502"
    assert fake.search_params["kind"] == "part" and "tagged" not in fake.search_params
    assert [h["part_id"] for h in out["hits"]] == ["b"]
    assert out["hits"][0]["tags"] == []
    tagged = srv.search_similar("idx", part_id="q", k=10)
    assert [h["tags"] for h in tagged["hits"]] == [["gear"], [], ["gear"]]
    summary = srv.search_similar("idx", part_id="q", summary_only=True)
    assert "hits" not in summary and summary["count"] == 3
    assert summary["score"] == {"min": 0.3, "max": 0.9, "median": 0.6}
    assert summary["tags"] == [{"tag": "gear", "count": 2}] and summary["untagged"] == 1
    assert "kind" not in fake.search_params and "tagged" not in fake.search_params


def test_tag_search_results_uses_the_profile_threshold(srv):
    fake = FakeSim([_part("q"), _part("a"), _part("b"), _part("c")], profile=V3_PROFILE)
    fake.hits = [{"id": "q", "score": 1.0}, {"id": "a", "score": 0.8},
                 {"id": "b", "score": 0.4}, {"id": "c", "score": 0.2}]
    srv._transport = _transport(fake)
    dry = srv.tag_search_results("idx", "q", "gear", dry_run=True)
    assert "tagged" not in fake.search_params and fake.search_params["kind"] == "part"
    assert fake.search_params["top_k"] == "200"
    assert dry["min_score"] == 0.31 and dry["requested"] == 2 and fake.posts == []
    assert dry["score"] == {"min": 0.4, "max": 0.8}
    out = srv.tag_search_results("idx", "q", "gear", min_score=0.5)
    assert fake.posts == [["a"]] and out["tagged"] == 1
    fake.profile = None
    assert "error" in srv.tag_search_results("idx", "q", "gear")

# -- untagged search past the server's 200-candidate filter -------------------


def test_untagged_search_widens_past_the_server_filter_cap(srv):
    # 300 tagged parts rank above and among 600 untagged ones.
    parts = [_part(f"t{i:03d}", ["nut"]) for i in range(300)]
    parts += [_part(f"u{i:03d}") for i in range(600)]
    fake = FakeSim(parts + [_part("q", ["nut"])], profile=V3_PROFILE)
    ranked = [f"t{i:03d}" for i in range(200)]
    for i in range(600):
        ranked.append(f"u{i:03d}")
        if i < 100:
            ranked.append(f"t{200 + i:03d}")
    fake.hits = [{"id": pid, "score": 0.99 - n * 0.0005} for n, pid in enumerate(ranked)]
    srv._transport = _transport(fake)
    out = srv.search_similar("idx", part_id="q", k=500, untagged_only=True)
    assert out["count"] == 500
    assert all(h["part_id"].startswith("u") for h in out["hits"])
    assert [c["top_k"] for c in fake.search_calls] == ["801"]  # k + 301 tagged parts
    assert all("tagged" not in c for c in fake.search_calls)
    fake.search_calls.clear()
    srv.search_similar("idx", part_id="q", k=450, untagged_only=True)
    assert [c["top_k"] for c in fake.search_calls] == ["751"]
    res = srv.tag_search_results("idx", "q", "nut", k=500, min_score=0.0, dry_run=True)
    assert res["hits"] == 500 and res["tagged"] == 500


def test_untagged_search_widens_the_shortlist_step_by_step(srv):
    parts = [_part(f"t{i:03d}", ["nut"]) for i in range(1000)] + [_part("u1"), _part("u2")]
    fake = FakeSim(parts)
    fake.hits = [{"id": f"t{i:03d}", "score": 0.9} for i in range(1000)]
    fake.hits += [{"id": "u1", "score": 0.5}, {"id": "u2", "score": 0.4}]
    srv._transport = _transport(fake)
    out = srv.search_similar("idx", part_id="q", k=10, untagged_only=True)
    assert [h["part_id"] for h in out["hits"]] == ["u1", "u2"]
    assert [c["top_k"] for c in fake.search_calls] == ["60", "120", "240", "480", "960", "1010"]


def test_untagged_search_falls_back_to_the_server_filter_without_a_listing(srv):
    seen = []

    def handler(request):
        if request.url.path == "/similarity/index/list":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/parts"):
            return httpx.Response(500, json={"detail": "boom"})
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"hits": [{"id": "a", "score": 0.5}]})

    srv._transport = _transport(handler)
    out = srv.search_similar("idx", part_id="q", k=5, untagged_only=True)
    assert out["count"] == 1 and seen[0]["tagged"] == "false" and seen[0]["top_k"] == "5"


# -- thumbnail sheets ------------------------------------------------------------


def _png(colour, size=(120, 80)):
    from PIL import Image as PILImage
    import io
    buf = io.BytesIO()
    PILImage.new("RGB", size, colour).save(buf, "PNG")
    return buf.getvalue()


def _sheet_parts():
    parts = []
    for i in range(7):
        p = _part(f"p{i}", ["gear"] if i % 2 == 0 else [])
        p["thumbnail_url"] = f"/thumb/p{i}"
        p["paths"] = [f"gear/{i}.stp", f"other/{i}.stp"]
        parts.append(p)
    parts[3]["thumbnail_url"] = None
    parts.append(_part("asm", ["gear"], kind="assembly"))
    return parts


def _open(image):
    from PIL import Image as PILImage
    import io
    return PILImage.open(io.BytesIO(image.data))


def test_thumbnail_sheet_grid_numbers_table_and_grey_cells(srv):
    pytest.importorskip("PIL")
    fake = FakeSim(_sheet_parts())
    fake.thumbs = {f"p{i}": _png((220, 0, 0)) for i in range(7) if i != 5}  # p5: 404
    srv._transport = _transport(fake)
    image, table = srv.thumbnail_sheet("idx", part_ids=[f"p{i}" for i in range(7)],
                                       columns=3, cell=96, limit=5)
    assert table["format"] == "png" and table["total"] == 7 and table["has_more"]
    assert [r["n"] for r in table["parts"]] == [1, 2, 3, 4, 5]
    assert table["parts"][0] == {"n": 1, "part_id": "p0", "filename": "p0.stp",
                                 "path": "gear/0.stp", "tags": ["gear"], "thumbnail": True}
    assert table["parts"][3]["thumbnail"] is False  # no thumbnail_url: not even fetched
    assert "p3" not in fake.thumb_calls
    im = _open(image)
    gap, cell = srv.SHEET_GAP, 96
    assert im.size == (3 * cell + 4 * gap, 2 * cell + 3 * gap)

    def centre(i):
        return im.getpixel((gap + (i % 3) * (cell + gap) + cell // 2,
                            gap + (i // 3) * (cell + gap) + cell // 2))

    assert centre(0)[0] > 200 and centre(0)[1] < 30
    assert centre(3) == (170, 170, 170)
    assert im.getpixel((gap + 1, gap + 1)) == (0, 0, 0)  # number label
    page2 = srv.thumbnail_sheet("idx", part_ids=[f"p{i}" for i in range(7)],
                                columns=3, cell=96, limit=5, offset=5)
    assert [r["n"] for r in page2[1]["parts"]] == [6, 7]
    assert page2[1]["parts"][0]["thumbnail"] is False and not page2[1]["has_more"]
    assert _open(page2[0]).size == (2 * cell + 3 * gap, cell + 2 * gap)
    calls = len(fake.thumb_calls)
    srv.thumbnail_sheet("idx", part_ids=["p0", "p1"], cell=96)
    assert len(fake.thumb_calls) == calls  # cached
    srv.SHEET_JPEG_ABOVE = 0
    image, table = srv.thumbnail_sheet("idx", part_ids=["p0", "p1"], cell=96)
    assert table["format"] == "jpeg" and _open(image).format == "JPEG"


def test_thumbnail_sheet_answers_with_an_image_and_a_json_text(srv):
    pytest.importorskip("PIL")
    import asyncio
    fake = FakeSim(_sheet_parts())
    fake.thumbs = {"p0": _png((0, 0, 220))}
    srv._transport = _transport(fake)
    result = asyncio.run(srv.mcp.call_tool("thumbnail_sheet",
                                           {"index": "idx", "part_ids": ["p0", "p1"]}))
    content = result[0] if isinstance(result, tuple) else result
    assert [c.type for c in content] == ["image", "text"]
    assert content[0].mimeType == "image/png"
    assert [r["part_id"] for r in json.loads(content[1].text)["parts"]] == ["p0", "p1"]


def test_thumbnail_sheet_selections_and_filters(srv):
    pytest.importorskip("PIL")
    fake = FakeSim(_sheet_parts())
    fake.map_points = [{"file_id": f"p{i}", "filename": f"p{i}.stp", "cluster": i % 2,
                        "sim": 0.5 + i / 20, "tags": []} for i in range(7)]
    fake.tree = _small_tree()
    fake.tree["file_ids"] = ["p0", "p1", "p2", "p3"]
    fake.suggestions = [_suggestion("p1", "gear", 0.81, "review"),
                        _suggestion("p3", "gear", 0.95, "accept"),
                        _suggestion("p5", "nut", 0.99, "accept")]
    srv._transport = _transport(fake)

    def ids(**kw):
        out = srv.thumbnail_sheet("idx", cell=96, **kw)
        table = out[1] if isinstance(out, list) else out
        assert "error" not in table, table
        return [r["part_id"] for r in table["parts"]], table

    got, table = ids(tag="gear")
    assert got == ["p0", "p2", "p4", "p6"] and table["skipped_kind"] == 1
    assert ids(tag="gear", kind="any")[0] == ["p0", "p2", "p4", "p6", "asm"]
    got, table = ids(cluster=1)
    assert got == ["p6", "p4", "p2", "p0"] and table["parts"][0]["sim"] == 0.8
    assert ids(cluster=2, untagged_only=True)[0] == ["p5", "p3", "p1"]
    got, table = ids(node=1)
    assert got == ["p0", "p1", "p2"] and table["selection"]["depth"] == 2
    assert ids(suggest_tag="gear")[0] == ["p3", "p1"]
    assert ids(suggest_tag="gear", status="accept")[0] == ["p3"]
    got, table = ids(part_ids=["p1", "nope", "p1"])
    assert got == ["p1"] and table["not_found"] == ["nope"]
    empty = srv.thumbnail_sheet("idx", tag="gear", untagged_only=True)
    assert empty["total"] == 0 and empty["parts"] == [] and empty["skipped_tagged"] == 4
    assert "error" in srv.thumbnail_sheet("idx", tag="gear", node=1)
    assert "error" in srv.thumbnail_sheet("idx")
    assert "error" in srv.thumbnail_sheet("idx", part_ids=[f"x{i}" for i in range(101)])
    assert "error" in srv.thumbnail_sheet("idx", cluster=0)
    assert "error" in srv.thumbnail_sheet("idx", node=99)
