<!-- A Japanese translation is maintained in README_ja.md. When you change either README, update the other so both languages stay in sync. -->

# mcp_server — MCP server for the similarity search server

**Languages:** English | [日本語](README_ja.md)

A FastMCP server that lets Claude Desktop use the similarity search server
without the web app: compare parts, embed, search an index, tag and register.
If the similarity server is not running, this MCP server starts it.

It runs in its own light environment (`mcp`, `httpx`, and `Pillow` for
thumbnail sheets) and talks to the
similarity server over HTTP. It does not import HOOPS AI, and nothing is added
to the HOOPS AI virtual environment.

## Setup

```bash
cd mcp_server
uv sync
```

## Register with Claude Desktop

Add an entry under `mcpServers` in `claude_desktop_config.json`
(Windows: `%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "hoops-ai-similarity": {
      "command": "uv",
      "args": [
        "--directory",
        "C:\\path\\to\\hoops_ai_similarity_search_server\\mcp_server",
        "run",
        "server.py"
      ],
      "env": {
        "HOOPS_SIM_URL": "http://127.0.0.1:8000",
        "HOOPS_SIM_PYTHON": "C:\\path\\to\\hoops_ai_venv\\Scripts\\python.exe"
      }
    }
  }
}
```

| Variable | Default | Meaning |
|----------|---------|---------|
| `HOOPS_SIM_URL` | `http://127.0.0.1:8000` | URL of the similarity search server |
| `HOOPS_SIM_REPO` | the folder above `mcp_server` | Folder that contains `main.py` |
| `HOOPS_SIM_PYTHON` | (none) | `python.exe` of the HOOPS AI venv. Without it the server is never started automatically |
| `HOOPS_SIM_AUTOSTART` | `1` | `0` turns automatic start off |
| `HOOPS_SIM_STARTUP_TIMEOUT` | `180` | Seconds to wait for a started server to answer |
| `HOOPS_SIM_WORK_DIR` | `mcp_server/work` | Where `make_transformed_copy` writes its files |

All file paths you give a tool are paths **on the machine that runs the
similarity server** (the server reads them itself). Use this MCP server on that
machine, or with a server that can see the same paths.

## Tools

| Group | Tool | Calls |
|-------|------|-------|
| Server | `server_status`, `start_server`, `stop_server` | `GET /similarity/index/list` (liveness) |
| Verify | `compare_parts(paths, timeout)` | `POST /files/upload-from-path`, `POST /similarity/compare`, `GET /client-config` |
| | `embed_part(path, include_vector)` | `POST /files/upload-from-path`, `POST /similarity/embed` |
| | `make_transformed_copy(path, translate, rotate_deg, axis)` | none (local file) |
| | `translation_stability(path, shifts, rotations_deg, timeout)` | as `compare_parts` |
| Search | `list_indexes`, `index_stats(index)`, `model_consistency(index)` | `GET /similarity/index/list`, `GET /similarity/index/{name}/stats`, `GET /similarity/index/{name}/model-consistency` |
| | `search_similar(index, path or part_id, k, mode, min_score, untagged_only, kind, summary_only)` | `POST /similarity/index/{name}/search` or `/search-assembly`, `GET /client-config` |
| | `list_parts(index, tag, filename, limit, offset, kind, tagged, include_paths)`, `get_part`, `get_part_thumbnail` | `GET /similarity/index/{name}/parts`, `.../parts/{id}/thumbnail` |
| | `thumbnail_sheet(index, part_ids or tag or node or cluster or suggest_tag, kind, limit, offset, columns, cell, untagged_only, k_max, clustering, n_clusters, outlier_threshold, status, thresholds)` | `GET .../parts`, `.../parts/{id}/thumbnail`, and `POST .../map/tree`, `POST .../map` or `GET .../tag-suggestions` for those selections |
| Tags | `list_tags`, `parts_by_tag` | `GET .../tags`, `GET .../parts?tags=` |
| | `set_part_tags`, `tag_parts`, `untag_parts` | `PUT .../parts/{id}/tags`, `POST` / `DELETE .../tags/{tag}/parts` |
| Clusters | `map_clusters(index, clustering, n_clusters, kind, outlier_threshold, cluster, limit, offset)` | `POST .../map?include_tags=true` |
| | `map_tree(index, node, include_members, limit, offset, kind, k_max, part_id)` | `POST .../map/tree` |
| | `map_catalogue(index, threshold, k_max, kind, family_kind, family, limit, offset)` | `POST .../map/catalogue` |
| | `tag_suggestions(index, tag, thresholds, status, kind, accept, review, limit, offset)` | `GET .../tag-suggestions` |
| Bulk tagging | `tag_tree_node(index, node, tag, kind, k_max, dry_run, return_ids)` | `POST .../map/tree`, `GET .../parts`, `POST .../tags/{tag}/parts` |
| | `tag_cluster(index, cluster, tag, clustering, n_clusters, outlier_threshold, kind, min_sim, dry_run, return_ids)` | `POST .../map`, `GET .../parts`, `POST .../tags/{tag}/parts` |
| | `adopt_suggestions(index, tag, status, max_parts, min_similarity, thresholds, kind, dry_run, return_ids)` | `GET .../tag-suggestions`, `GET .../parts`, `POST .../tags/{tag}/parts` |
| | `tag_search_results(index, part_id, tag, k, min_score, kind, dry_run, return_ids)` | `POST .../search`, `GET .../parts`, `GET /client-config`, `GET .../parts`, `POST .../tags/{tag}/parts` |
| Register | `create_index(name)` | `POST /similarity/index/create` |
| | `register_files(index, paths, folder, recursive, retry_timeouts)` | `POST /files/upload-from-path`, `POST .../jobs/add` |
| | `job_status`, `job_report` | `GET .../jobs/{id}`, `GET .../jobs/{id}/report` |

Irreversible operations (deleting tags, clearing every tag, deleting an index
or a part) are deliberately not offered; use the web app for them.

Answers are kept small: most are a few KB; only `search_similar` with a
large `k` (up to 500) and the image of `thumbnail_sheet` are bigger, so use
`summary_only` or `min_score`, and a modest sheet `limit`, there.
Lists carry a limit, a total and a `has_more` flag. A call returns within about a minute: registration is a job
you poll, and `compare_parts` and `translation_stability` take a `timeout` and
return what they have, with `timed_out` set, when it passes.

Notes on what the API allows:

- `compare_parts` and `search_similar` add `score_profile` (`name` `v3` or
  `legacy`, the default thresholds and which of them are provisional), read
  from `GET /client-config`. Scores are on the checkpoint's scale: under SIGNAL
  v3 a pair at 0.3 is already similar, under v2 it is not. `search_similar`
  sends no threshold, so the server applies the profile's defaults. The field
  is left out when the server is older than it.
- `embed_part` returns the model, dimension and body count. The embed endpoint
  has no oriented bounding box.
- `list_parts(filename=...)` pages through the listing, because the API has no
  file-name filter. `get_part` reads the whole listing once (the API has no
  single-part lookup) and keeps it for about five minutes; it returns `paths`.
- `map_clusters`, `map_tree`, `map_catalogue` and `tag_suggestions` summarise
  and page large results (at most 100 rows per call). `map_clusters` numbers
  clusters as the web UI does (`cluster` = API value + 1, `-1` = Outliers) and
  never returns coordinates. `map_tree` counts depth from the root as 1, like
  the tree's `L1`, `L2` labels; with `part_id` it returns the chain of nodes
  holding that part and how many members of each share its tags.
  `tag_suggestions` fetches the full list once and filters by `status` and
  pages here, since the endpoint has neither. Nothing is adopted: tag with
  `tag_parts`.
- The bulk tagging tools tag a tree node, a cluster, the suggestions of one
  tag or the neighbours of one part in a single call, the way "Tag..." works
  in the web app. They tag untagged parts only (one part, one tag: a part
  that has any tag is skipped and counted, never overwritten) and of `kind`
  `part` by default. They answer with counts (`requested`, `tagged`,
  `skipped_already_tagged` with its top 5 tags, `skipped_kind`), not ids;
  `return_ids=true` adds up to 100 tagged ids. `dry_run=true` writes nothing
  and returns the same counts, so check the size first. A real run re-reads
  the listing before writing, then posts in batches of 500. Undo with
  `untag_parts`.
- `search_similar` takes `k` up to 500, `min_score`, `untagged_only`, `kind`
  and `summary_only` (count, score min/max/median and hits per tag, no hits).
  Each hit carries its `tags`. `untagged_only` does not use the server's
  `tagged=false`: that filter over-fetches at most 200 candidates
  (`index_registry._TAG_FILTER_OVERFETCH_MAX`), so it never returned more than
  200 hits. The MCP server ranks without a filter instead, drops tagged parts
  using the cached listing, and widens the shortlist (up to `k` + the number
  of tagged parts, at most 5000) until it has `k` untagged hits.
  `tag_search_results` uses the same search.
- `thumbnail_sheet` lays up to 100 thumbnails out in one numbered grid image
  (PNG, or JPEG when large) and returns a JSON table next to it that maps each
  number to part_id, filename, first upload path and tags. Choose the parts by
  exactly one of `part_ids`, `tag`, `node` (as `map_tree`), `cluster` (UI
  number, as `map_clusters`) or `suggest_tag` (as `tag_suggestions`). Numbers
  continue across pages (`offset` + 1). A grey cell has no thumbnail.
  Thumbnails are fetched 8 at a time and the last 400 are kept in memory.
  Read part ids from the table, not from the picture, before tagging.
  It needs Pillow: run `uv sync` again after updating.
- Responses are cached in the MCP process (listing about 5 minutes, maps,
  trees and catalogues about 30 minutes, suggestions about 5 minutes). Tag
  edits made through this server update the cached tags, and drop the cached
  suggestions and catalogues of that index. Edits made elsewhere (web app,
  another client) show up when the listing expires.
- `register_files` uploads each file by path (up to 500 per call) and then
  submits the job; call it again for the rest. The job retries files that timed
  out in a second pass (`retry_timeouts`, on by default; pass `false` for one
  pass only). `job_status` reports `current_pass` and a per-pass summary in
  `passes`.

## Automatic start and `stop_server`

Every tool first sends `GET /similarity/index/list`. If nothing answers and
`HOOPS_SIM_AUTOSTART` is on, `HOOPS_SIM_PYTHON` is set and the URL is local,
the MCP server runs `main.py --host 127.0.0.1 --port <port>` from
`HOOPS_SIM_REPO` and waits for it to answer. `main.py` is started directly, so
its Windows power-throttling opt-out also covers the embedding workers.

- On Windows the process is created with `DETACHED_PROCESS`,
  `CREATE_NEW_PROCESS_GROUP` and `CREATE_NO_WINDOW`; on Linux with
  `start_new_session`. It keeps running after the MCP server exits.
- Output goes to `mcp_server/logs/server_<time>.log`; the PID is recorded in
  `mcp_server/.state/server.json`.
- `stop_server` stops only a server recorded there (the whole process tree).
  A server started any other way is left running, and the tool says so.

`logs/`, `.state/` and `work/` are ignored by git.

## Tests

```bash
python -m pytest mcp_server
```

HTTP is mocked; no server is started.
