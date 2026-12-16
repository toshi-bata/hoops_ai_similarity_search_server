<!-- A Japanese translation is maintained in README_ja.md. When you change either README, update the other so both languages stay in sync. -->

# mcp_server — 類似検索サーバー用 MCP サーバー

**Languages:** [English](README.md) | 日本語

Web アプリを操作しなくても、Claude Desktop から類似検索サーバーの機能（比較、
埋め込み、インデックス検索、タグ、登録）を使えるようにする FastMCP サーバーです。
類似検索サーバーが起動していなければ、この MCP サーバーが起動します。

独自の軽い環境（`mcp`、`httpx`、サムネイル一覧用の `Pillow`）で動き、HTTP で類似検索サーバーと通信します。
HOOPS AI は import せず、HOOPS AI の仮想環境には何も追加しません。

## セットアップ

```bash
cd mcp_server
uv sync
```

## Claude Desktop への登録

`claude_desktop_config.json`（Windows: `%APPDATA%\Claude\claude_desktop_config.json`）の
`mcpServers` に追加します。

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

| 変数 | 既定値 | 意味 |
|------|--------|------|
| `HOOPS_SIM_URL` | `http://127.0.0.1:8000` | 類似検索サーバーの URL |
| `HOOPS_SIM_REPO` | `mcp_server` の 1 つ上のフォルダ | `main.py` があるフォルダ |
| `HOOPS_SIM_PYTHON` | （なし） | HOOPS AI の venv の `python.exe`。未設定なら自動起動しません |
| `HOOPS_SIM_AUTOSTART` | `1` | `0` で自動起動を止めます |
| `HOOPS_SIM_STARTUP_TIMEOUT` | `180` | 起動したサーバーの応答を待つ秒数 |
| `HOOPS_SIM_WORK_DIR` | `mcp_server/work` | `make_transformed_copy` の出力先 |

ツールに渡すファイルのパスは、**類似検索サーバーが動いているマシン上のパス**です
（サーバー自身が読みます）。そのマシンで使うか、同じパスが見えるサーバーに対して使ってください。

## ツール

| 分類 | ツール | 呼ぶ API |
|------|--------|----------|
| サーバー | `server_status`、`start_server`、`stop_server` | `GET /similarity/index/list`（応答確認） |
| 検証 | `compare_parts(paths, timeout)` | `POST /files/upload-from-path`、`POST /similarity/compare`、`GET /client-config` |
| | `embed_part(path, include_vector)` | `POST /files/upload-from-path`、`POST /similarity/embed` |
| | `make_transformed_copy(path, translate, rotate_deg, axis)` | なし（ローカルのファイル） |
| | `translation_stability(path, shifts, rotations_deg, timeout)` | `compare_parts` と同じ |
| 検索 | `list_indexes`、`index_stats(index)`、`model_consistency(index)` | `GET /similarity/index/list`、`GET /similarity/index/{name}/stats`、`GET /similarity/index/{name}/model-consistency` |
| | `search_similar(index, path または part_id, k, mode, min_score, untagged_only, kind, summary_only)` | `POST /similarity/index/{name}/search` または `/search-assembly`、`GET /client-config` |
| | `list_parts(index, tag, filename, limit, offset, kind, tagged, include_paths)`、`get_part`、`get_part_thumbnail` | `GET /similarity/index/{name}/parts`、`.../parts/{id}/thumbnail` |
| | `thumbnail_sheet(index, part_ids / tag / node / cluster / suggest_tag のどれか 1 つ, kind, limit, offset, columns, cell, untagged_only, k_max, clustering, n_clusters, outlier_threshold, status, thresholds)` | `GET .../parts`、`.../parts/{id}/thumbnail`、選び方に応じて `POST .../map/tree`、`POST .../map`、`GET .../tag-suggestions` |
| タグ | `list_tags`、`parts_by_tag` | `GET .../tags`、`GET .../parts?tags=` |
| | `set_part_tags`、`tag_parts`、`untag_parts` | `PUT .../parts/{id}/tags`、`POST` / `DELETE .../tags/{tag}/parts` |
| クラスタ | `map_clusters(index, clustering, n_clusters, kind, outlier_threshold, cluster, limit, offset)` | `POST .../map?include_tags=true` |
| | `map_tree(index, node, include_members, limit, offset, kind, k_max, part_id)` | `POST .../map/tree` |
| | `map_catalogue(index, threshold, k_max, kind, family_kind, family, limit, offset)` | `POST .../map/catalogue` |
| | `tag_suggestions(index, tag, thresholds, status, kind, accept, review, limit, offset)` | `GET .../tag-suggestions` |
| 一括タグ付け | `tag_tree_node(index, node, tag, kind, k_max, dry_run, return_ids)` | `POST .../map/tree`、`GET .../parts`、`POST .../tags/{tag}/parts` |
| | `tag_cluster(index, cluster, tag, clustering, n_clusters, outlier_threshold, kind, min_sim, dry_run, return_ids)` | `POST .../map`、`GET .../parts`、`POST .../tags/{tag}/parts` |
| | `adopt_suggestions(index, tag, status, max_parts, min_similarity, thresholds, kind, dry_run, return_ids)` | `GET .../tag-suggestions`、`GET .../parts`、`POST .../tags/{tag}/parts` |
| | `tag_search_results(index, part_id, tag, k, min_score, kind, dry_run, return_ids)` | `POST .../search`、`GET .../parts`、`GET /client-config`、`GET .../parts`、`POST .../tags/{tag}/parts` |
| 登録 | `create_index(name)` | `POST /similarity/index/create` |
| | `register_files(index, paths, folder, recursive, retry_timeouts)` | `POST /files/upload-from-path`、`POST .../jobs/add` |
| | `job_status`、`job_report` | `GET .../jobs/{id}`、`GET .../jobs/{id}/report` |

取り消せない操作（タグの廃止、全タグの一括削除、インデックスやパーツの削除）は
意図的に用意していません。Web アプリで行ってください。

応答はほとんどが数 KB 以内です。`search_similar` で `k` を大きく（最大 500）したときと、`thumbnail_sheet` の画像だけは大きくなるので、`summary_only` や `min_score`、控えめな `limit` を使ってください。一覧には上限、総件数、`has_more` が付きます。
1 回の呼び出しはおよそ 1 分以内に返ります。登録はジョブにして状態を確認する形で、
`compare_parts` と `translation_stability` は `timeout` を受け取り、超えたときは
途中までの結果に `timed_out` を付けて返します。

API の制約に関する注記:

- `compare_parts` と `search_similar` の結果には、`GET /client-config` から読んだ
  `score_profile`（`name` が `v3` または `legacy`、既定の閾値、そのうち暫定値の項目）が
  付きます。スコアの目盛りはチェックポイントで違い、SIGNAL v3 では 0.3 でも十分に
  似ていますが、v2 ではそうではありません。`search_similar` は閾値を送らないので、
  サーバーが profile の既定値を使います。この項目がない古いサーバーでは付きません。
- `embed_part` が返すのはモデル、次元、ボディ数です。embed エンドポイントには
  OBB（oriented bounding box）がありません。
- `list_parts(filename=...)` は、名前フィルターの API がないため、一覧をページ送りして
  探します。`get_part` は 1 件取得の API がないため、最初に一覧全体を読み、約 5 分間
  保持します。戻り値には `paths` が付きます。
- `map_clusters`、`map_tree`、`map_catalogue`、`tag_suggestions` は大きな結果を要約し、
  ページングして返します（1 回 100 行まで）。`map_clusters` のクラスタ番号は Web UI と
  同じです（`cluster` = API の値 + 1、`-1` は Outliers）。座標は返しません。
  `map_tree` の深さはルートを 1 と数え、ツリーの `L1`、`L2` 表示と同じです。`part_id`
  を渡すと、その部品を含むノードの経路と、各ノードでその部品と同じタグを持つ件数を
  返します。`tag_suggestions` は、エンドポイントに `status` の絞り込みとオフセットが
  ないため、一覧全体を 1 回取得して MCP 側で絞り込み・ページングします。提案の採用は
  しません。タグ付けは `tag_parts` で行ってください。
- 一括タグ付けのツールは、Web アプリの「Tag…」と同じように、ツリーのノード、クラスタ、
  1 つのタグの提案、1 つの部品の類似検索結果を指定するだけでタグを付けます。対象はタグなしの
  部品だけです（1 部品 1 タグ。何かタグが付いている部品は飛ばして数え、上書きしません）。
  既定は `kind` が `part` の部品だけです。応答は件数の要約（`requested`、`tagged`、
  タグ別の上位 5 を含む `skipped_already_tagged`、`skipped_kind`）で、ID は返しません。
  `return_ids=true` のときだけ、付けた ID を最大 100 件返します。`dry_run=true` は書き込まずに
  同じ要約を返すので、先に規模を確かめてください。実際の書き込みの前には一覧を読み直し、
  500 件ずつ送ります。取り消しは `untag_parts` で行います。
- `search_similar` は `k` を 500 まで受け付け、`min_score`、`untagged_only`、
  `kind`、`summary_only`（ヒット一覧の代わりに件数、スコアの最小・最大・中央値、タグ別件数）を
  指定できます。各ヒットには `tags` が付きます。`untagged_only` はサーバーの `tagged=false` を
  使いません。この絞り込みは候補を最大 200 件しか取らない
  （`index_registry._TAG_FILTER_OVERFETCH_MAX`）ため、200 件を超えるヒットが返らなかったからです。
  MCP 側で絞り込みなしの順位を取り、キャッシュした一覧でタグ付きの部品を除き、タグなしの
  ヒットが `k` 件になるまで候補数を広げます（最大で `k` + タグ付き部品の数、上限 5000）。
  `tag_search_results` も同じ検索を使います。
- `thumbnail_sheet` は、最大 100 件のサムネイルを番号付きの格子状の 1 枚の画像（PNG、大きいときは
  JPEG）にまとめ、番号と part_id・ファイル名・最初のアップロードパス・タグの対応表（JSON）を
  一緒に返します。部品は `part_ids`、`tag`、`node`（`map_tree` と同じ）、`cluster`（UI の番号。
  `map_clusters` と同じ）、`suggest_tag`（`tag_suggestions` と同じ）のどれか 1 つで選びます。
  番号はページをまたいで続きます（`offset` + 1 から）。灰色のマスはサムネイルがない部品です。
  サムネイルは同時に 8 本ずつ取得し、直近の 400 件をメモリに保持します。タグを付け直す前に、
  画像ではなく対応表で part_id を確かめてください。Pillow が必要なので、更新後に `uv sync` を
  もう一度実行してください。
- 応答は MCP のプロセス内にキャッシュします（一覧は約 5 分、マップ・ツリー・カタログは
  約 30 分、提案は約 5 分）。このサーバーからタグを変更すると、キャッシュ内のタグを更新し、
  そのインデックスの提案とカタログのキャッシュを捨てます。Web アプリやほかのクライアント
  での変更は、一覧の期限が切れた後に反映されます。
- `register_files` は各ファイルをパスでアップロードしてからジョブを投入します
  （1 回 500 件まで）。残りは続けて呼び出してください。ジョブは時間切れのファイルを
  2 パス目で再試行します（`retry_timeouts`、既定でオン。1 パスだけにするには
  `false`）。`job_status` は `current_pass` と、パスごとの要約 `passes` を返します。

## 自動起動と `stop_server`

どのツールも、最初に `GET /similarity/index/list` を送ります。応答がなく、
`HOOPS_SIM_AUTOSTART` が有効で、`HOOPS_SIM_PYTHON` が設定され、URL がローカルなら、
`HOOPS_SIM_REPO` で `main.py --host 127.0.0.1 --port <ポート>` を起動し、応答を待ちます。
`main.py` を直接起動するので、Windows の電源スロットリング対象外の設定が
埋め込みワーカーにも効きます。

- Windows では `DETACHED_PROCESS`、`CREATE_NEW_PROCESS_GROUP`、`CREATE_NO_WINDOW` を付けて、
  Linux では `start_new_session` で起動します。MCP サーバーが終了しても動き続けます。
- 出力は `mcp_server/logs/server_<日時>.log` に、PID は `mcp_server/.state/server.json` に
  記録します。
- `stop_server` が止めるのは、ここに記録したサーバー（プロセスツリーごと）だけです。
  ほかの方法で起動したサーバーは止めず、その旨を返します。

`logs/`、`.state/`、`work/` は git の管理対象外です。

## テスト

```bash
python -m pytest mcp_server
```

HTTP はモックで、サーバーは起動しません。
