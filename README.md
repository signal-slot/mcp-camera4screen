# mcp-camera4screen

USB カメラを覗き込んでいる「液晶画面」だけを切り出して生成 AI に渡す
MCP サーバー。

カメラの生映像をそのまま渡すのではなく、画面の 4 隅を自動検出し、
透視変換 (perspective transform) で正対した画像にしてから返す。
人間が変換後のプレビューをブラウザで眺めながら、AI に「もう少し右に寄せて」
「縦長になってるから 90 度回して」などと微調整を指示できる。

> Note on terminology: 厳密にはアフィン変換ではなく **透視投影変換**
> (`cv2.getPerspectiveTransform`)。カメラを画面に対して斜めに構えると
> 台形歪みが出るため、6 自由度のアフィンでは矩形に戻せず、8 自由度の
> 透視投影が必要。

## ツール

| Tool             | 戻り値 | 用途                                                          |
| ---------------- | ------ | ------------------------------------------------------------- |
| `capture_screen` | image  | 検出 → 透視変換した画面画像。微調整パラメータ多数             |
| `capture_burst`  | images | 検出/チューニングを初回1回だけ行い、warp を使い回して rectified 画像を連写。`count` / `interval_ms` 指定 |
| `capture_raw`    | image  | カメラ生フレーム                                              |
| `capture_debug`  | image  | 生フレームに検出 4 頂点を重ねた診断用                         |
| `open_camera`    | text   | カメラを open してこのサーバーが所有する                      |
| `close_camera`   | text   | カメラを release して他プロセスに譲る                         |
| `color_profile_status` | text | 現在の色補正状態 (保存済みプロファイル有無)                |
| `generate_color_calibration_chart_file` | text | フルスクリーン表示用の色校正チャート PNG を書き出す |
| `calibrate_color_profile` | text | 校正チャートから色プロファイルを作って保存               |
| `calibrate_color_from_swatches` | text | 利用側が知っている正解色スウォッチから色プロファイルを作る |
| `clear_color_profile_state` | text | 保存済み色プロファイルを削除して自動補正へ戻す         |
| `list_cameras`   | text   | 動作確認できた `/dev/video*` を列挙                           |
| `preview_url`    | text   | ライブプレビューページの URL                                  |

### `capture_screen` の微調整パラメータ

- `camera_index` — `/dev/videoN` の N
- `output_width` / `output_height` — 出力解像度を強制
- `margin_ratio` — 検出枠を内側 (正値) / 外側 (負値) に縮め/広げる
- `rotation_degrees` — 出力を回転 (90/180/270 は厳密)
- `flip_horizontal` / `flip_vertical`
- `min_area_ratio` — 候補とみなす最小面積比 (デフォ 0.05)
- `manual_corners` — 自動検出を上書きする 4 頂点 `[[x,y], ...]`
- `capture_width` / `capture_height` — カメラ側の取り込み解像度
- `image_format` (`png` | `jpeg`), `jpeg_quality`

`manual_corners` は順番不問。内部で TL, TR, BR, BL に並べ直す。

## プレビュー

サーバー起動と同時に `http://127.0.0.1:8765/` を立ち上げる。ブラウザで開くと:

- 左: AI に渡している「補正後の画面」
- 右上: カメラ生映像
- 右下: 検出した 4 頂点を重ねた図

500ms ごとに自動更新するので、AI に `capture_screen(...)` を呼ばせて
結果を眺めながら指示を返せる。

ポート競合時は `MCP_CAMERA4SCREEN_PORT` で変更可。`8765–8815` を順に試す。

## カメラの open / close

このサーバーは live preview のためにカメラを開き続けることがある。
他プロセスと共有したい場合は `close_camera()` で release し、使い終わったら
`open_camera()` または各 `capture_*` ツールで再度 open する。

## 色の補正

このサーバーでは色補正を 3 段で扱う。

1. カメラ制御
   `auto_tune` が露出・WB・彩度を閉ループ調整する。
2. 自動正規化
   `capture_screen` は rectified 後の LCD 領域から黒点/白点を推定し、
   無校正時でも標準的な sRGB へ寄せる。
3. 校正プロファイル
   一度プロファイルを作ると、以後の `capture_screen` とライブ preview
   の rectified 画像に同じ補正が適用される。

### 1回限りのチャート校正

1. `generate_color_calibration_chart_file()` で PNG を作る
2. その PNG を対象 LCD にフルスクリーン表示する
3. `calibrate_color_profile()` を呼ぶ

これで既知の 24 色パッチから `黒点 / 白点 / ガンマ / RGB ゲイン` を推定し、
状態ファイルへ保存する。デフォルトでは色を混ぜる `3x3` 行列は使わない。

### 利用側エージェントからの色校正

利用側が「いま画面に何色を描いているか」を知っているなら、
`calibrate_color_from_swatches(...)` が使える。

各 swatch は rectified 後画像の正規化座標で指定する:

```json
[
  { "x": 0.00, "y": 0.00, "width": 0.33, "height": 0.50, "rgb": [0, 0, 0], "label": "black" },
  { "x": 0.33, "y": 0.00, "width": 0.33, "height": 0.50, "rgb": [255, 255, 255], "label": "white" },
  { "x": 0.66, "y": 0.00, "width": 0.33, "height": 0.50, "rgb": [255, 0, 0], "label": "red" },
  { "x": 0.00, "y": 0.50, "width": 0.33, "height": 0.50, "rgb": [0, 255, 0], "label": "green" },
  { "x": 0.33, "y": 0.50, "width": 0.33, "height": 0.50, "rgb": [0, 0, 255], "label": "blue" },
  { "x": 0.66, "y": 0.50, "width": 0.33, "height": 0.50, "rgb": [128, 128, 128], "label": "gray" }
]
```

最低 3 swatch 必須だが、実用上は `black / white / R / G / B / gray` 以上を推奨。
`「真っ赤を表示しているのに少し濁る」` ようなケースでは、利用側が既知の
UI 色を数点渡すことで、その環境専用の補正を作れる。
こちらもデフォルトは `色相を回さない` 保守的な補正で、強い混色補正は
`allow_mixing=true` を明示したときだけ使う。

## インストール

```bash
uv venv
uv pip install -e .
```

OpenCV は `opencv-python` を入れるので V4L2 が必要。Linux で `/dev/video*`
が見えていれば動く。

## 起動 (単独)

```bash
.venv/bin/mcp-camera4screen
# あるいは
.venv/bin/python -m mcp_camera4screen
```

stdio で MCP プロトコルを話す。

## Claude Code への登録

```bash
claude mcp add camera4screen -- /full/path/to/.venv/bin/mcp-camera4screen
```

または `~/.claude.json` / `~/.config/claude-code/config.json` 相当に:

```json
{
  "mcpServers": {
    "camera4screen": {
      "command": "/full/path/to/.venv/bin/mcp-camera4screen",
      "env": {
        "MCP_CAMERA4SCREEN_PORT": "8765"
      }
    }
  }
}
```

## 典型的な対話フロー

1. ユーザー: 「プレビューを開いて」 → AI が `preview_url()` を呼んで URL を返す
2. ユーザーがブラウザで URL を開く
3. ユーザー: 「画面を撮って中身を読んで」 → AI が `capture_screen()` を呼ぶ
4. プレビューが更新される
5. ユーザー: 「枠が外側に外れてる、`margin_ratio=0.02` で取り直して」
6. AI が `capture_screen(margin_ratio=0.02)` を再実行
7. うまく検出できない場合: `capture_debug()` で 4 頂点を確認 →
   `manual_corners=[[x1,y1],...]` で手動指定

## 制限

- 画面の 4 辺がフレーム内に収まっている必要がある (一部が切れていると検出失敗)
- 画面が他の矩形物 (ポスター、紙、モニターの台座) より小さいと誤検出しうる
  → そのときは `capture_debug` で確認後 `manual_corners` で上書きする
