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
| `capture_raw`    | image  | カメラ生フレーム                                              |
| `capture_debug`  | image  | 生フレームに検出 4 頂点を重ねた診断用                         |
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
