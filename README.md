# irodori-audiobook-sref (`koe-seed`)

> **English Summary:** A Windows-focused local Web UI voice studio and long-form audiobook batch generator for **Irodori-TTS** (`v4.1-Sref` and `v5-Sref` via `speech.cpp` 0.15.1, plus `v5-Small` via PyTorch). Features Sref gacha & blending, auto-cached `.speaker.safetensors` / `.voice.gguf` support across Sref engines, a tagged voice library, non-destructive character casting (`koe_seed_cast.json`) with cross-project voice inheritance, request-level C++ voice-stable mode (`v4.1-Sref` / `v5-Sref`), resumable batch synthesis with tail-cutoff auto-retry guard, and chapter-aware WAV/M4A merging with per-character speed scaling.

---

## 1. 概要・主な機能

**irodori-audiobook-sref**（アプリ名：`koe-seed`）は、日本語 TTS モデル **Irodori-TTS** を使って「声探し・声づくり」から「長編オーディオブックの一括音声生成・結合」までをローカル環境で完結させるための Web UI ツールです。

### 対応エンジン
| エンジン | バックエンド | 特徴・主な用途 |
| --- | --- | --- |
| **v4.1-Sref** | `speech.cpp` (`sref` ブランチ / GGUF) | Sref シード／ブレンド対応、最大 30 秒・25MB 以内の WAV 参照、`.speaker.safetensors`（自動変換キャッシュ）・`.voice.gguf` に対応 |
| **v5-Sref** | `speech.cpp` (`sref` ブランチ / GGUF) | v5 世代 Sref シード／ブレンド対応、最大 120 秒・25MB 以内の WAV 参照・`<whisper>` 等タグ、`.speaker.safetensors`（自動変換キャッシュ）・`.voice.gguf` に対応 |
| **v5-Small** | PyTorch (`Aratako/Irodori-TTS-v5-Small`) | 参照 WAV・`.speaker.safetensors`・`Voice Caption` に対応 |

### 主な機能
- **声づくりスタジオ**
  - **Sref ガチャ＆ブレンド**：ランダム Sref シードの一括試聴、および複数シードの重み付きブレンド（例：`sref:256:0.5,4096:0.5?t=0.9`）。重みは **`-1.0〜2.0` の負の重み（引き算ブレンド）** にも対応し、合計重み（`Σw`）のリアルタイム表示とゼロ和防止チェックを備えています。
  - **多様な参照入力**：参照 WAV ファイル、Speaker Inversion 学習済み `.speaker.safetensors`（`v5-Small`・`v5-Sref`・`v4.1-Sref` 全エンジン対応。`Sref` 系では裏側で `speech.exe voice` により `.voice.gguf` へ自動変換して `temp/_voice_cache/` にキャッシュし、2回目以降は変換ゼロ＆サーバー再起動なしで高速推論）、変換済み `.voice.gguf`（`v5-Sref` / `v4.1-Sref`）、`Voice Caption`（`v5-Small` 専用）、`Style Caption`（`instructions`・演技指示、速度・ステップ数など既存パラメータと併用可能）。
  - **声質安定モード（ON/OFF・`v4.1-Sref` / `v5-Sref`）**：生成ボタン付近の **「声質安定モード」** チェックボックス（既定 OFF）からリクエスト単位で ON/OFF 可能。同一シードで通常版との聴き比べができ、`v5-Small` 選択時は非破壊スキップ＋UI 注記が表示されます。
  - **メモ付き声キープ（声ライブラリ）**：気に入った声を `library/` に性別・お気に入り・メモ付きで保存し、後から復元・バッチ割当が可能。
- **長編オーディオブック向けバッチ生成**
  - **非破壊プロジェクト管理**：入力 JSON（`characters.json` / `lines.json`）は一切書き換えず、キャスティング設定を `koe_seed_cast.json` に独立保存。
  - **別プロジェクトからの声設定引き継ぎ**：未割当（0 件）のプロジェクト読込時は「新規開始 / 既存プロジェクトから引き継ぐ」の 2 択モーダルを表示し、割当済みプロジェクトでもバッチ画面上部の常設ボタン（`📋 別プロジェクトから引き継ぐ`）からいつでも起動できます。日本語の表記揺れ（括弧書き・敬称・中黒・空白・全角半角・別名・部分一致・文字類似度）に対応したマッチング一覧を提示し、承認したキャラのみ「エンジン / 声の指定方法 / 声ソース」を非破壊で反映します（既割当キャラや `Style Caption`・再生速度等は維持）。
  - **声質安定モード（地の文 / セリフ 2 トグル・`v4.1-Sref` / `v5-Sref`）**：バッチ画面で **「地の文」 / 「セリフ」** の 2 系統のみ ON/OFF を切り替え可能（既定どちらも OFF、`koe_seed_cast.json` の `voice_stable` に非破壊保存）。サーバー再起動なしで 1 本のバッチ中に「地の文 ON / セリフ OFF」などをシームレスに混在実行でき、バッチ 1 行試聴にも連動します。
  - **キャラ別の性別指定＆自動初期推定**：読込時に `characters.json` の `gender` や `casting_hint` から初期性別（`男 / 女 / 不明`）を自動推定し、キャラカードのトグルでワンクリック変更・自動保存可能（「📌 キープ」モーダルの初期性別とも連動）。
  - **F0 バンド狙い撃ち＋64次元距離ガード付き Sref 一括割当**：GGUF 内の GMM 事前分布から `speech.exe` 推論なしで音域バンドと 64 次元潜在ベクトル `u` を事前計算（Farthest-Point Sampling）。既存割当を一切壊さず、未割当キャラへ性別帯域に合った被りにくい Sref を一括割当できます（ガチャ温度 `?t=` は `1.00〜1.45`、既定 `1.25`）。
  - **1クリック自動試聴「🎲 性別ガチャ」・「⚡ 個性派ガチャ」・「↩ 戻る」**：
    - **🎲 性別ガチャ**：設定性別の帯域限定＋64 次元距離ガードで新しいシードを引き、「ガチャ後すぐ1行試聴」（既定 ON）が有効なら中尺（15〜45 文字優先）の代表セリフを自動推論・再生します。
    - **⚡ 個性派ガチャ**：通常ガチャとは別枠で、同性バンド内の 2 シードを引き算ブレンド（例：`1.30` と `-0.30`、温度は破綻防止のため上限 `1.10` に自動抑制）してクセのある声を生成します。
    - **↩ 戻る（Undo）**：キャラごとに直近 10 件の Sref と生成済み試聴 WAV を保持し、再推論なしで 1 つ前の声へ復元してそのまま「📌 キープ」できます。
  - **効率的なキャスティング**：`narrator`・地の文担当を上部固定し登場行数順に表示。モブキャラへの一括ランダム Sref 割当や、キャラごとの「1行テスト試聴＆そのまま声ライブラリへキープ」に対応。
  - **エンジン別バッチ実行＆レジューム**：同一エンジン単位でキューをまとめてロード切替を最小化。生成済み WAV のスキップ（レジューム）、失敗行記録（`batch_errors.json`）＆失敗行のみ再試行に対応。
  - **語尾切れ自動リトライガード**：既定 `duration_scale=1.05` に加え、生成音声の末尾エネルギー断絶を自動検出し、別シード／文分割フォールバックで最大 2 回まで自動リトライ（未解消行は `batch_warnings.json` に記録）。
  - **WAV / M4A 結合（Audio Merger）**：章（`source_file`）単位でのファイル分割、WAV 4GB 制限対策（約 3.8 GiB ごとの自動パート分割）、キャラ別再生速度倍率（`0.5x`〜`2.0x`、`ffmpeg` `atempo` フィルタ）に対応。
- **プロセス安全ガード**
  - OS ネイティブの単一インスタンスロックによる**二重起動防止**（強制終了後も stale lock が残らない）。
  - Windows Job Object（`KILL_ON_JOB_CLOSE`）による子プロセス（`speech.exe`）の**孤立・残留防止**と、起動時 GPU VRAM 競合プロセス検知。

### スクリーンショット

#### 声づくりスタジオタブ（Sref シード指定／ブレンド＆声ライブラリ）
![声づくりスタジオ（v5-Sref / 声ライブラリ）](docs/images/studio.png)
*声づくりスタジオ：Sref シード指定・ブレンド・ガチャによる声探し、テスト生成、メモ付き声ライブラリの管理*

#### バッチ生成（オーディオブック制作タブ）
![バッチ生成（オーディオブック制作タブ）](docs/images/batch.png)
*バッチ生成タブ：`examples/sample_project` 読込時のキャスティング一覧・エンジン別声割当・バッチ生成＆WAV/M4A 結合*

---

## 2. 動作環境・セットアップ手順

### 動作環境
- **OS**：Windows 10 / 11（64-bit）
- **Python**：3.10 〜 3.12 推奨
- **GPU**：
  - `v4.1-Sref` / `v5-Sref`：Vulkan 対応 GPU 推奨（`speech.cpp` Vulkan ビルド）
  - `v5-Small`：CUDA 対応 NVIDIA GPU 推奨
- **外部ツール**：
  - **`ffmpeg`**（PATH に通すこと。M4A 出力やキャラ別再生速度変更機能で使用）
  - **`p1atdev/speech.cpp`**（`sref` ブランチ / `0.15.1` 以降）：ビルドした `speech.exe` が必要

### セットアップ手順

#### (1) リポジトリの取得と Python 環境構築
```powershell
git clone https://github.com/rucks1989-blip/irodori-audiobook-sref.git
cd irodori-audiobook-sref
setup.bat
```
`setup.bat` は `.venv/` 作成、PyTorch (CUDA 12.8)・`requirements.txt`・`Aratako/Irodori-TTS` の導入、`vendor/speech.cpp`（`sref` ブランチ）の clone、モデルダウンロードを行います。

#### (2) `speech.cpp`（`sref` ブランチ 0.15.1）のビルドと配置
`v4.1-Sref` / `v5-Sref` を利用するには、**[`p1atdev/speech.cpp`](https://github.com/p1atdev/speech.cpp/tree/sref)（`sref` ブランチ）** をビルドして `bin\speech.exe` に配置する必要があります。

Vulkan バックエンドでビルドする場合のコマンド例（Visual Studio 2022 Build Tools + Ninja + Vulkan SDK 環境）：
```powershell
git clone --branch sref --recurse-submodules https://github.com/p1atdev/speech.cpp.git vendor\speech.cpp
# 声質安定モード（v4.1-Sref / v5-Sref）を有効にする場合は、ビルド前に同梱パッチを適用
git -C vendor\speech.cpp apply ..\..\patches\speech-cpp-voice-stable.patch
cmake -S vendor\speech.cpp -B vendor\speech.cpp\build-vulkan -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_OPENMP=OFF
cmake --build vendor\speech.cpp\build-vulkan --target speech-cli -j
copy vendor\speech.cpp\build-vulkan\speech.exe bin\speech.exe
```
> **確認**：`bin\speech.exe --version` で `speech.cpp 0.15.1` 以降が表示されることを確認してください。必要なランタイム DLL（`vulkan-1.dll` 等）がシステムにない場合は `bin\` に同梱してください。なお、パッチ未適用の `speech.exe` でも `/v1/models` の対応オプション判定により `voice_stable` は自動で安全スキップされます。

#### (3) GGUF モデルの配置先
以下の GGUF モデルを **`models\gguf\`** フォルダに配置します（`setup.bat` 内の Hugging Face ダウンロード処理でも取得できます）。
- `v4.1-Sref` 用：[`Irodori-TTS-884M-sref-v4.1-Q8_0.gguf`](https://huggingface.co/p1atdev/Irodori-TTS-v4.1-Small-Sref-GGUF) → `models\gguf\Irodori-TTS-884M-sref-v4.1-Q8_0.gguf`
- `v5-Sref` 用：[`Irodori-TTS-1.3B-sref-v5-Q8_0.gguf`](https://huggingface.co/p1atdev/Irodori-TTS-v5-Small-Sref-GGUF) → `models\gguf\Irodori-TTS-1.3B-sref-v5-Q8_0.gguf`

#### (4) 設定ファイルと起動
- 初回起動時に `config.json` が存在しない場合は、相対パス基準のデフォルト設定で**自動生成**されます。
- 事前に設定を編集したい場合は、`config.example.json` を `config.json` としてコピーして編集してください。
- 起動は **`start.bat`** をダブルクリック（または `start.bat` を実行）し、コンソールに表示された URL（既定：`http://127.0.0.1:8765`）をブラウザで開きます。

---

## 3. 基本的な使い方

### ステップ 1：声づくりスタジオで声を探す
1. 上部ナビゲーションから使いたいエンジン（`v4.1-Sref` / `v5-Sref` / `v5-Small`）を選択します。
2. Sref ガチャ（ランダム生成）や Sref ブレンド（`-1.0〜2.0` の負の重みによる引き算ブレンド対応・`Σw` リアルタイム表示付き）、または参照ファイル（`.wav` / `.speaker.safetensors` / `.voice.gguf`）を指定してテストセリフを生成・試聴します。
3. 気に入った声が見つかったら、**「声ライブラリに保存」** で名前・性別・メモを付けてキープします。

### ステップ 2：バッチ生成タブでプロジェクトを読み込む
1. **「バッチ生成（オーディオブック）」** タブへ切り替えます。
2. プロジェクトフォルダのパスを入力（または `📁 参照` から選択）して **`📂 読込`** をクリックします。
   - まずは同梱のサンプル [`examples/sample_project`](examples/sample_project) を指定して動作確認できます。
   - 割当済みキャラが 0 件のプロジェクトでは「新規開始 / 既存プロジェクトから引き継ぐ」の 2 択モーダルが表示され、前巻など別プロジェクトから名前が近いキャラの声設定をまとめて引き継げます（割当済みでも上部の **`📋 別プロジェクトから引き継ぐ`** からいつでも実行可能）。

### ステップ 3：キャスティングを行う
1. 読込時に自動推定された各キャラの性別トグル（**`男 / 女 / 不明`**）を必要に応じて調整します。
2. キャラクターごとに、エンジン・声指定方法（`声ライブラリ` / `Sref` / `ファイルパス (.wav / .speaker.safetensors / .voice.gguf)` / `Voice Caption`）・`Style Caption`・再生速度倍率を設定します。
3. 登場行数の少ないモブキャラや未割当キャラは、一括バーの **温度 `?t=`**（既定 `1.25`、`1.00〜1.45`）を確認し、**「🎲 未割当モブ(5行以下)にランダムSref割当」** / **「🎲 全未割当にランダムSref割当」** で性別帯域に合った被りにくい Sref をまとめて割り当てられます（既存の割当済みキャラは維持されます）。
4. 声を引き直したい場合は各キャラ行の **「🎲 性別ガチャ」** または **「⚡ 個性派ガチャ」** をクリックします（`ガチャ後すぐ1行試聴` ON 時は中尺代表セリフを自動生成＆再生）。前の声に戻したいときは **「↩ 戻る」** で再推論なしに復元でき、良い声はそのまま **「📌 キープ」** で声ライブラリへ保存できます。
5. 必要に応じて「3. バッチ生成コントロール」内の **声質安定モード（`地の文` / `セリフ`）** トグルを切り替えます（既定は両方 OFF）。
6. 設定したら **`💾 キャスティング保存`** を押します（`koe_seed_cast.json` に非破壊保存されます）。

### ステップ 4：バッチ生成 → WAV / M4A 結合
1. **「全行（未生成のみ）」** や **「範囲指定」**、**「キャラ別」** を選んでバッチ生成を開始します。
   - 途中で停止・中断しても、次回は生成済み WAV を自動スキップして続きから再開できます。
   - 失敗行が出た場合は **`失敗行のみリトライ`** で再生成できます。
2. 生成完了後、下部の **「WAV / M4A 結合」** パネルで文間ポーズ秒数・出力形式（`WAV` / `M4A` / `両方`）・章ごと分割の有無を選び、結合を実行します。

---

## 4. オーディオブック制作向け JSON フォーマット仕様

プロジェクトフォルダ直下には **`characters.json`** と **`lines.json`** の 2 ファイルが必要です。  
実際の読み込みサンプルは [`examples/sample_project/characters.json`](examples/sample_project/characters.json) と [`examples/sample_project/lines.json`](examples/sample_project/lines.json) を参照してください。

### 4.1 `characters.json` の仕様
ルート形式は **配列 `[...]`** または **`{"characters": [...], "project_id": "..."}`** のどちらにも対応しています。

#### 絶対に必要（必須フィールド）
| フィールド | 型 | 説明 |
| --- | --- | --- |
| `character_id` | `string` | キャラクターの一意な ID。`lines.json` の `speaker_id` と突合されます（例：`"narrator"`, `"haruka"`）。空文字不可。 |

#### あったほうがいいかも（任意・推奨フィールド）
| フィールド | 型 | 説明 |
| --- | --- | --- |
| `display_name` | `string` | UI 上の表示名。省略時は `character_id` が使われます。 |
| `gender` | `string` | `"male"` / `"female"` / `"unknown"`。指定時は初回読込時の初期性別（`男 / 女 / 不明`）に最優先で使用されます。 |
| `role` | `string` | `"narrator"` または `"character"`。`"narrator"` はキャスティング一覧の最上部に固定表示されます。 |
| `casting_hint` | `string` | 声質や演技のヒント（例：`"明るく軽快な若い女性の声"`）。UI の検索対象・キャスティング参考表示に加え、`gender` 省略時の初期性別自動推定にも使われます。 |
| `aliases` | `string[]` | 作品内での別名・愛称リスト。検索対象およびキャラカードのヒント表示に使われます。 |
| `status` | `string` | キャラ分類用メタ情報（UI 表示用。例：`"main"`）。 |
| `line_count` | `number` | 総行数ヒント。省略時は `lines.json` から自動集計されます。 |
| `dialogue_line_count` | `number` | セリフ行数ヒント。省略時は `lines.json` から自動集計されます。 |
| `voice_binding` | `object` | 初期キャスティングの自動プリセット（`koe_seed_cast.json` 未作成時の初回読込に反映）。`engine`, `sref`, `reference_wav`, `speaker_safetensors`, `voice_caption`, `style_caption`（または `instructions`）, `playback_speed` を指定可能。 |

#### 最小サンプル（`characters.json`）
```json
{
  "project_id": "sample_project",
  "characters": [
    {
      "character_id": "narrator",
      "display_name": "ナレーター",
      "role": "narrator",
      "casting_hint": "落ち着いた中性的な語り口"
    },
    {
      "character_id": "haruka",
      "display_name": "ハルカ",
      "role": "character",
      "casting_hint": "明るく軽快な若い女性の声"
    }
  ]
}
```

---

### 4.2 `lines.json` の仕様
ルート形式は **配列 `[...]`** または **`{"lines": [...], "project_id": "..."}`** のどちらにも対応しています。

#### 絶対に必要（必須フィールド）
| フィールド | 型 | 説明 |
| --- | --- | --- |
| `line_id` | `string` | 各行の一意な ID。出力ファイル名（`koe_seed_output/lines/<line_id>.wav`）にそのまま使われるため、Windows ファイル名禁止文字（`\ / : * ? " < > |`）および `..` は使用不可です（例：`"L0001"`）。 |
| `text` | `string` | 読み上げるセリフ・地の文テキスト。空白のみの行は生成時にスキップされます。 |

#### あったほうがいいかも（任意・推奨フィールド）
| フィールド | 型 | 説明 |
| --- | --- | --- |
| `speaker_id` | `string` | 話者の `character_id`。省略時は `"narrator"` として扱われます。`characters.json` に未登録の ID があっても自動でリスト補完されます。 |
| `speaker_name` | `string` | `characters.json` にない `speaker_id` を自動補完する際の表示名フォールバック。 |
| `type` | `string` | `"narration"`（地の文）または `"dialogue"`（セリフ）。省略時は `"dialogue"` 扱い。`"narration"` の行数はキャラソート順やバッジ表示に使われます。 |
| `source_file` | `string` | 原稿ファイル名や章キー（例：`"01_morning.txt"`）。設定しておくと章数カウントや **「章ごと（`source_file` 単位）にファイルを分けて結合」** 機能が有効になります。 |

#### 最小サンプル（`lines.json`）
```json
{
  "project_id": "sample_project",
  "lines": [
    {
      "line_id": "L0001",
      "speaker_id": "narrator",
      "type": "narration",
      "source_file": "01_morning.txt",
      "text": "朝霧が少しずつ晴れ、商店街の看板が朝日に照らされ始めた。"
    },
    {
      "line_id": "L0002",
      "speaker_id": "haruka",
      "type": "dialogue",
      "source_file": "01_morning.txt",
      "text": "「おはよう！今日は思っていたより涼しいね。」"
    }
  ]
}
```

### 4.3 出力フォルダ構成（非破壊）
バッチ実行時、元の `characters.json` / `lines.json` は一切変更されず、同じプロジェクトフォルダ内に以下が生成されます：
```text
<project_dir>/
├── characters.json                 # 元のファイル（読み取り専用・不変）
├── lines.json                      # 元のファイル（読み取り専用・不変）
├── koe_seed_cast.json              # キャスティング設定（非破壊保存）
└── koe_seed_output/
    ├── lines/                      # 行ごとの生成 WAV（<line_id>.wav）
    ├── merged/                     # 結合済み WAV / M4A
    ├── batch_errors.json           # 生成失敗行のエラーログ
    └── batch_warnings.json         # 語尾切れ自動リトライ後も警告が残った行のログ
```

---

## 5. 注意したほうがいいこと（ハマりどころ・制約）

1. **`v4.1-Sref` と `v5-Sref` で同じ Sref 番号を使っても別の声になります**
   - 異なるモデルの潜在空間に紐づくため、同じ `sref:12345` でも `v4.1-Sref` と `v5-Sref` では声質が一致しません。
   - 声ライブラリから別エンジンの声を選択した場合、使用モードが `auto` のときは **保存済み WAV 参照へ自動的にフォールバック** して声を再現する仕様になっています（同じ Sref 番号のまま無理に流用しません）。
2. **参照 WAV に長い中無音（0.5 秒以上など）があるとハルシネーションの原因になります**
   - `Sref` 系エンジンに長い無音を含む参照 WAV を渡すと、生成音声が崩れたり宇宙語（意味不明な発話）になったりしやすくなります。
   - 設定の **「参照WAVの無音自動クリーン化 (`auto_clean_ref_wav`)」を ON（既定値）** にしておくことを強く推奨します。
3. **`v5-Sref` と `v4.1-Sref` の文分割の違い**
   - `v4.1-Sref` は設定／バッチ画面の「文分割」で 3 モード（`off`：分割しない（既定）／`sentence`：句点ごとに分割／`long_110`：長文分割（110文字版））を選択できます（従来の `client_sentence_split` とも後方互換）。
   - **`long_110`（長文分割・110文字版）の仕様**：地の文（およびスタジオ単発生成）は 110 文字以下なら句点が複数あっても分割せず、110 文字を超える場合のみ 110 文字以内の文末記号（`。！？`）→ 読点（`、`）→ 110 文字強制分割の順でチャンク分割します。セリフは声質ブレ防止のため原則分割しませんが、v4 の 30 秒制限によるハルシネーションを防ぐため **120 文字を超える超長台詞のみ** 非常分割し、`koe_seed_output/batch_warnings.json` に記録します。
   - `v5-Sref` は長文・複文の連続読み上げに強い一方、`<whisper>...</whisper>` のようなスコープタグを途中で分割するとタグ構造が壊れるため、**スコープタグを含まない複文のみ自動分割（`auto_split_multi_sentence: true`）** する仕様になっています。
4. **`v5-Sref` / `v4.1-Sref` での `.speaker.safetensors` / `.voice.gguf` 利用と世代一致の注意**
   - 声づくりスタジオ・声ライブラリ・バッチ生成（キャラ割当・1行試聴・本番バッチ）のすべてで、`v5-Small (PyTorch)` だけでなく **`v5-Sref` / `v4.1-Sref`** でも学習済み `.speaker.safetensors`（および変換済み `.voice.gguf`）を利用できます。
   - `.speaker.safetensors` を `v5-Sref` / `v4.1-Sref` へ渡すと、バックエンドが `bin\speech.exe voice` を自動実行して `.voice.gguf` へ変換し、`temp/_voice_cache/` に「モデル指紋＋ファイルハッシュ」キーでキャッシュします。2回目以降は変換ゼロでキャッシュを再利用し、`POST /speech/voices` 経由の動的登録により `speech.exe serve` の再起動なしで即推論できます。`instructions`（Style Caption）、速度（`duration_scale`）、ステップ数、`cfg_scale_speaker` 等の既存パラメータとも併用可能です。
   - **世代一致の制約**：Speaker Inversion 埋め込みは **学習時のベースモデルと同一世代** でのみ利用できます（例：`v5-Small` で学習したファイル → `v5-Sref` / `v5-Small`、`v4.1-Small` で学習したファイル → `v4.1-Sref`）。別世代へ渡した場合は変換時またはロード時にエラーとなります。
   - **サイドカー `*.speaker.meta.json` の任意参照**：`.speaker.safetensors` と同じフォルダに同名の `*.speaker.meta.json`（`model_generation` フィールド）がある場合、ファイル名判定とあわせて世代違いの事前警告表示に活用されます（無い場合もそのまま動作します）。
   - なお、`.voice.gguf` 直接指定は `speech.cpp`（`v5-Sref` / `v4.1-Sref`）専用です（`v5-Small (PyTorch)` では `.speaker.safetensors` または `.wav` をご使用ください）。
5. **引き算ブレンド（負の重み）の目安と注意点**
   - 引き算ブレンドで個性的な声を作る場合の重み目安は **`1.25〜1.35` と `-0.25〜-0.35`**（合計 `1.00` 前後）です（バッチ画面の「⚡ 個性派ガチャ」はこの範囲で同性バンド内ペアを選び、温度 `?t=` も破綻防止のため上限 `1.10` に自動抑制します）。
   - **`-0.50` 未満**の極端な負の重みを指定すると、潜在空間から大きく外れて声質が破綻・濁りやすくなります。
   - すべての重みの合計 `Σw` が `0`（または `|Σw| <= 1e-6 * Σ|w|` の 0 付近）になる指定は正規化できないためエラーになります（スタジオ UI・`speech.cpp` 双方で拒否されます）。
6. **語尾切れ対策と `batch_warnings.json`**
   - 語尾の途中で発話が切れる現象を抑えるため、既定で `default_duration_scale = 1.05` を適用し、さらに生成 WAV 末尾の急激な断絶を検知した場合はシード変更や文分割フォールバックで最大 2 回自動リトライします。
   - リトライ後も末尾断絶の疑いが残った行は `koe_seed_output/batch_warnings.json` に記録されますので、バッチ完了後に必要に応じて個別に再生成してください。
7. **声質安定モード（`v4.1-Sref` / `v5-Sref`）の仕組みと適用範囲**
   - `patches/speech-cpp-voice-stable.patch` を適用してビルドした `speech.exe` に対し、`voice_stable: true` をリクエスト単位で渡すことで有効化されます（① 推論前半ステップでの Speaker Attention Bias `+0.75`、② 途中ステップでの Speaker CFG Probe による外れシード早期打ち切りリトライ、③ デコード波形の非有限値・異常スパイク保護）。
   - 通常時は追加推論を行わないため推論時間はほぼ変わらず、`sref:` 指定・参照 WAV・`.speaker.safetensors`・`.voice.gguf` のすべてに適用されます。
   - `v5-Small (PyTorch)` では対象外（非破壊スキップ）、また未パッチの `speech.exe` を使用している環境でも `/v1/models` の対応オプション判定により自動で安全にスキップされます。
8. **著作権・声の権利に関するご注意**
   - 本ツールで読み込むテキストデータや参照音声（リファレンス WAV 等）は、必ず権利者の許諾を得た範囲または法律上認められた私的利用の範囲でご利用ください。生成音声の公開・配布を行う場合は、各モデル・素材の利用規約および関連法規をご確認ください。

---

## 6. クレジット・ライセンス

### クレジット・謝辞
本ツールは以下の素晴らしいプロジェクト・OSS の上に構築されています。開発者の皆様に深く感謝いたします。
- **[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)**（Aratako 氏）：Irodori-TTS 本体および `Irodori-TTS-v5-Small` / `Semantic-DACVAE-Japanese-32dim`
- **[p1atdev/Irodori-TTS-v4.1-Small-Sref-GGUF](https://huggingface.co/p1atdev/Irodori-TTS-v4.1-Small-Sref-GGUF)** / **[p1atdev/Irodori-TTS-v5-Small-Sref-GGUF](https://huggingface.co/p1atdev/Irodori-TTS-v5-Small-Sref-GGUF)**（p1atdev 氏）：Irodori-TTS Sref 系モデル・GGUF 変換
- **[p1atdev/speech.cpp (`sref` ブランチ)](https://github.com/p1atdev/speech.cpp/tree/sref)** & **[nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp)**：GGUF 推論サーバー `speech.cpp`
- **[FFmpeg](https://ffmpeg.org/)**：音声結合・M4A エンコード・速度調整フィルタ

### ライセンス
本リポジトリのソースコードは [MIT License](LICENSE) のもとで公開されています。

> **重要：** MIT ライセンスは本ツール（`irodori-audiobook-sref`）のソースコードのみに適用され、TTS モデルや外部ツール（`Irodori-TTS`、各 GGUF モデル、`speech.cpp`、`ffmpeg` 等）は各配布元のライセンスに従います。
