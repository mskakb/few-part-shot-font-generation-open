# Few-Part-Shot Font Generation

[English](README.md) | 日本語

**Few-Part-Shot Font Generation**
（Masaki Akiba, Shumpei Takezaki, Daichi Haraguchi, Seiichi Uchida）の公式実装である．
論文：[arXiv:2509.10006](https://arxiv.org/abs/2509.10006)

通常の few-shot フォント生成では，スタイルの参照として数文字分のグリフ全体が必要になる．
本モデルは代わりに，少数の**部分形状**（グリフから切り出した小さなパッチ）から，
そのフォントの大文字 26 文字すべてを生成する．

```
google/fonts のチェックアウト
  ⓪ prepare_google_fonts.py   ライセンスで絞り込み → フォントごとに大文字 26 文字のグリフ (128x128)
  ① build_parts.py       SIFT キーポイント → K-medoids → フォントごとに K 個のパーツ (32x32 または 64x64)
  ② train_encoder.py     Stage 1: DeepSets スタイルエンコーダ，InfoNCE による事前学習
  ③ train_diffusion.py   Stage 2: 文字クラスとスタイルで条件付けた diffusion U-Net
  ④ generate.py          DDIM サンプリング (200 ステップ) → 一覧画像
  ⑤ evaluate.py          L1 / local L1 / SSIM / MS-SSIM / StyleFID / ContentFID
```

## インストール

Python 3.11 と [uv](https://docs.astral.sh/uv/) が必要．

```bash
git clone https://github.com/mskakb/few-part-shot-font-generation-open.git
cd few-part-shot-font-generation-open
uv sync
```

PyTorch は CUDA 12.4 の wheel インデックスからインストールされる（`pyproject.toml` で指定）．
別の CUDA バージョンや CPU のみの環境では，`uv sync` の前に `[[tool.uv.index]]` を変更する．

[Weights & Biases](https://wandb.ai/) へのログ送信は任意である．`wandb` をインストールし，
学習スクリプトに `--wandb-project <name>` を渡すと有効になる．指定しなければ外部には何も送信されない．

## データセット

論文では [Google Fonts](https://fonts.google.com) の大文字 26 文字
（1,804 ファミリー / 6,796 フォント）を 128x128 のビットマップに描画して用いている．
`scripts/prepare_google_fonts.py` は [google/fonts](https://github.com/google/fonts)
リポジトリのチェックアウトからこれを作成する：

```bash
git clone --depth 1 https://github.com/google/fonts.git ~/google_fonts
uv run python scripts/prepare_google_fonts.py --repo ~/google_fonts --workers 16
```

* **ライセンス．** `METADATA.pb` のライセンスが OFL または Apache 2.0 のファミリーのみを使う
  （`--licenses` で変更可能）．UFL と CC-BY-SA のファミリーは除外する．
* **フォント．** Google Fonts の配信単位と同じく，ファミリー・ウェイト・スタイルごとに 1 フォントとする．
  可変フォントは `wght` の範囲内にある標準ウェイト（100–900）ごとにインスタンス化する．
  ファミリーは `latin` サブセットを宣言している必要がある．
* **チェック．** cmap に文字が欠けている，描画結果が空白になる，別の文字と同一の描画になる，
  のいずれかに当たるフォントは除外する．
* **描画．** フォントサイズ 96，パディング 8 で，インクのバウンディングボックスを中央に配置し，
  大きすぎる場合は縮小する．[font2dataset](https://github.com/mskakb/font2dataset) と同じ設定である．

2026 年 10 月時点では 1,845 ファミリー / 7,524 フォントになる（論文執筆後にリポジトリが増えたため）．
検討したすべてのフォントについて，ライセンス，元ファイル，除外した場合はその理由を
`data/google_fonts.parquet` に記録している．

他のソースのグリフも使える．`data/glyphs/` に 1 グリフ 1 ファイルでフラットに置き，次の名前にする：

```
{family}_{variant}_{category}_{char}.png      例:  Zen Old Mincho_500_serif_A.png
```

ファイル名は右から分割するため，ファミリー名にアンダースコアを含めてもよい．
`config/data.yaml` に列挙された文字（デフォルトは A–Z）だけが使われる．

フォントは**ファミリー単位**で分割するため，同じ書体が複数の分割に現れることはない．
デフォルトの比率で，論文と同じ train / valid / test = 1,443 / 181 / 180 ファミリーになる．

## 論文の再現

実験パラメータはすべて `config/` にあり，デフォルトは論文の値である．
実行時の設定（デバイス，出力ディレクトリ，ワーカー数）はコマンドライン引数で指定する．
各スクリプトは `--help` で全オプションを表示する．

### ⓪ グリフ画像

[データセット](#データセット) を参照．

### ① パーツ抽出

```bash
uv run python scripts/build_parts.py --parts-config config/parts_32.yaml --workers 8
uv run python scripts/build_parts.py --parts-config config/parts_64.yaml --workers 8
```

`data/` 以下に次のファイルが作られる：

| パス | 内容 |
|---|---|
| `fonts.parquet` | 1 フォント 1 行．ファミリーと分割を含む |
| `glyphs.parquet` | 1 グリフ画像 1 行 |
| `parts_{size}/` | 抽出したパーツ画像（`parts_128.yaml` ではパーツがグリフそのものなので作られない） |
| `parts_{size}.parquet` | 1 パーツ 1 行．元の文字，キーポイント，SIFT 記述子 |

SIFT の出力は OpenCV のバージョンに依存するため，キーポイントと記述子を保存している．
これにより，マシンが変わってもパーツ選択を再現できる．

### ② Stage 1：スタイルエンコーダ

```bash
uv run python scripts/train_encoder.py \
    --parts-config config/parts_32.yaml --save-dir runs/encoder_32
```

### ③ Stage 2：diffusion モデル

```bash
uv run python scripts/train_diffusion.py \
    --parts-config config/parts_32.yaml \
    --encoder-checkpoint runs/encoder_32/best.pt --save-dir runs/diffusion_32
```

論文と同じく，バッチサイズ 64 で約 200k イテレーション学習する．エンコーダも U-Net と一緒に学習を続ける．
`--resume runs/diffusion_32/last.pt` で再開できる．

64x64 のモデルは `config/parts_64.yaml` で ② と ③ を繰り返す．パーツサイズごとに別々に学習したモデルとなる．

### ④ 生成（Fig. 6, Fig. 7）

```bash
uv run python scripts/generate.py \
    --parts-config config/parts_32.yaml --checkpoint runs/diffusion_32/best.pt \
    --num-parts 1 13 26 --samples-per-k 3 --num-fonts 2 --out-dir runs/generated_32
```

1 つのパーツ集合でアルファベット全体を条件付けるため，`sheet.png` の各行を文字ごとに比較できる．
パーツサイズを比較する（Fig. 6）には，parts config ごとに 1 回ずつ実行する．

### ⑤ 評価（Fig. 8, Fig. 9, Table 1）

StyleFID と ContentFID は，[font_translator_gan](https://github.com/ligoudaner377/font_translator_gan)
に倣い，train 分割で学習した 2 つの ResNet-50 分類器の特徴空間で測る：

```bash
uv run python scripts/train_classifier.py --mode style   --save-dir runs/cls_style
uv run python scripts/train_classifier.py --mode content --save-dir runs/cls_content
```

その後，各パーツサイズを同じ出力ディレクトリに評価する：

```bash
for size in 32 64; do
  uv run python scripts/evaluate.py \
      --parts-config config/parts_${size}.yaml \
      --checkpoint runs/diffusion_${size}/best.pt \
      --num-parts 1 13 26 \
      --style-classifier runs/cls_style/best.pt \
      --content-classifier runs/cls_content/best.pt \
      --out-dir runs/eval
done
```

| 出力 | 内容 |
|---|---|
| `results_ps{size}_k{K}.parquet` | 画像ごとの指標 |
| `summary.json` | (パーツサイズ, K) ごとの各指標の平均，および StyleFID / ContentFID |
| `fig8_metrics_vs_k.png` | Fig. 8：K に対する L1 / local L1 / SSIM（パーツサイズごとに 1 本の線） |
| `fig9_classwise_ps{size}_k{K}.png` | Fig. 9：文字クラスごとの L1 |

各テストグリフを条件付けるパーツは固定シードで一度だけ選び，`data/testset_*.parquet` にキャッシュする．
そのため，すべてのモデルが同じ入力で評価される．
Table 1 の "Ours (K = 13)" の行は `summary.json` の `ps32_k13` に対応する．

local L1 は，どのパーツサイズでも，正解グリフの SIFT キーポイント周辺の 24x24 領域を比較する．
論文には領域サイズが書かれていないため，128px の描画サイズでの 32x32 パーツを
96px の生成サイズに換算した 24 としている．

#### "Ours as 1-shot"（Table 1）

1-shot 版は，グリフ全体をパーツとして使う同じモデルである．
`config/parts_128.yaml` はパーツを抽出せず，フォントの全グリフ画像をそれぞれ 1 つのパーツとして登録する．
学習でも評価でも，対象文字自身のグリフが参照として与えられることはない．

```bash
P="--parts-config config/parts_128.yaml"
uv run python scripts/build_parts.py $P
uv run python scripts/train_encoder.py $P --save-dir runs/encoder_128
uv run python scripts/train_diffusion.py $P \
    --encoder-checkpoint runs/encoder_128/best.pt --save-dir runs/diffusion_128
uv run python scripts/evaluate.py $P --checkpoint runs/diffusion_128/best.pt \
    --num-parts 1 \
    --style-classifier runs/cls_style/best.pt \
    --content-classifier runs/cls_content/best.pt \
    --out-dir runs/eval_1shot
```

`--out-dir` は別にすること．同じにすると Fig. 8 にこの版の 3 本目の線が加わる．

FID の計算にはグループ（StyleFID ではフォント，ContentFID では文字）ごとに 2 枚以上の画像が必要で，
それより少ないグループはスキップする．MS-SSIM は 41x41 以上の画像が必要で，満たさない場合は `null` となる．

### 含まれないもの

Table 1 のベースライン（FontDiffuser と FANnet+DM）はこのリポジトリに含まれない．
それらの数値は論文に記載したものである．

## 実行結果の確認

学習曲線は保存ディレクトリの `metrics.jsonl` に書き出される（`--wandb-project` を指定した場合は
Weights & Biases にも送られる）．`evaluate.py --save-images` で生成したすべてのグリフを保存でき，
テストセット全体では時間がかかりすぎる場合は `--max-fonts N` で固定のランダムな N フォントだけを評価できる．

```bash
uv run python scripts/analyze.py runs/small_12h        # ターミナルに表を表示し CSV を出力
uv run python scripts/build_viewer.py runs/small_12h   # ブラウザ用ビューワーを作成
python -m http.server -d runs/small_12h 8000           # http://localhost:8000/viewer/ を開く
```

ビューワーには，各ステージの所要時間，データセットの構成，学習曲線，途中のチェックポイントでのサンプル，
最終的な一覧画像，評価結果（Fig. 8・9 相当，カテゴリ別）と論文の Table 1 の比較，
指標で絞り込み・並べ替えできるサンプルブラウザ，各フォントの抽出パーツ（Fig. 5）が表示される．
学習中を含め，いつでも作り直せる．

## 小規模実験

`experiments/small_12h.sh` は Google Fonts の準備からビューワーまでパイプライン全体を実行する．
RTX A6000 1 枚で約 9 時間かかる：

```bash
nohup bash experiments/small_12h.sh > runs/small_12h.out 2>&1 &
```

論文との違いは，Stage 2 が約 200k ではなく 150k イテレーションであること，パーツサイズが 32 のみであること，
評価がテストフォントのうち固定の 200 フォントであることの 3 点である．
各ステージは完了マーカーを残すため，中断した場合はスクリプトを再実行すれば続きから再開する．
コミットとローカルの変更は実行結果と一緒に保存される（`code_commit.txt`, `code.diff`）．

## 設定の変更

config の値は `--set {config}.{key}={value}` でコマンドラインから上書きできる．
`{config}` は `data`, `parts`, `encoder`, `diffusion` のいずれかである：

```bash
uv run python scripts/train_diffusion.py \
    --set diffusion.train.batch_size=32 --set diffusion.train.iterations=1000 ...
```

小さなデータセット（十数ファミリーで十分）で一通り動作を確認するには：

```bash
uv run python scripts/build_parts.py --workers 4
uv run python scripts/train_encoder.py --save-dir runs/smoke_enc \
    --set encoder.train.batch_size=4 --set encoder.train.max_epochs=2
uv run python scripts/train_diffusion.py --save-dir runs/smoke_dm \
    --encoder-checkpoint runs/smoke_enc/best.pt \
    --set diffusion.train.batch_size=4 --set diffusion.train.iterations=20 \
    --valid-every 10 --valid-iters 2 --save-every 10
uv run python scripts/evaluate.py --checkpoint runs/smoke_dm/best.pt \
    --num-parts 1 4 --num-steps 5 --out-dir runs/smoke_eval
```

## リポジトリ構成

```
config/             実験パラメータ (YAML)
experiments/        パイプライン全体を通す実験スクリプト
scripts/            コマンドラインのエントリポイント（①–⑤，分析，ビューワー）
src/fps/
  config.py         型付きの config スキーマと読み込み
  data/             パーツ抽出，Parquet 索引，データセット，固定テストセット
  models/           スタイルエンコーダと diffusion U-Net / DDIM サンプラ
  training/         Stage 1・Stage 2 の学習ループ
  evaluation/       評価指標，生成，FID，図
  report/           analyze.py とビューワー用の実行サマリ
```

## 引用

```bibtex
@inproceedings{akiba2025fewpartshot,
  title     = {Few-Part-Shot Font Generation},
  author    = {Akiba, Masaki and Takezaki, Shumpei and Haraguchi, Daichi and Uchida, Seiichi},
  booktitle = {ICDAR 2025 Workshop on Machine Learning (ICDAR-WML)},
  address   = {Wuhan, China},
  year      = {2025}
}
```

## ライセンス

コードは [MIT License](LICENSE) で公開している．Google Fonts のフォントは含まれておらず，
各フォントはそれぞれのライセンス（OFL または Apache 2.0）に従う．ライセンスはフォントごとに
`data/google_fonts.parquet` に記録している．
