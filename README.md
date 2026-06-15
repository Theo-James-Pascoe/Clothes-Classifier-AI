# 洋服画像分類 AI

> **注記**
>
> 本プロジェクトは、英語圏の大学の環境で開発したものです。コード内のコメントはもともと英語で記述されており、日本語への翻訳には機械翻訳を用いています。翻訳後の内容については、自身で確認・修正を行っています。

## 概要

Python と PyTorch を用いた洋服画像の分類システムです。MLP、カスタム VGG16、PyTorch 標準 VGG16 の 3 種類のモデルで学習・推論が可能です。画像分類パイプラインの構築、複数アーキテクチャの比較、学習結果の可視化を扱っています。

## 使用技術

- Python 3.12
- PyTorch / torchvision
- scikit-learn
- TensorBoard

## 必要な環境

- **Python 3.12**
- NVIDIA GPU（CUDA 11.8 対応）を推奨（CPU でも動作しますが、学習・推論に時間がかかります）

## 依存パッケージ

仮想環境（`.venv`）はリポジトリに含めていません。クローン後にローカルで作成し、以下のパッケージをインストールしてください。完全なバージョン固定リストは `Code/requirements.txt` を参照してください。

| パッケージ | 用途 |
|---|---|
| torch, torchvision, torchaudio | 深層学習フレームワーク（CUDA 11.8 ビルド） |
| scikit-learn | 混同行列・評価指標 |
| matplotlib | グラフ・混同行列の描画 |
| numpy | 数値計算 |
| tensorboard | 学習ログの可視化 |
| pillow | 画像読み込み（torchvision 経由） |

### 環境構築

`Code/` ディレクトリで仮想環境を作成し、依存関係をインストールします。

#### Windows

```bat
cd Code
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

#### macOS / UNIX

```bash
cd Code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

GPU を使わない場合は、PyTorch の [公式インストール手順](https://pytorch.org/get-started/locally/) に従い CPU 版を指定してください。

## データセット

学習・推論用の画像データは `Code/Data/` に同梱されています。PyTorch の `ImageFolder` 形式で構成されています。

```
Code/
└── Data/
    ├── train/
    │   └── {クラス名}/
    │       └── *.jpg
    ├── valid/
    │   └── {クラス名}/
    │       └── *.jpg
    └── test/
        └── {クラス名}/
            └── *.jpg
```

## 実行方法

上記の環境構築を完了したうえで、`Code/` ディレクトリから実行してください。

### Windows

```bat
cd Code
.venv\Scripts\activate
python main_entrypoint.py
```

### macOS / UNIX

```bash
cd Code
source .venv/bin/activate
python main_entrypoint.py
```

## 起動メニュー

プログラム起動後、以下のいずれかを選択します。

1. **MLP の学習**
2. **カスタム VGG16 の学習**
3. **PyTorch 標準 VGG16 の学習**
4. **保存済み MLP の読み込み**（`.pth` ファイル）
5. **保存済み CNN の読み込み**（`.pth` ファイル）

## 主なハイパーパラメータ

| 項目 | 値 |
|---|---|
| 画像サイズ | 224 × 224（RGB） |
| バッチサイズ | 64 |
| エポック数 | 10 |
| 学習率 | 2e-4 |

## 出力先

| 内容 | 保存先 |
|---|---|
| TensorBoard ログ | `Code/runs/{タイムスタンプ}/` |
| 混同行列 | `Code/confusion_matrix_output/` |
| モデルチェックポイント | 10 エポックごとに保存 |

### TensorBoard の起動（任意）

```bash
tensorboard --logdir runs
```

## 補足

- エントリーポイント: `Code/main_entrypoint.py`
- 詳細レポート: `Report.ipynb`
- `WORKER_COUNT`（デフォルト 6）などの DataLoader 設定は、CPU コア数の少ない環境では調整が必要な場合があります
- CUDA が利用可能な場合は自動的に GPU を使用します
