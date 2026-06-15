"""
fashion_torch_cnn.py
目的: torchvision の VGG16（CNN）をラップするクラスを定義する
作成者: パスコー・セオ・ジェームズ
"""

# PyTorchを機械学習の基盤フレームワークとして使用する
import torch
# 各モデルはPyTorchの nn.Module を継承する
from torch import nn

from torchvision import models

class FashionTorchCNN(nn.Module):

    def __init__(self, in_class_count=8, in_learning_rate=1e-3):
        super().__init__()

        # 既存のVGG16実装を利用する
        self.model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)

        # 標準VGG16は1000クラス分類だが、本データセットは8クラスのため、
        # 事前学習済みモデルの最終分類層を指定クラス数向けに差し替える

        # 出力層への入力特徴量数を取得し、新しい層を正しく構成する
        input_count_into_output_layer = self.model.classifier[6].in_features
        # 入力次元とクラス数に合わせた新しい全結合層を出力層として設定する
        self.model.classifier[6] = nn.Linear(input_count_into_output_layer, in_class_count)

        self.lr = in_learning_rate

    # 順伝播（forward）を行う
    def forward(self, x):
        # 入力xから出力を計算して返す
        return self.model(x)

    # 交差エントロピー損失を用いる
    def loss(self, y_hat, y):
        fn = nn.CrossEntropyLoss()
        return fn(y_hat, y)

    # Adamオプティマイザを用いる
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), self.lr)
        return optimizer
