"""
fashion_mlp.py
目的: 指定仕様に基づきファッション画像を分類するMLP（多層パーセプトロン）モデルを定義する
作成者: パスコー・セオ・ジェームズ
"""

# PyTorchを機械学習の基盤フレームワークとして使用する
import torch
# 各モデルはPyTorchの nn.Module を継承する
from torch import nn

class FashionMLP(nn.Module):
    # 隠れ層の構造（ニューロン数）を変更する箇所
    HIDDEN_LAYER_ARCHITECTURE = [512, 256, 96, 48]

    def __init__(self, in_class_count=8, in_input_size=(224,224), in_channels=3, in_learning_rate=1e-3):
        super().__init__()

        self.class_count = in_class_count
        self.input_size = in_input_size[0] * in_input_size[1] * in_channels
        self.lr = in_learning_rate

        self.net = self.create_architecture(self.HIDDEN_LAYER_ARCHITECTURE, self.input_size, self.class_count)

    # 順伝播（forward）を行う
    def forward(self, x):
        # 入力xから出力を計算して返す
        return self.net(x)

    # 交差エントロピー損失を用いる
    def loss(self, y_hat, y):
        fn = nn.CrossEntropyLoss()
        return fn(y_hat, y)

    # Adamオプティマイザを用いる
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), self.lr)

    # 設定（本プログラムではHIDDEN_LAYER_ARCHITECTURE）に基づきネットワーク構造を作成する
    @staticmethod
    def create_architecture(in_config, in_input_count, in_class_count):
        created_architecture = []
        input_channel_count = in_input_count
        created_architecture.append(nn.Flatten())

        for layer in in_config:
            fully_connected_layer = nn.Linear(input_channel_count, layer)
            created_architecture += [fully_connected_layer, nn.ReLU(inplace=True)]
            input_channel_count = layer

        created_architecture.append(nn.Linear(input_channel_count, in_class_count))

        return nn.Sequential(*created_architecture)
