"""
fashion_cnn.py
目的: 指定仕様に基づきファッション画像を分類するVGG16ベースの畳み込みニューラルネットワーク（CNN）モデルを定義する
作成者: パスコー・セオ・ジェームズ
"""

# PyTorchを機械学習の基盤フレームワークとして使用する
import torch
# 各モデルはPyTorchの nn.Module を継承する
from torch import nn

class FashionCNN(nn.Module):
    # 主要ハイパーパラメータの定義
    DEFAULT_CONVOLUTION_KERNEL_SIZE = 3
    DEFAULT_MAX_POOLING_KERNEL_SIZE = 3
    DEFAULT_PADDING = 1
    DEFAULT_CONVOLUTION_STRIDE = 1
    DEFAULT_POOLING_STRIDE = 2

    # MAX_POOL_LAYER定数は必須ではないが、可読性向上のために定義している
    MAX_POOL_LAYER = "max pool"
    FULLY_CONNECTED_ARCHITECTURE = [512, 256]
    CONVOLUTION_ARCHITECTURE = [64, 64, MAX_POOL_LAYER,
                                128, 128, MAX_POOL_LAYER,
                                256, 256, 256, MAX_POOL_LAYER,
                                256, 256, 256, MAX_POOL_LAYER]

    # 入力サイズは高さ x 幅で指定する
    def __init__(self, in_class_count=8, in_input_size=(224,224), in_channels=3, in_learning_rate= 1e-3):
        super().__init__()

        self.image_channels = in_channels
        self.class_count = in_class_count
        self.input_size = in_input_size
        self.lr = in_learning_rate

        # ここでネットワーク構造を定義する
        self.net = self.create_architecture(self.CONVOLUTION_ARCHITECTURE, self.FULLY_CONNECTED_ARCHITECTURE, self.image_channels)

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
      optimizer = torch.optim.Adam(self.parameters(), self.lr)
      return optimizer

    def create_architecture(self, in_convolution_config, in_fully_connected_config, in_image_channel_count):
        created_architecture = []

        convolution_layers = self.create_convolution_layers(in_convolution_config, in_image_channel_count)
        created_architecture += convolution_layers

        # 入力サイズが224x224以外に変更された場合、最終畳み込み・プーリング層の出力サイズも変わる
        # その場合にも対応できるよう、全結合層の入力次元を最終畳み込み・プーリング層の出力から自動算出する
        flattened_size = self.determine_flattened_size(created_architecture)
        created_architecture.append(nn.Flatten())

        fully_connected_layers, last_fully_connected_output_count = self.create_fully_connected_layers(in_fully_connected_config, flattened_size)
        created_architecture += fully_connected_layers

        created_architecture += [nn.Linear(last_fully_connected_output_count, self.class_count)]

        return nn.Sequential(*created_architecture)

    # 設定（CONVOLUTION_ARCHITECTURE）に基づき畳み込み層の構造を作成する
    def create_convolution_layers(self, in_config, in_starting_input_count):
        convolution_layers = []
        input_channel_count = in_starting_input_count

        for layer in in_config:
            if layer == self.MAX_POOL_LAYER:
                convolution_layers += [nn.MaxPool2d(kernel_size=self.DEFAULT_MAX_POOLING_KERNEL_SIZE, stride=self.DEFAULT_POOLING_STRIDE)]
            else:
                convolution_layer = nn.Conv2d(input_channel_count, layer,
                                              kernel_size=self.DEFAULT_CONVOLUTION_KERNEL_SIZE,
                                              stride=self.DEFAULT_CONVOLUTION_STRIDE,
                                              padding=self.DEFAULT_PADDING)

                convolution_layers.append(convolution_layer)
                convolution_layers.append(nn.ReLU(inplace=True))

                input_channel_count = layer

        return convolution_layers

    # 最終畳み込み・プーリング層の出力から、全結合層の入力次元を求めるメソッド
    def determine_flattened_size(self, in_convolution_layers):
        # 畳み込み・プーリング・Flatten層のみで構成する一時モデルを構築する
        convolution_network = nn.Sequential(*in_convolution_layers, nn.Flatten())

        # 実データと同じ入力サイズのダミー画像を作成する
        # 画像はテンソルで表現できるため、torch.zerosを使用する
        dummy_image = torch.zeros(1, self.image_channels, self.input_size[0], self.input_size[1])

        # ダミー画像をネットワークに通して出力を得る
        flattened_output = convolution_network(dummy_image)

        # Flatten後の特徴量数（全結合層への入力数）を返す
        return flattened_output.shape[1]

    # 設定に基づき全結合層の構造を作成するメソッド
    # 設定は FULLY_CONNECTED_ARCHITECTURE を参照
    @staticmethod
    def create_fully_connected_layers(in_config, in_starting_input_count):
        fully_connected_layers = []
        input_channel_count = in_starting_input_count

        for layer in in_config:
            fully_connected_layer = nn.Linear(input_channel_count, layer)
            fully_connected_layers += [fully_connected_layer, nn.ReLU(inplace=True)]
            input_channel_count = layer

        return fully_connected_layers, input_channel_count
