"""
main_entrypoint.py
目的: AIシステムのエントリーポイント（メインプログラム）
作成者: パスコー・セオ・ジェームズ
"""

# 依存ライブラリのインポート

import torch

import torchvision
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader

# 結果の可視化に使用する
import matplotlib.pyplot as plt
# データ処理全般に使用する
import numpy as np

# TensorBoardのタイムスタンプ生成に使用する
import time
from torch.utils.tensorboard import SummaryWriter

from trainer import Trainer
from fashion_mlp import FashionMLP
from fashion_cnn import FashionCNN
from fashion_torch_cnn import FashionTorchCNN

# Pythonに組み込み定数はないが、大文字名は定数を表す慣習

TRAINING_DATA_DIRECTORY = "Data/train"
VALIDATION_DATA_DIRECTORY = "Data/valid"
TEST_DATA_DIRECTORY = "Data/test"

# 主要ハイパーパラメータを定数化しておくと、調整が容易になる
LEARNING_RATE = 2e-4
BATCH_SIZE = 64
EPOCH_COUNT = 10

# 224x224 RGB（3チャンネル）画像はVGG16の想定入力サイズであり、本ネットワークの基準でもある
RESIZE_WIDTH = 224
RESIZE_HEIGHT = 224
CHANNEL_COUNT = 3

EPOCH_SAVE_FREQUENCY = 10
# 以下のパラメータは実行環境向けに調整済み。別環境では変更が必要な場合がある
WORKER_COUNT = 6
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 画像を表示するメソッド
# 参考実装をベースに作成
def imshow(img):
    # GPU上のテンソルをCPUへ移動する
    img = img.cpu().detach()
    # 正規化を元に戻す
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

# 画像に前処理（Transform）を適用するメソッド
# 参考実装をベースに作成
def setup_transform():
    determined_transform = transforms.Compose([
        # 画像を扱いやすいサイズへリサイズする
        transforms.Resize((RESIZE_WIDTH, RESIZE_HEIGHT)),
        # 画像をテンソルに変換する
        transforms.ToTensor(),
        # 各チャンネルを正規化する
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    return determined_transform

# 起動時のモデル選択メニューを処理するメソッド
def prompt_model_choice(in_classification_classes):
    loaded_model = False

    while True:
        choice = input(
            "Please select the model to train and output for"
            "\n1: MLP"
            "\n2: Custom VGG16 Implementation"
            "\n3: PyTorch VGG16 Implementation"
            "\n4: Load previously trained MLP model (.pth file)"
            "\n5: Load previously trained CNN model (.pth file)\n")

        # MLPを学習して結果を出力する
        if choice == "1":
            decided_model = FashionMLP(in_class_count=len(in_classification_classes),
                                       in_input_size=(RESIZE_WIDTH, RESIZE_HEIGHT),
                                       in_channels=CHANNEL_COUNT,
                                       in_learning_rate=LEARNING_RATE)
            break
        # 自作VGG16実装を学習して結果を出力する
        elif choice == "2":
            decided_model = FashionCNN(in_class_count=len(in_classification_classes),
                                       in_input_size=(RESIZE_WIDTH,RESIZE_HEIGHT),
                                       in_channels=CHANNEL_COUNT,
                                       in_learning_rate=LEARNING_RATE)
            break
        # PyTorch標準のVGG16を学習して結果を出力する
        elif choice == "3":
            decided_model = FashionTorchCNN(in_class_count=len(in_classification_classes))
            break
        elif choice == "4" or choice == "5":
            filepath = input("Enter the .pth file path from the working directory."
                             "\nPlease include the .pth extension (for example fashion_epoch3.pth): ").strip()

            if not filepath.endswith(".pth"):
                print("Error: Please provide a valid path to a .pth file to load from")

                continue

            if choice == "4":
                decided_model = FashionMLP(in_class_count=len(in_classification_classes),
                                           in_input_size=(RESIZE_WIDTH, RESIZE_HEIGHT),
                                           in_channels=CHANNEL_COUNT,
                                           in_learning_rate=LEARNING_RATE)
            else:
                decided_model = FashionCNN(in_class_count=len(in_classification_classes),
                                           in_input_size=(RESIZE_WIDTH, RESIZE_HEIGHT),
                                           in_channels=CHANNEL_COUNT,
                                           in_learning_rate=LEARNING_RATE)

            loaded_model = True
            print("Loading model...")
            decided_model.load_state_dict(torch.load(filepath, map_location=DEVICE))
            print("Model successfully loaded")
            break
        else:
            print("Invalid input. Please input only values between 1-5 inclusive.\n")

    return decided_model, loaded_model

# モデルが分類するテスト画像を表示するメソッド
# 参考実装をベースに作成
def display_results(in_model, in_test_loader, in_classification_classes):
    # テストデータでの推論のため評価モードに切り替える
    in_model.eval()
    data_iterator = iter(in_test_loader)
    # 1バッチ分を取得する
    images, labels = next(data_iterator)

    images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)

    imshow(torchvision.utils.make_grid(images))

    # テストデータには正解ラベルがないため表示しない
    # 将来はメタデータファイル等で正解ラベル表示に対応可能

    output = in_model(images)
    estimated_classifications = torch.max(output, 1).indices

    print('Estimated Labels: ', ' '.join(f'{in_classification_classes[estimated_classifications[j]]:5s}' for j in range(images.shape[0])))

# プログラムのエントリーポイント
if __name__ == "__main__":
    transform = setup_transform()

    # モデルに必要なデータセットを準備する
    training_data = ImageFolder(root=TRAINING_DATA_DIRECTORY, transform=transform)
    validation_data = ImageFolder(root=VALIDATION_DATA_DIRECTORY, transform=transform)
    test_data = ImageFolder(root=TEST_DATA_DIRECTORY, transform=transform)

    train_loader = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKER_COUNT,
                              pin_memory=PIN_MEMORY, persistent_workers=PERSISTENT_WORKERS, prefetch_factor=PREFETCH_FACTOR)

    validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKER_COUNT,
                                   pin_memory=PIN_MEMORY, persistent_workers=PERSISTENT_WORKERS, prefetch_factor=PREFETCH_FACTOR)

    # シャッフルしないとテストデータの表示順が固定される
    # 固定順を望む場合はshuffle=Falseに変更できる
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKER_COUNT,
                             pin_memory=PIN_MEMORY, persistent_workers=PERSISTENT_WORKERS, prefetch_factor=PREFETCH_FACTOR)

    classification_classes = training_data.classes

    model, loaded_model = prompt_model_choice(classification_classes)
    model.to(DEVICE)

    # .pthファイル等から読み込んだモデルでない場合のみ学習を実行する
    if loaded_model == False:
        # TensorBoardのログディレクトリを設定する
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        log_directory = f"runs/{timestamp}"
        tensorboard_writer = SummaryWriter(log_dir=log_directory)
        print(f"Logging Tensor Board logs to to {log_directory}")

        training_routine = Trainer(in_training_device=DEVICE, in_writer=tensorboard_writer, in_epochs=EPOCH_COUNT, in_save_interval=EPOCH_SAVE_FREQUENCY)
        print("Training model...")
        training_routine.fit(model, train_loader, validation_loader, in_classification_names=classification_classes)

        tensorboard_writer.close()

    # 結果を表示する
    print("Displaying results on test data...")
    display_results(model, test_loader, classification_classes)

    print("Exiting program...")
