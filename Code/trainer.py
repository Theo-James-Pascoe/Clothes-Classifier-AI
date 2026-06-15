"""
trainer.py
目的: 複数のAIモデルを学習するTrainerクラスを定義する
作成者: パスコー・セオ・ジェームズ
"""

# PyTorchを機械学習の基盤フレームワークとして使用する
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score
import matplotlib.pyplot as plt
import os

class Trainer:
  DEFAULT_BATCH_SIZE = 64
  DEFAULT_CONFUSION_MATRIX_DIRECTORY = "confusion_matrix_output"

  def __init__(self, in_training_device, in_writer, in_epochs = 3, in_save_interval = 3):
    # 学習デバイスとTensorBoard用のWriterを設定する
    self.device = in_training_device
    self.writer = in_writer
    self.max_epochs = in_epochs
    # 重みを保存する間隔（エポック単位）
    self.save_every = in_save_interval

    print(f"Using device: {self.device}")

    return

  # モデルを学習するメソッド
  def fit(self, in_model, in_training_data, in_validation_data, in_classification_names=None):
    # モデルを指定デバイスへ移動する
    self.model = in_model.to(self.device)
    # オプティマイザを初期化する
    self.optimizer = self.model.configure_optimizers()

    # 学習用・検証用のDataLoaderを作成する
    training_loader = self.__create_data_loaders(in_training_data, in_shuffle=True)
    validation_loader = self.__create_data_loaders(in_validation_data, in_shuffle=False)

    # 各エポックで学習を実行する
    for epoch in range(self.max_epochs):
        average_training_loss, training_accuracy = self.__fit_epoch(training_loader)
        average_validation_loss, validation_accuracy, predictions, labels = self.__validate(validation_loader)

        # 混同行列とマクロ平均精度を算出する
        epoch_confusion_matrix = confusion_matrix(labels, predictions)
        mean_average_precision = precision_score(labels, predictions, average='macro', zero_division=0)

        self.__write_to_tensorboard(self.writer, epoch, average_training_loss, average_validation_loss, training_accuracy, validation_accuracy, mean_average_precision)

        # エポックごとの結果を出力する
        print(f"\nEpoch {epoch + 1}/{self.max_epochs}\n"
              f"Training Loss: {average_training_loss:.4f}\n"
              f"Training Accuracy: {training_accuracy:.4f}\n"
              f"Validation Loss: {average_validation_loss:.4f}\n"
              f"Validation Accuracy: {validation_accuracy:.4f}\n"
              f"Mean Average Precision (MAP): {mean_average_precision:.4f}\n")

        # クラス名が指定されていれば混同行列を保存する
        if in_classification_names is not None:
            self.__save_confusion_matrix(epoch_confusion_matrix, in_classification_names, epoch)

        # 保存間隔に応じてチェックポイントを保存する
        if (epoch + 1) % self.save_every == 0:
            fname = f"fashion_epoch{epoch+1}.pth"
            torch.save(self.model.state_dict(), fname)
            print(f"Saved checkpoint: {fname}")

    print("Training process has finished")

  # fit()がDataLoaderではなくデータセットを受け取った場合にDataLoaderを作成するメソッド
  def __create_data_loaders(self, in_data_source, in_shuffle):
      if isinstance(in_data_source, DataLoader):
          return in_data_source
      else:
          return DataLoader(in_data_source, batch_size=self.DEFAULT_BATCH_SIZE, shuffle=in_shuffle, num_workers=4)

  # 学習データで1エポック分の学習を行うメソッド
  def __fit_epoch(self, data_loader):
    current_loss = 0.0
    samples_processed = 0

    correct_classifications_count = 0
    total_classifications_count = 0

    # 学習モードに切り替える
    self.model.train()

    # 学習用DataLoaderの各バッチを順に処理する
    # 各バッチで損失を計算し、重みを更新する
    for inputs, targets in data_loader:
      # 入力と正解ラベルを取得し、指定デバイスへ移動する
      inputs, targets = inputs.to(self.device), targets.to(self.device)

      # 前バッチの勾配が蓄積されないよう、勾配をゼロ化する
      self.optimizer.zero_grad()
      # 入力に対するモデルの出力を取得する
      outputs = self.model(inputs)
      # 予測出力に対する損失を計算する
      loss = self.model.loss(outputs, targets)
      # モデルパラメータに対する勾配を求める
      loss.backward()
      # パラメータを更新する（最適化ステップ）
      self.optimizer.step()

      # バッチサイズで重み付けして損失を累積する
      # データ件数がバッチサイズで割り切れない場合、最終バッチの件数が少なくなり損失計算が偏るのを防ぐ
      batch_size = targets.size(0)
      current_loss += loss.item() * batch_size
      samples_processed += batch_size

      # このバッチの精度を計算する
      predictions = torch.argmax(outputs, dim=1)
      correct_classifications_count += (predictions == targets).sum().item()
      total_classifications_count += targets.size(0)

    average_loss = self.__determine_average(current_loss, samples_processed)
    accuracy = self.__determine_average(correct_classifications_count, total_classifications_count)

    return average_loss, accuracy

  # 検証データで評価を行うメソッド
  def __validate(self, data_loader):
    current_loss = 0.0
    samples_processed = 0

    correct_classifications_count = 0
    total_classifications_count = 0

    confusion_matrix_predictions = []
    confusion_matrix_labels = []

    # 評価モードに切り替える
    self.model.eval()

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            outputs = self.model(inputs)
            loss = self.model.loss(outputs, targets)

            batch_size = targets.size(0)
            current_loss += loss.item() * batch_size
            samples_processed += batch_size

            # このバッチの精度を計算する
            batch_predictions = torch.argmax(outputs, dim=1)
            correct_classifications_count += (batch_predictions == targets).sum().item()
            total_classifications_count += targets.size(0)

            # 混同行列の算出用に予測ラベルと正解ラベルを蓄積する
            confusion_matrix_predictions.extend(batch_predictions.cpu().numpy())
            confusion_matrix_labels.extend(targets.cpu().numpy())

    average_loss = self.__determine_average(current_loss, samples_processed)
    accuracy = self.__determine_average(correct_classifications_count, total_classifications_count)

    return average_loss, accuracy, confusion_matrix_predictions, confusion_matrix_labels

  # 指定エポックの結果をTensorBoardへ記録するメソッド
  @staticmethod
  def __write_to_tensorboard(in_tensorboard, in_epoch, in_average_training_loss, in_average_validation_loss, in_training_accuracy, in_validation_accuracy, in_map):
    # 各エポックの学習・検証指標をTensorBoardに記録する
    in_tensorboard.add_scalar("Training Loss", in_average_training_loss, in_epoch)
    in_tensorboard.add_scalar("Training Accuracy", in_training_accuracy, in_epoch)

    in_tensorboard.add_scalar("Validation Loss", in_average_validation_loss, in_epoch)
    in_tensorboard.add_scalar("Validation Accuracy", in_validation_accuracy, in_epoch)

    in_tensorboard.add_scalars("Training Loss & Validation Loss", {"Training": in_average_training_loss, "Validation": in_average_validation_loss}, in_epoch)
    in_tensorboard.add_scalars("Training Accuracy & Validation Accuracy", {"Training": in_training_accuracy, "Validation": in_validation_accuracy}, in_epoch)

    in_tensorboard.add_scalar("Mean Average Precision (MAP)", in_map, in_epoch)

  # 平均値を計算するヘルパーメソッド
  @staticmethod
  def __determine_average(dividend, divisor):
    if divisor > 0:
        return dividend / divisor
    else:
        return float('nan')

  # 指定エポックの混同行列を保存するメソッド
  @staticmethod
  def __save_confusion_matrix(in_confusion_matrix, in_classification_names, in_epoch, output_path=DEFAULT_CONFUSION_MATRIX_DIRECTORY):
    os.makedirs(output_path, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=in_confusion_matrix, display_labels=in_classification_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)

    plt.title(f"Confusion Matrix - Epoch {in_epoch + 1}")
    plt.savefig(os.path.join(output_path, f"confusion_matrix_epoch{in_epoch + 1}.png"))
    plt.close()
