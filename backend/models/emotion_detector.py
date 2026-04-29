"""
情绪识别模块
基于CNN实现7种情绪分类：angry, disgust, fear, happy, sad, surprise, neutral
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
import logging
import os

logger = logging.getLogger(__name__)


class EmotionDetector:
    """情绪识别检测器"""

    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    def __init__(self, model_path: Optional[str] = None, use_pretrained: bool = True):
        """
        初始化情绪检测器

        Args:
            model_path: 模型权重路径
            use_pretrained: 是否使用预训练模型
        """
        self.model = None
        self.input_size = (48, 48)
        self.model_path = model_path

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        elif use_pretrained:
            self.build_model()
            logger.info("使用默认模型架构（未加载预训练权重）")
        else:
            logger.warning("情绪检测模型未初始化")

    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """
        预处理人脸图像

        Args:
            face_image: 输入人脸图像

        Returns:
            预处理后的图像
        """
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image

        resized = cv2.resize(gray, self.input_size)

        normalized = resized.astype(np.float32) / 255.0

        return normalized

    def detect(self, face_image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        检测人脸情绪

        Args:
            face_image: 输入人脸图像

        Returns:
            (emotion, confidence, all_probabilities)
            - emotion: 情绪类别
            - confidence: 置信度
            - all_probabilities: 所有情绪的概率分布
        """
        if self.model is None:
            logger.warning("模型未加载，返回默认情绪")
            return 'neutral', 0.5, {e: 1.0/7 for e in self.EMOTIONS}

        preprocessed = self.preprocess(face_image)
        preprocessed = np.expand_dims(preprocessed, axis=0)
        preprocessed = np.expand_dims(preprocessed, axis=-1)

        try:
            import torch
            if isinstance(self.model, torch.nn.Module):
                self.model.eval()
                with torch.no_grad():
                    input_tensor = torch.from_numpy(preprocessed).permute(0, 3, 1, 2)
                    output = self.model(input_tensor)
                    probabilities = torch.softmax(output, dim=1).squeeze().cpu().numpy()

                    emotion_idx = np.argmax(probabilities)
                    emotion = self.EMOTIONS[emotion_idx]
                    confidence = float(probabilities[emotion_idx])

                    all_probs = {self.EMOTIONS[i]: float(probabilities[i]) for i in range(len(self.EMOTIONS))}

                    return emotion, confidence, all_probs
        except ImportError:
            logger.error("PyTorch未安装")
        except Exception as e:
            logger.error(f"情绪检测失败: {e}")

        return 'neutral', 0.5, {e: 1.0/7 for e in self.EMOTIONS}

    def detect_batch(self, face_images: list) -> list:
        """
        批量检测情绪

        Args:
            face_images: 人脸图像列表

        Returns:
            检测结果列表
        """
        results = []
        for img in face_images:
            emotion, confidence, probs = self.detect(img)
            results.append({
                'emotion': emotion,
                'confidence': confidence,
                'probabilities': probs
            })
        return results

    def build_model(self):
        """构建情绪识别CNN模型"""
        try:
            import torch
            import torch.nn as nn

            class EmotionCNN(nn.Module):
                """基于ResNet思想的情绪识别网络"""

                def __init__(self, num_classes=7):
                    super(EmotionCNN, self).__init__()

                    self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
                    self.bn1 = nn.BatchNorm2d(64)

                    self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
                    self.bn2 = nn.BatchNorm2d(128)

                    self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
                    self.bn3 = nn.BatchNorm2d(256)

                    self.conv4 = nn.Conv2d(256, 512, 3, padding=1)
                    self.bn4 = nn.BatchNorm2d(512)

                    self.pool = nn.MaxPool2d(2, 2)
                    self.relu = nn.ReLU()
                    self.dropout = nn.Dropout(0.5)

                    self.fc1 = nn.Linear(512 * 3 * 3, 512)
                    self.fc2 = nn.Linear(512, num_classes)

                def forward(self, x):
                    x = self.pool(self.relu(self.bn1(self.conv1(x))))
                    x = self.pool(self.relu(self.bn2(self.conv2(x))))
                    x = self.pool(self.relu(self.bn3(self.conv3(x))))
                    x = self.pool(self.relu(self.bn4(self.conv4(x))))

                    x = x.view(x.size(0), -1)
                    x = self.dropout(self.relu(self.fc1(x)))
                    x = self.fc2(x)

                    return x

            self.model = EmotionCNN(num_classes=len(self.EMOTIONS))
            logger.info("情绪识别CNN模型已构建")
            return self.model

        except ImportError:
            logger.error("PyTorch未安装，无法构建模型")
            return None

    def load_model(self, path: str):
        """加载预训练模型"""
        try:
            import torch

            if not os.path.exists(path):
                logger.error(f"模型文件不存在: {path}")
                return

            self.model = torch.load(path, map_location='cpu')
            self.model.eval()
            logger.info(f"情绪识别模型已加载: {path}")

        except Exception as e:
            logger.error(f"模型加载失败: {e}")

    def save_model(self, path: str):
        """保存模型"""
        try:
            import torch

            if self.model is None:
                logger.error("没有可保存的模型")
                return

            torch.save(self.model, path)
            logger.info(f"模型已保存: {path}")

        except Exception as e:
            logger.error(f"模型保存失败: {e}")

    def train(self, train_loader, val_loader, epochs: int = 50, lr: float = 0.001, save_path: Optional[str] = None):
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            lr: 学习率
            save_path: 模型保存路径
        """
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim

            if self.model is None:
                self.build_model()

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = self.model.to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(self.model.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

            best_val_acc = 0.0

            for epoch in range(epochs):
                self.model.train()
                train_loss = 0.0
                train_correct = 0
                train_total = 0

                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)

                    optimizer.zero_grad()
                    outputs = self.model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    train_total += labels.size(0)
                    train_correct += (predicted == labels).sum().item()

                train_acc = 100 * train_correct / train_total

                self.model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for inputs, labels in val_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = self.model(inputs)
                        loss = criterion(outputs, labels)

                        val_loss += loss.item()
                        _, predicted = torch.max(outputs.data, 1)
                        val_total += labels.size(0)
                        val_correct += (predicted == labels).sum().item()

                val_acc = 100 * val_correct / val_total

                scheduler.step(val_loss)

                logger.info(f"Epoch [{epoch+1}/{epochs}] "
                          f"Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}% "
                          f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%")

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    if save_path:
                        self.save_model(save_path)
                        logger.info(f"最佳模型已保存 (Val Acc: {val_acc:.2f}%)")

            logger.info(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")

        except ImportError:
            logger.error("PyTorch未安装，无法训练模型")
        except Exception as e:
            logger.error(f"训练失败: {e}")

    def evaluate(self, test_loader):
        """评估模型"""
        try:
            import torch

            if self.model is None:
                logger.error("模型未加载")
                return

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = self.model.to(device)
            self.model.eval()

            correct = 0
            total = 0
            class_correct = [0] * len(self.EMOTIONS)
            class_total = [0] * len(self.EMOTIONS)

            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = self.model(inputs)
                    _, predicted = torch.max(outputs.data, 1)

                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

                    for i in range(len(labels)):
                        label = labels[i]
                        class_correct[label] += (predicted[i] == label).item()
                        class_total[label] += 1

            overall_acc = 100 * correct / total
            logger.info(f"整体准确率: {overall_acc:.2f}%")

            for i, emotion in enumerate(self.EMOTIONS):
                if class_total[i] > 0:
                    acc = 100 * class_correct[i] / class_total[i]
                    logger.info(f"{emotion}: {acc:.2f}%")

            return overall_acc

        except ImportError:
            logger.error("PyTorch未安装")
        except Exception as e:
            logger.error(f"评估失败: {e}")

    def visualize_prediction(self, face_image: np.ndarray, save_path: Optional[str] = None):
        """可视化预测结果"""
        emotion, confidence, probs = self.detect(face_image)

        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        if len(face_image.shape) == 3:
            ax1.imshow(cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(face_image, cmap='gray')
        ax1.set_title(f"Predicted: {emotion} ({confidence:.2f})")
        ax1.axis('off')

        emotions = list(probs.keys())
        probabilities = list(probs.values())
        colors = ['red' if e == emotion else 'gray' for e in emotions]

        ax2.barh(emotions, probabilities, color=colors)
        ax2.set_xlabel('Probability')
        ax2.set_title('Emotion Distribution')
        ax2.set_xlim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"可视化结果已保存: {save_path}")
        else:
            plt.show()

        plt.close()


class EmotionAnalyzer:
    """情绪分析工具类"""

    def __init__(self, detector: EmotionDetector):
        self.detector = detector

    def analyze_video(self, video_path: str, sample_rate: int = 5) -> Dict:
        """
        分析视频中的情绪变化

        Args:
            video_path: 视频路径
            sample_rate: 采样率（每N帧分析一次）

        Returns:
            分析结果字典
        """
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        emotions_timeline = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % sample_rate == 0:
                emotion, confidence, probs = self.detector.detect(frame)
                emotions_timeline.append({
                    'frame': frame_count,
                    'emotion': emotion,
                    'confidence': confidence,
                    'probabilities': probs
                })

            frame_count += 1

        cap.release()

        emotion_counts = {}
        for record in emotions_timeline:
            emotion = record['emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0] if emotion_counts else 'neutral'

        return {
            'total_frames': frame_count,
            'analyzed_frames': len(emotions_timeline),
            'timeline': emotions_timeline,
            'emotion_distribution': emotion_counts,
            'dominant_emotion': dominant_emotion
        }

    def get_emotion_statistics(self, emotions: list) -> Dict:
        """
        计算情绪统计信息

        Args:
            emotions: 情绪列表

        Returns:
            统计信息
        """
        emotion_counts = {}
        for emotion in emotions:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

        total = len(emotions)
        emotion_percentages = {e: (count / total * 100) for e, count in emotion_counts.items()}

        return {
            'total': total,
            'counts': emotion_counts,
            'percentages': emotion_percentages,
            'dominant': max(emotion_counts.items(), key=lambda x: x[1])[0] if emotion_counts else None
        }
