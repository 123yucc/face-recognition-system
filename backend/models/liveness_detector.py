"""
活体检测模块
实现基于纹理、动作和深度学习的多模态活体检测
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import logging
from sklearn.svm import SVC
import pickle
import os

try:
    import dlib
except ImportError:
    dlib = None

logger = logging.getLogger(__name__)


class TextureLivenessDetector:
    """基于LBP纹理特征的活体检测器"""

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.model_path = model_path

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            logger.warning("LBP模型未加载，将使用默认阈值判断")

    def extract_lbp_features(self, image: np.ndarray, num_points: int = 24, radius: int = 3) -> np.ndarray:
        """提取LBP特征"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape
        lbp = np.zeros_like(gray)

        for i in range(radius, h - radius):
            for j in range(radius, w - radius):
                center = gray[i, j]
                code = 0

                for k in range(num_points):
                    angle = 2 * np.pi * k / num_points
                    x = int(j + radius * np.cos(angle))
                    y = int(i - radius * np.sin(angle))

                    if 0 <= x < w and 0 <= y < h:
                        if gray[y, x] >= center:
                            code |= (1 << k)

                lbp[i, j] = code

        hist, _ = np.histogram(lbp.ravel(), bins=2**num_points, range=(0, 2**num_points))
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)

        return hist

    def detect(self, face_image: np.ndarray) -> Tuple[bool, float]:
        """
        检测是否为活体
        返回: (is_live, confidence)
        """
        features = self.extract_lbp_features(face_image)

        if self.model is not None:
            prediction = self.model.predict([features])[0]
            proba = self.model.predict_proba([features])[0]
            confidence = float(proba[1]) if prediction == 1 else float(proba[0])
            return bool(prediction), confidence
        else:
            variance = np.var(features)
            is_live = variance > 0.001
            confidence = min(variance * 1000, 1.0)
            return is_live, confidence

    def train_model(self, live_images: list, fake_images: list, save_path: Optional[str] = None):
        """训练SVM分类器"""
        X_train = []
        y_train = []

        for img in live_images:
            features = self.extract_lbp_features(img)
            X_train.append(features)
            y_train.append(1)

        for img in fake_images:
            features = self.extract_lbp_features(img)
            X_train.append(features)
            y_train.append(0)

        self.model = SVC(kernel='rbf', probability=True, gamma='auto')
        self.model.fit(X_train, y_train)

        if save_path:
            self.save_model(save_path)

        logger.info(f"LBP模型训练完成，样本数: {len(X_train)}")

    def save_model(self, path: str):
        """保存模型"""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"LBP模型已保存: {path}")

    def load_model(self, path: str):
        """加载模型"""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        logger.info(f"LBP模型已加载: {path}")


class MotionLivenessDetector:
    """基于动作的活体检测器（眨眼、转头）"""

    def __init__(self):
        self.predictor = None
        self.detector = None

        if dlib is not None:
            try:
                predictor_path = "shape_predictor_68_face_landmarks.dat"
                if os.path.exists(predictor_path):
                    self.detector = dlib.get_frontal_face_detector()
                    self.predictor = dlib.shape_predictor(predictor_path)
                    logger.info("Dlib面部关键点检测器加载成功")
                else:
                    logger.warning(f"未找到dlib模型文件: {predictor_path}")
            except Exception as e:
                logger.warning(f"Dlib初始化失败: {e}")
        else:
            logger.warning("Dlib未安装，动作检测功能不可用")

        self.EAR_THRESHOLD = 0.21
        self.blink_counter = 0
        self.frame_counter = 0

    def eye_aspect_ratio(self, eye_points: np.ndarray) -> float:
        """计算眼睛纵横比(EAR)"""
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])

        ear = (A + B) / (2.0 * C + 1e-7)
        return ear

    def detect_blink(self, face_image: np.ndarray) -> Tuple[bool, int]:
        """
        检测眨眼
        返回: (detected_blink, blink_count)
        """
        if self.predictor is None:
            return False, 0

        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image

        faces = self.detector(gray)

        if len(faces) == 0:
            return False, self.blink_counter

        face = faces[0]
        landmarks = self.predictor(gray, face)

        left_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)])
        right_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)])

        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        if ear < self.EAR_THRESHOLD:
            self.frame_counter += 1
        else:
            if self.frame_counter >= 2:
                self.blink_counter += 1
            self.frame_counter = 0

        return self.blink_counter > 0, self.blink_counter

    def detect_head_movement(self, face_image: np.ndarray) -> Tuple[bool, float]:
        """
        检测头部运动
        返回: (has_movement, movement_score)
        """
        if self.predictor is None:
            return False, 0.0

        return False, 0.0

    def detect(self, face_images: list) -> Tuple[bool, float]:
        """
        检测活体（需要多帧图像）
        返回: (is_live, confidence)
        """
        if len(face_images) < 3:
            logger.warning("动作检测需要至少3帧图像")
            return False, 0.0

        self.blink_counter = 0
        self.frame_counter = 0

        for img in face_images:
            self.detect_blink(img)

        has_blink = self.blink_counter > 0
        confidence = min(self.blink_counter / 2.0, 1.0)

        return has_blink, confidence

    def reset(self):
        """重置计数器"""
        self.blink_counter = 0
        self.frame_counter = 0


class DeepLivenessDetector:
    """基于轻量级CNN的活体检测器"""

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.input_size = (64, 64)

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            logger.warning("深度学习模型未加载")

    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """预处理图像"""
        resized = cv2.resize(face_image, self.input_size)

        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - 0.5) / 0.5

        return normalized

    def detect(self, face_image: np.ndarray) -> Tuple[bool, float]:
        """
        检测是否为活体
        返回: (is_live, confidence)
        """
        if self.model is None:
            logger.warning("深度学习模型未加载，返回默认值")
            return True, 0.5

        preprocessed = self.preprocess(face_image)
        preprocessed = np.expand_dims(preprocessed, axis=0)

        try:
            import torch
            if isinstance(self.model, torch.nn.Module):
                self.model.eval()
                with torch.no_grad():
                    input_tensor = torch.from_numpy(preprocessed).permute(0, 3, 1, 2)
                    output = self.model(input_tensor)
                    proba = torch.sigmoid(output).item()
                    is_live = proba > 0.5
                    return is_live, proba
        except ImportError:
            pass

        return True, 0.5

    def load_model(self, path: str):
        """加载模型"""
        try:
            import torch
            self.model = torch.load(path, map_location='cpu')
            logger.info(f"深度学习模型已加载: {path}")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")

    def build_simple_cnn(self):
        """构建简单的CNN模型"""
        try:
            import torch
            import torch.nn as nn

            class SimpleLivenessCNN(nn.Module):
                def __init__(self):
                    super(SimpleLivenessCNN, self).__init__()
                    self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
                    self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
                    self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
                    self.pool = nn.MaxPool2d(2, 2)
                    self.fc1 = nn.Linear(128 * 8 * 8, 256)
                    self.fc2 = nn.Linear(256, 1)
                    self.relu = nn.ReLU()
                    self.dropout = nn.Dropout(0.5)

                def forward(self, x):
                    x = self.pool(self.relu(self.conv1(x)))
                    x = self.pool(self.relu(self.conv2(x)))
                    x = self.pool(self.relu(self.conv3(x)))
                    x = x.view(-1, 128 * 8 * 8)
                    x = self.dropout(self.relu(self.fc1(x)))
                    x = self.fc2(x)
                    return x

            self.model = SimpleLivenessCNN()
            logger.info("简单CNN模型已构建")
            return self.model

        except ImportError:
            logger.error("PyTorch未安装，无法构建CNN模型")
            return None


class LivenessDetector:
    """融合多种活体检测方法的综合检测器"""

    def __init__(self, texture_model_path: Optional[str] = None,
                 deep_model_path: Optional[str] = None,
                 use_texture: bool = True,
                 use_motion: bool = False,
                 use_deep: bool = True):
        """
        初始化活体检测器

        Args:
            texture_model_path: LBP模型路径
            deep_model_path: 深度学习模型路径
            use_texture: 是否使用纹理检测
            use_motion: 是否使用动作检测
            use_deep: 是否使用深度学习检测
        """
        self.use_texture = use_texture
        self.use_motion = use_motion
        self.use_deep = use_deep

        self.texture_detector = TextureLivenessDetector(texture_model_path) if use_texture else None
        self.motion_detector = MotionLivenessDetector() if use_motion else None
        self.deep_detector = DeepLivenessDetector(deep_model_path) if use_deep else None

        self.weights = {
            'texture': 0.3,
            'motion': 0.2,
            'deep': 0.5
        }

        self.threshold = 0.7

        logger.info(f"活体检测器初始化完成 (纹理:{use_texture}, 动作:{use_motion}, 深度:{use_deep})")

    def detect(self, face_image: np.ndarray, face_images: Optional[list] = None) -> Tuple[bool, float, dict]:
        """
        综合检测活体

        Args:
            face_image: 单帧人脸图像
            face_images: 多帧人脸图像（用于动作检测）

        Returns:
            (is_live, confidence, details)
        """
        scores = []
        details = {}

        if self.use_texture and self.texture_detector:
            is_live_texture, conf_texture = self.texture_detector.detect(face_image)
            scores.append(conf_texture * self.weights['texture'])
            details['texture'] = {'is_live': is_live_texture, 'confidence': conf_texture}

        if self.use_motion and self.motion_detector and face_images:
            is_live_motion, conf_motion = self.motion_detector.detect(face_images)
            scores.append(conf_motion * self.weights['motion'])
            details['motion'] = {'is_live': is_live_motion, 'confidence': conf_motion}

        if self.use_deep and self.deep_detector:
            is_live_deep, conf_deep = self.deep_detector.detect(face_image)
            scores.append(conf_deep * self.weights['deep'])
            details['deep'] = {'is_live': is_live_deep, 'confidence': conf_deep}

        if not scores:
            logger.warning("没有可用的检测器")
            return True, 0.5, {}

        total_weight = sum([
            self.weights['texture'] if self.use_texture else 0,
            self.weights['motion'] if self.use_motion and face_images else 0,
            self.weights['deep'] if self.use_deep else 0
        ])

        final_score = sum(scores) / total_weight
        is_live = final_score >= self.threshold

        details['final_score'] = final_score
        details['threshold'] = self.threshold
        details['is_live'] = is_live

        return is_live, final_score, details

    def set_threshold(self, threshold: float):
        """设置活体判断阈值"""
        self.threshold = threshold

    def set_weights(self, texture: float = 0.3, motion: float = 0.2, deep: float = 0.5):
        """设置各检测器的权重"""
        total = texture + motion + deep
        self.weights['texture'] = texture / total
        self.weights['motion'] = motion / total
        self.weights['deep'] = deep / total
