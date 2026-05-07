import random


class EmotionModel:
    def __init__(self):
        self.labels = ["happy", "sad", "neutral", "angry"]

    def predict(self, face_img):
        # demo版本（后面可接CNN/FER2013模型）
        return random.choice(self.labels)