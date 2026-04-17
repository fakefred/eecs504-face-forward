import os
import numpy as np
from PIL import Image
from collections import Counter
from sklearn.model_selection import train_test_split


class Eigenfaces:
    def __init__(self, n_components: int = 300, image_size: tuple = (50, 50)):
        self.n_components = n_components
        self.image_size = image_size
        self.mean_ = None
        self.components_ = None

    def load_dataset(self, data_dir: str, min_faces_per_person: int = 50):
        all_images = []
        for person in os.listdir(data_dir):
            person_dir = os.path.join(data_dir, person)
            if os.path.isdir(person_dir):
                for img_name in os.listdir(person_dir):
                    all_images.append((person, os.path.join(person_dir, img_name)))

        counts = Counter([p for p, _ in all_images])
        valid_people = {p for p, c in counts.items() if c >= min_faces_per_person}
        filtered = [(p, path) for p, path in all_images if p in valid_people]

        self.target_names = sorted(valid_people)
        target_dict = {name: i for i, name in enumerate(self.target_names)}

        X, y = [], []
        for person, path in filtered:
            img = Image.open(path).convert("L")
            img = img.resize(self.image_size)
            X.append(np.asarray(img, dtype=np.float32))
            y.append(target_dict[person])

        X = np.array(X).reshape(len(X), -1)  # (n_samples, h*w)
        y = np.array(y)
        return X, y

    def fit(self, X_train: np.ndarray):
        self.mean_ = np.mean(X_train, axis=0)
        X_centered = X_train - self.mean_
        _, _, V = np.linalg.svd(X_centered, full_matrices=False)
        self.components_ = V[:self.n_components]

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X - self.mean_, self.components_.T)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        self.fit(X_train)
        return self.transform(X_train)

    def get_eigenfaces(self) -> np.ndarray:
        h, w = self.image_size
        return self.components_.reshape((self.n_components, h, w))

    @staticmethod
    def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.25, random_state: int = 42):
        return train_test_split(X, y, stratify=y, test_size=test_size, random_state=random_state)
