import os
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from collections import Counter
from sklearn.model_selection import train_test_split


class AlexNetEmbedder:
    """Extracts embeddings from a pretrained AlexNet.

    Args:
        use_conv_features: If True, use the last conv layer output (9216-dim).
                           If False (default), use FC7 output (4096-dim).
    """

    def __init__(self, use_conv_features: bool = False):
        alexnet = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)

        if use_conv_features:
            # Output of Conv5 -> AdaptiveAvgPool -> flatten: 256*6*6 = 9216-dim
            self.model = torch.nn.Sequential(
                alexnet.features,
                alexnet.avgpool,
                torch.nn.Flatten(),
            )
        else:
            # Keep everything up to and including FC7 (classifier layers 0-5)
            # classifier[0]=Dropout, [1]=FC6 Linear, [2]=ReLU,
            # classifier[3]=Dropout, [4]=FC7 Linear, [5]=ReLU
            alexnet.classifier = torch.nn.Sequential(*list(alexnet.classifier.children())[:6])
            self.model = alexnet

        self.model.eval()

        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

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

        images, labels = [], []
        for person, path in filtered:
            img = Image.open(path).convert("RGB")
            images.append(self.preprocess(img))
            labels.append(target_dict[person])

        # Stack into a single tensor for batched embedding extraction
        self._images = torch.stack(images)
        self._labels = np.array(labels)
        return self._images, self._labels

    def transform(self, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Extract FC7 embeddings from a tensor of preprocessed images."""
        embeddings = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i + batch_size]
                embeddings.append(self.model(batch).numpy())
        return np.concatenate(embeddings, axis=0)

    @staticmethod
    def train_test_split(images: torch.Tensor, y: np.ndarray,
                         test_size: float = 0.25, random_state: int = 42):
        indices = np.arange(len(y))
        idx_train, idx_test = train_test_split(
            indices, stratify=y, test_size=test_size, random_state=random_state
        )
        return images[idx_train], images[idx_test], y[idx_train], y[idx_test]
