import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class CustomImageDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class NeuralNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        n_classes: int,
        hidden_size: int = 512,
        dropout: float = 0,
    ):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)


class FaceClassifier:
    def __init__(
        self,
        input_size: int,
        n_classes: int,
        hidden_size: int = 512,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        dropout: float = 0,
    ):
        self.model = NeuralNetwork(input_size, n_classes, hidden_size, dropout)
        self.batch_size = batch_size
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 200,
        verbose: bool = True,
    ):
        train_dataloader = DataLoader(
            CustomImageDataset(X_train, y_train), batch_size=self.batch_size
        )
        for t in range(epochs):
            if verbose:
                print(f"Epoch {t+1}\n-------------------------------")
            self._train_loop(train_dataloader, verbose=verbose)
        if verbose:
            print("Done!")

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray):
        test_dataloader = DataLoader(
            CustomImageDataset(X_test, y_test), batch_size=self.batch_size
        )
        self._test_loop(test_dataloader)

    def get_test_comparison(self, X_test: np.ndarray, y_test: np.ndarray) -> np.ndarray:
        """Get array of predicted classes and array of actual classes"""
        dataloader = DataLoader(
            CustomImageDataset(X_test, y_test), batch_size=self.batch_size
        )
        self.model.eval()
        y_pred = np.zeros_like(y_test)
        with torch.no_grad():
            for i, (X, y) in enumerate(dataloader):
                pred = self.model(X).argmax(1)
                y_pred[i * self.batch_size : (i + 1) * self.batch_size] = pred
        return y_pred, y_test

    def _get_accuracy(self, X_test: np.ndarray, y_test: np.ndarray) -> float:
        dataloader = DataLoader(
            CustomImageDataset(X_test, y_test), batch_size=self.batch_size
        )
        self.model.eval()
        correct = 0
        with torch.no_grad():
            for X, y in dataloader:
                pred = self.model(X)
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        return correct / len(y_test)

    def _train_loop(self, dataloader: DataLoader, verbose: bool = True):
        size = len(dataloader.dataset)
        self.model.train()
        for batch, (X, y) in enumerate(dataloader):
            pred = self.model(X)
            loss = self.loss_fn(pred, y)

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            if verbose and batch % 100 == 0:
                loss_val, current = loss.item(), batch * self.batch_size + len(X)
                print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]")

    def _test_loop(self, dataloader: DataLoader):
        self.model.eval()
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0

        with torch.no_grad():
            for X, y in dataloader:
                pred = self.model(X)
                test_loss += self.loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        test_loss /= num_batches
        correct /= size
        print(
            f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
        )
