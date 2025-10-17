import logging
import torch
import crypten
import crypten.communicator as comm
import crypten.nn as nn
from crypten.nn.loss import MSELoss
from crypten.optim import SGD
from config import config
import numpy as np
from sklearn.model_selection import train_test_split

REGISTRY = {}

def task(name):
    def decorator(fn):
        REGISTRY[name] = fn
        return fn
    return decorator

def init():
    crypten.init()
    comm.get().set_verbosity(True)
    crypten.encoder.set_default_precision(config.PRECISION)

def generate_data(n_samples=10000, embedding_dim=64, noise_std=0.05):
    torch.manual_seed(42)
    np.random.seed(42)
    X = torch.randn(n_samples, embedding_dim) * 2
    w_true = torch.randn(embedding_dim, 1) * 0.7
    b_true = torch.tensor([0.7])
    linear = X @ w_true + b_true
    y = torch.sigmoid(linear + noise_std * torch.randn_like(linear)).squeeze(1)
    X_train, X_test, y_train, y_test = train_test_split(
        X.numpy(), y.numpy(), test_size=0.2, random_state=42
    )
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    mean = X_train.mean(0, keepdim=True)
    std  = X_train.std(0, keepdim=True) + 1e-6
    X_train_norm = (X_train - mean) / std
    X_test_norm  = (X_test - mean) / std
    return X_train_norm, y_train, X_test_norm, y_test

@task("ttp")
def ttp():
    logging.info("[TTP] Запуск TTPServer...")
    crypten.mpc.provider.TTPServer()

@task("linreg_dataaug")
def linreg_dataaug(role):
    logging.info(f"[{role}] Starting linreg_dataaug")
    init()
    rank = comm.get().get_rank()
    logging.info(f"[Rank {rank}] Запуск обучения DataAug MPC...")

    X_train_norm, y_train, X_test_norm, y_test = generate_data()

    # Разделение данных между воркерами
    if role == "worker1":
        X_local = X_train_norm[:2000]
        y_local = y_train[:2000]
        X_test_local = X_test_norm[:800]
        y_test_local = y_test[:800]
    elif role == "worker2":
        X_local = X_train_norm[2000:3200]
        y_local = y_train[2000:3200]
        X_test_local = None
        y_test_local = None
    else:
        logging.info("[TTP] Ожидание сторон...")
        return

    logging.info(f"[Rank {rank}] X_local={X_local.shape}, y_local={y_local.shape}")

    X_enc = crypten.cryptensor(X_local, src=rank)
    y_enc = crypten.cryptensor(y_local, src=rank)

    comm.get().barrier()

    input_dim = X_local.shape[1]
    model = nn.Linear(input_dim, 1)
    model.encrypt()
    criterion = MSELoss()
    optimizer = SGD(model.parameters(), lr=config.LR, momentum=0.9)

    n_epochs = config.EPOCHS
    batch_size = config.BATCH_SIZE
    n_samples = y_local.size(0)
    n_batches = (n_samples + batch_size - 1) // batch_size

    logging.info(f"[Rank {rank}] Начало обучения: {n_epochs} эпох")
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for i in range(n_batches):
            start, end = i * batch_size, min((i+1) * batch_size, n_samples)
            X_batch = X_enc[start:end]
            y_batch = y_enc[start:end]
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            model.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.get_plain_text().item()
        logging.info(f"[Epoch {epoch+1}] average loss={epoch_loss/n_batches:.6f}")

    if role == "worker1":
        X_test_enc = crypten.cryptensor(X_test_local)
        y_pred_enc = model(X_test_enc)
        y_pred = y_pred_enc.get_plain_text()
        mse = torch.mean((y_pred - y_test_local) ** 2).item()
        logging.info(f"[Rank {rank}] Итоговая MSE на тесте: {mse:.6f}")

    crypten.uninit()
    logging.info(f"[Rank {rank}] Завершено успешно.")

