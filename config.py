import os

class Config:
    # Логирование
    LOGLEVEL = os.getenv("LOGLEVEL", "INFO")
    
    # Пути к данным для Data Augmentation
    X_TRAIN_PATH_WORKER1 = os.getenv("X_TRAIN_PATH_WORKER1", "/data/worker1/x_train_norm.pth")
    Y_TRAIN_PATH_WORKER1 = os.getenv("Y_TRAIN_PATH_WORKER1", "/data/worker1/y_train.pth")
    X_TRAIN_PATH_WORKER2 = os.getenv("X_TRAIN_PATH_WORKER2", "/data/worker2/x_train_norm.pth")
    Y_TRAIN_PATH_WORKER2 = os.getenv("Y_TRAIN_PATH_WORKER2", "/data/worker2/y_train.pth")
    
    # Тестовые данные (берутся у worker1)
    X_TEST_PATH = os.getenv("X_TEST_PATH", "/data/worker1/x_test_norm.pth")
    Y_TEST_PATH = os.getenv("Y_TEST_PATH", "/data/worker1/y_test.pth")

    # Обучение
    PRECISION = int(os.getenv("PRECISION", 16))
    EPOCHS = int(os.getenv("EPOCHS", 20))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
    LR = float(os.getenv("LR", 0.05))  # learning rate для SGD


config = Config()
