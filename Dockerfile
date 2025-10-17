FROM python:3.7-slim
WORKDIR /app

# Копируем весь код
COPY ./src /app/src

RUN apt-get update && apt-get install -y git
ENV SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
