#!/bin/bash
cd "$(dirname "$0")"
source venv/bin/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
