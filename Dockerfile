FROM python:3.11-slim
WORKDIR /docker_app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model_training.py .
COPY params/ .
CMD ["python", "model_training.py"]