FROM python:3.11-slim
WORKDIR /docker_app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model_training.py .
COPY ./params/model_best_params.json ./params/model_best_params.json
CMD ["python", "model_training.py","--output-dir", "/artifacts", "--params", "./params/model_best_params.json"]