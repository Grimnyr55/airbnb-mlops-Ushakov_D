# Проект
Курсовой проект ML/DLOps (Ушаков Денис);


# Данные
Inside Airbnb (описание данных будет уточнено в рамках первичного обучения модели);


# Текущая задача
Формирование репозитория;


# Стуруктура:

feature/training - Первичное обучение модели;

feature/pipeline - Перенос модели и предобработки в Pipline (для воспроизводимости);

feature/docker-batch - Перенос обучения модели в Python-скрипт и формирование Docker контейнера;

feature/docker-api - Docker API и Docker Compose (возможно уточнение);

feature/mlflow - Эксперименты с MLflow (возможно уточнение);

feature/tests - Тестирование (возможно уточнение);

feature/ci - CI: GitHub Actions (возможно уточнение);

feature/streamlit - Streamlit (возможно уточнение);


# Настройки S3:
Для подключения к S3 нужны актуальные ACCESS_KEY, KEY_ID. Их необходимо задать в - (будет уточнено). Данные из S3 необходимы для обучения модели.

# Команды запуска (будут уточнены): 

conda create -n mlops26_UD python=3.11 -y 

conda activate mlops26_UD

conda install jupyterlab ipykernel pandas boto3 -y

conda install numpy -y

python -m ipykernel install --user --name mlops26_UD