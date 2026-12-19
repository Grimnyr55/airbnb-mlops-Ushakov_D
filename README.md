# Проект
Курсовой проект ML/DLOps (Ушаков Денис);


# Данные
Inside Airbnb London;

listing_id (int64) - уникальный ИД объявления;

snapshot_date (str) - дата в календаре объявления;

latitude (float64) - широта. Для определения широты и долготы используется проекция Всемирной геодезической системы (WGS84);

longitude (float64) - долгота. Для определения широты и долготы используется проекция Всемирной геодезической системы (WGS84);

accommodates (int64) - максимальная вместимость бронирования;

bathrooms (float64) - кол-во ванных;

bedrooms (float64) - кол-во спален;

beds (float64) - кол-во кроватей;

minimum_nights (float64) - минимальное количество ночей проживания для размещения в бронировании (календарные правила могут отличаться);

neighbourhood_cleansed (str) - район, геокодированный по широте и долготе, сопоставляется с районами, определенными с помощью открытых или общедоступных цифровых шейп-файлов;

property_type (str) - тип недвижимости, выбранный владельцем. В этом поле хозяева указывают, что их жилье относится к отелям или мини-гостиницам типа «постель и завтрак»;

room_type (str) - тип комнаты;

price (float64) - цена за день в местной валюте;

# Текущая задача
Подготовка streamlit приложения. И финальная сдача проекта! (ура!!!)

# Стуруктура (этапы разработки):

feature/training - Получение данных и первичное обучение модели;

feature/pipeline - Перенос модели и предобработки в Pipline (для воспроизводимости);

feature/docker-batch - Перенос обучения модели в Python-скрипт и формирование Docker контейнера;

feature/docker-api - Docker API и Docker Compose;

feature/mlflow - Эксперименты с MLflow;

feature/tests - Тестирование;

feature/ci - CI: GitHub Actions;

feature/streamlit - streamlit;


# Подключение к данным и настройки S3:
Данные для обучения модели (Inside Airbnb London) хранятся на учебном S3.

Для подключения к S3 нужны актуальные ACCESS_KEY, SECRET_KEY, S3_BUCKET, S3_KEY, ENDPOINT_URL. В рамках проекта они хранятся в окружении, в специальном файле sec_keys.env (его необходимо создать и заполнить соответствующими реквизитами локально).

# Команды запуска (см. requirements.txt): 

conda create -n mlops26_UD python=3.11 -y 

conda activate mlops26_UD

conda install jupyterlab ipykernel pandas boto3 -y

conda install numpy -y

conda install python-dotenv -y

conda install scikit-learn -y

conda install matplotlib -y

conda install xgboost -y

conda install fastapi -y

conda install pydantic -y

conda install uvicorn -y

conda install mlflow -y

conda install optuna -y

conda install pytest -y

conda install streamlit -y

(или, лучше устновить библиотеки через - pip install -r requirements.txt)

python -m ipykernel install --user --name mlops26_UD

docker compose up --build

python -m pytest

python -m streamlit run streamlit_app.py

# Сноска про запуск streamlit-приложения:

Для запуска приложения необходим файл valid_pred.csv (есть в репозитории), в котором хранятся базовые предсказания модели (выбрана валидационная выборка).

# Пример запроса к API
```bash
curl http://localhost:9052/predict -H "Content-Type: application/json" --data-binary "@example_zapr.json"
```
example_zapr.json - есть в самом репозитории
