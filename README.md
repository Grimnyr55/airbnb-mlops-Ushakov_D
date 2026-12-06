# Проект
Курсовой проект ML/DLOps (Ушаков Денис);


# Данные
Inside Airbnb London;

listing_id (int64) - уникальный ИД объявления;

snapshot_date (str) - дата в календаре объявления (вроде как);

latitude (float64) - широта. Для определения широты и долготы используется проекция Всемирной геодезической системы (WGS84);

longitude (float64) - долгота. Для определения широты и долготы используется проекция Всемирной геодезической системы (WGS84);

accommodates (int64) - максимальная вместимость бронирования;

bathrooms (float64) - кол-во ванных;

bedrooms (float64) - кол-во спален;

beds (float64) - кол-во кроватей;

minimum_nights (float64) - минимальное количество ночей проживания для размещения в бронировании (календарные правила могут отличаться);

neighbourhood_cleansed (str) - район, геокодированный по широте и долготе, сопоставляется с районами, определенными с помощью открытых или общедоступных цифровых шейп-файлов;

property_type (str) - тип недвижимости, выбранный владельцем. В этом поле хозяева указывают, что их жилье относится к отелям или мини-гостиницам типа «постель и завтрак».;

room_type (str) - тип комнаты;

price (float64) - цена за день в местной валюте;

# Текущая задача
Формирование полноценного Docker Compose с реализацией Docker API.


# Стуруктура:

feature/training - Получение данных и первичное обучение модели;

feature/pipeline - Перенос модели и предобработки в Pipline (для воспроизводимости);

feature/docker-batch - Перенос обучения модели в Python-скрипт и формирование Docker контейнера;

feature/docker-api - Docker API и Docker Compose (возможно уточнение);

feature/mlflow - Эксперименты с MLflow (возможно уточнение);

feature/tests - Тестирование (возможно уточнение);

feature/ci - CI: GitHub Actions (возможно уточнение);

feature/(str)eamlit - (str)eamlit (возможно уточнение);


# Подключение к данным и настройки S3:
Данные для обучения модели (Inside Airbnb London) хранятся на учебном S3.

Для подключения к S3 нужны актуальные ACCESS_KEY, SECRET_KEY, S3_BUCKET, S3_KEY, ENDPOINT_URL. Они хранятся в окружении, в специальном файле sec_keys.env (его необходимо создать и заполнить соответствующими реквизитами).

# Команды запуска: 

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

python -m ipykernel install --user --name mlops26_UD

docker compose up --build

# Пример запроса
```bash
curl http://localhost:9052/predict -H "Content-Type: application/json" --data-binary "@example_zapr.json"
```
example_zapr.json = {
    "snapshot_date": "2026-12-06",
    "latitude": 52.65,
    "longitude": -0.12,
    "accommodates": 2,
    "bathrooms": 5,
    "bedrooms": 4,
    "beds": 4,
    "minimum_nights": 17,
    "neighbourhood_cleansed": "Croydon",
    "property_type": "Entire home",
    "room_type": "Entire home/apt" 
}
