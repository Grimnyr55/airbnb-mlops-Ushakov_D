# Этот скрипт я сделал для синхронзации путей (как было в семинаре)

import os
from pathlib import Path

PATH_MODEL = Path(os.getenv('PATH_MODEL', './artifacts/model.pkl'))
