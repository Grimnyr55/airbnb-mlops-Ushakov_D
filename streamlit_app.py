import streamlit as st
import pandas as pd

st.title('Приложение airbnb-mlops Ushakov')


st.header('## Загрузка CSV и предсказания')
file_to_pred = st.file_uploader('Добавьте нужный CSV', type = ['csv'])
data_to_pred = pd.read_csv(file_to_pred)

base_pred = pd.read_csv('valid_pred.csv')

st.metric('Всего строк для предсказания - ', data_to_pred.shape[0])
st.metric('Всего строк в базовом наборе предсказаний - ', base_pred.shape[0])