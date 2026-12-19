import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from model_training import get_model_metrics

def place_stat(df):
    colvo_f, mean_f, median_f, std_f = st.columns(4)
    colvo_f.metric('Количество объектов', df.shape[0])
    mean_f.metric('Среднее предсказание', round(df['pred_price'].mean(), 1))
    median_f.metric('Медианное предсказание', round(df['pred_price'].median(), 1))
    std_f.metric('Стандартное отклонение предсказаний', round(df['pred_price'].std(), 3))
    
def place_metrics(metr_df):
    MAE_f, MAPE_f, RMSE_f, R2_f = st.columns(4)
    MAE_f.metric('MAE', round(metr_df['MAE'], 2))
    MAPE_f.metric('MAPE', round(metr_df['MAPE'], 2))
    RMSE_f.metric('RMSE', round(metr_df['RMSE'], 2))
    R2_f.metric('R2', round(metr_df['R2'], 3))
       
def viz_scatter_pred_real(df, viborka, cvet):
    
    # Чтобы получить линию идеальных предсказаний нужно привести оси к нужным размерам (и по предсказанным и по реальным ценам)
    min_val = df[['price', 'pred_price']].min().min()
    max_val = df[['price', 'pred_price']].max().max()
    
    fig, ax = plt.subplots(figsize = (6, 3))
    ax.scatter(df['pred_price'], df['price'], label = viborka, color = cvet, alpha = 0.8)
    ax.plot([min_val, max_val], [min_val, max_val], label = 'Идеальное предсказание', color = 'orange')
    ax.legend(fontsize = 6)
    ax.tick_params(labelsize = 6, axis = 'both')
    ax.set_xlabel('Предсказанная цена', fontsize = 6)
    ax.set_ylabel('Реальная цена', fontsize = 6)

    st.pyplot(fig)
    plt.close(fig)

            
st.set_page_config(page_title = 'Streamlit-приложение Ушакова Дениса', layout = 'wide')
st.title('Анализ результатов инференса модели предсказания цены аренды по датасету Airbnb London')

ocen_raspr, ocen_kach_preds = st.tabs(['Оценка распределений предсказаний', 'Оценка качества предсказаний'])
with ocen_raspr:
    st.header('Загрузка CSV и предсказания')
    file_to_pred = st.file_uploader('Добавьте нужный CSV', type = ['csv'])
    
    if file_to_pred is None:
        st.warning("Добавьте csv файл. В нём должны быть колонки 'pred_price' (предсказания модели) и 'price' (реальные цены)")
        st.stop()
        
    data_to_pred = pd.read_csv(file_to_pred)
    base_pred = pd.read_csv('valid_pred.csv')
    
    filter_too_big = st.toggle('Ограничить экстремально большие значения реальной цены и предсказаний для графиков ( <= выбранного процентиля)', value = False)
    vib_precent = st.selectbox('Размер процентиля ()', [95, 90, 85])
    if filter_too_big:
        p_price_new = data_to_pred['price'].quantile(vib_precent / 100)
        p_pred_new = data_to_pred['pred_price'].quantile(vib_precent / 100)
        graph_data_to_pred = data_to_pred[(data_to_pred['price'] <= p_price_new) & (data_to_pred['pred_price'] <= p_pred_new)]
        
        p_price_base = base_pred['price'].quantile(vib_precent / 100)
        p_pred_base = base_pred['pred_price'].quantile(vib_precent / 100)
        graph_base_pred = base_pred[(base_pred['price'] <= p_price_base) & (base_pred['pred_price'] <= p_pred_base)]
    else:
        graph_data_to_pred = data_to_pred
        graph_base_pred = base_pred 
            
    st.caption('Статистики по предсказаниям на новом наборе')
    place_stat(data_to_pred)

    st.caption('Статистики по предсказаниям на базовом наборе')
    place_stat(base_pred)

    st.header('Распределение предсказанных цен (Новая выборка - Базовая выборка)')
    # Нам надо бить на одинкаовые бины для обоих наборов, поэтому придётся объединиить оба наших набора предсказаний 
    all_pred = pd.concat([graph_data_to_pred['pred_price'], graph_base_pred['pred_price']])
    num_bins = 50
    spec_bins = np.histogram_bin_edges(all_pred, bins = num_bins)
     
    for_hist = pd.DataFrame({
        'Базовая выборка': pd.cut(graph_base_pred['pred_price'], spec_bins, include_lowest = True).value_counts(normalize = True, sort = False),
        'Новая выборка': pd.cut(graph_data_to_pred['pred_price'], spec_bins, include_lowest = True).value_counts(normalize = True, sort = False)
    })

    for_hist.index = [f'{round(x.left, 1)} - {round(x.right, 1)}' for x in for_hist.index]
    st.bar_chart(for_hist, stack = False, sort = False)

with ocen_kach_preds:
    
    nov_vib_metrics = get_model_metrics('Новая выборка', data_to_pred['pred_price'], data_to_pred['price'])
    base_vib_metrics = get_model_metrics('Базовая выборка', base_pred['pred_price'], base_pred['price']) 
       
    st.header('Метрики модели')
    st.caption('Метрики модели на новом наборе')
    place_metrics(nov_vib_metrics)

    st.caption('Метрики модели на базовом наборе')
    place_metrics(base_vib_metrics)

   
    st.header('Графики распределения предсказаний относительно реальных цен (Новая выборка - Базовая выборка)')
    nov_vib_scat, base_vib_scat = st.columns(2)
    with nov_vib_scat:
        viz_scatter_pred_real(graph_data_to_pred, 'Новая выборка', 'red')
    with base_vib_scat:    
        viz_scatter_pred_real(graph_base_pred, 'Базовая выборка', 'green')