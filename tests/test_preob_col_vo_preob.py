from model_training import get_pipeline_predobr
import pandas as pd
import numpy as np

def test_get_pipeline_predobr():
    train_data = pd.DataFrame({
        'bedrooms': [4, 2, 2, 5, 7, np.nan, 9],
        'room_type': ['rt_1', 'rt_2', 'rt_3', 'rt_4', 'rt_5', 'rt_6', 'rt_7'],
        'neighbourhood_cleansed': ['Haringey', 'Haringey', 'Haringey', 'Haringey', 'Newham', 'Newham', 'Newham']
        })
    train_targets = pd.Series([200.4, 140.0, 70.1, 25.5, 80.6, 100.0, 115.0])
    test_pipe_pred = get_pipeline_predobr(train_data)
    test_pipe_pred.fit(train_data, train_targets)
    # chisl_prizn = train_data.select_dtypes(include = ['float64', 'int64']).columns
    new_data = pd.DataFrame({'bedrooms': [np.nan, np.nan, 2, 4, 6],
                             'room_type': ['rt_1', 'rt_2', 'rt_3', 'rt_4', 'rt_5'],
                             'neighbourhood_cleansed': ['Croydon', 'Croydon', 'Croydon', 'Haringey', 'Newham']}) # Из-за неизвестного значения будет warning, но это корректно, так как 
    new_data = test_pipe_pred.transform(new_data)
    podstav_med = test_pipe_pred.named_steps['obr_pipeline'].named_transformers_['chisl_obr'].named_steps['chisl_propusk']
    assert new_data.shape == (5, 3)
    assert np.isnan(new_data).any() == False
    assert podstav_med.statistics_[0] == train_data['bedrooms'].median()
    assert np.all(np.isfinite(new_data)) # Проверка на то что все текстовые стали числами (ну и в целом у нас остались только числа)
    
def test_predictions_number(trained_pipeline, split_sample_data): # так как мы испытваем не совсем функцию название соответствующее
    X_train, y_train, X_valid, y_valid, X_test, y_test = split_sample_data
    
    test_df_1 = X_valid
    test_df_2 = pd.concat([test_df_1, X_test], axis = 0)
    
    pred_df_1 = trained_pipeline.predict(test_df_1)
    pred_df_2 = trained_pipeline.predict(test_df_2)
    
    assert pred_df_1.shape == (1,)
    assert np.all(np.isfinite(pred_df_1))
    assert pred_df_2.shape == (2,)
    assert np.all(np.isfinite(pred_df_2))
    