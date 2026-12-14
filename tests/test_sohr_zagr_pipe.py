import numpy as np
import pandas as pd
import pickle

def test_saving_zagr_pipeline(split_sample_data, trained_pipeline, tmp_path):
    model_path = tmp_path / 'model.pkl'
    X_train, y_train, X_valid, y_valid, X_test, y_test = split_sample_data
    
    with open(model_path, 'wb') as file_zagr:
        pickle.dump(trained_pipeline, file_zagr)
 
    assert model_path.is_file()
    
    with open(model_path, 'rb') as file_zagr:
        skachan_pipe = pickle.load(file_zagr)
        
    check_df = pd.concat([X_valid, X_test], axis = 0)
    
    original_pred = trained_pipeline.predict(check_df)
    zagruz_pred = skachan_pipe.predict(check_df)
    
    np.testing.assert_array_equal(original_pred, zagruz_pred)
    