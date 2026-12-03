from flaml import AutoML
from src.logger import logger
from pathlib import Path 
import pickle


#Define Path_lib
path_lib = Path(__file__).parent.parent

#Define path for logs and models
path_logs = path_lib/"logs"
path_model = path_lib/"models"

#If folder not exist then create folder
path_logs.mkdir(parents = True, exist_ok = True)
path_model.mkdir(parents = True, exist_ok = True)

def model_build(X_train_resample, y_train_resample):
    try:
        #Define automation model using FLAML library
        automl = AutoML()
        
        automl_settings = {
            "time_budget" : 60, # in seconds
            "metric" : 'accuracy',
            "task" : 'classification',
            "log_file_name" : path_logs/"flaml.log"
        }
        
        automl.fit(X_train_resample,
                   y_train_resample,
                   **automl_settings)
        
        #Saving  pickle file of the model
        model_path = path_model/"automl_model.pkl"
        
        #Process of serialization of the model using pickle library
        with open(model_path, "wb") as f:
            pickle.dump(automl, f)
            
        return automl
    
    
    except Exception as e:
        logger.error(f'Error Occured in Model_build function : {e}')
    raise