from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_prepreprocessing

def main():
    
    # step1 : data ingestion
    df = data_ingestion()    
     
    #Step2 : Data Preprocessing
    X_train_resample,X_test_transform,y_train_resample,y_test = data_prepreprocessing(df)
        
    
    
    
    
main()    
