from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder 
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer 
from imblearn.over_sampling import SMOTE 
from sklearn.impute import SimpleImputer,KNNImputer 
from src.logger import logger 
from pathlib import Path
import pickle

#Define Path_lib
path_lib = Path(__file__).parent.parent

#Define path for logs and models
path_logs = path_lib/"logs"
path_models = path_lib/"models"

#If folder not exist then create folder
path_logs.mkdir(parents = True, exist_ok = True)
path_models.mkdir(parents = True, exist_ok = True)


def data_preprocessing(df):
    try:
        logger.info(f'The Data Preprocessing Started......')
        # Step1: Drop the duplicates values 
        df.drop_duplicates(inplace = True)
        logger.info(f'After dropping duplicated values : {df.shape}')
        
        # Step2: Feature Engineering (Optional)**
        
        # Step3: Split the dataset into X and y
        X = df.drop(columns = ['record_id', 'timestamp', 
                               'mine_id', 'conveyor_id', 
                               'idler_id','failure_within_7_days'])
        y = df['failure_within_7_days'] 
        
        logger.info(f'Independent Columns (X): {X.columns}')
        logger.info(f'Target Column (y): {y.name}')
        
    
        # Step4: Split the dataset into train and test 
        X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                         test_size = 0.3,
                                                         random_state = 1)
        
        logger.info(f'Train Data Shape: {X_train.shape} | Test Data Shape: {X_test.shape}')
            
        # Step5: Split the dataset into numerical and categorical columns 
        numerical_col = X_train.select_dtypes(exclude = 'object').columns 
        categorical_col = X_train.select_dtypes(include = 'object').columns 
        
        # Step6: Build numerical pipeline
        numerical_pipeline = Pipeline([('imputation',KNNImputer()),
                                       ('scaling',MinMaxScaler())])
        
        # Step7: Build categorical pipeline 
        categorical_pipeline = Pipeline([('imputation',SimpleImputer(strategy = 'most_frequent')),
                                         ('encoder',OneHotEncoder(handle_unknown='ignore'))]) 
    
        # Step8: Use ColumnTransformer to concat numerical and categorical pipeline
        transformer = ColumnTransformer([('numerical_pipeline',numerical_pipeline,numerical_col),
                                         ('categorical_pipeline',categorical_pipeline,categorical_col)])
        
        # Step9: Use transformer on train and test data 
        X_train_transform = transformer.fit_transform(X_train) # Seen Data
        X_test_transform = transformer.transform(X_test)       # Unseen Data
        
        #Save the transformer object using pickle file
        transformer_path = path_models/"transformer.pkl"
        with open(transformer_path, 'wb') as f:
            pickle.dump(transformer, f)
        
        logger.info(f'Transform Train Data Shape: {X_train_transform.shape} | Transform Test Data Shape: {X_test_transform.shape}')

        # Step10: Use SMOTE Technique to balance target column 
        sm = SMOTE(random_state = 1)
        X_train_resample,y_train_resample = sm.fit_resample(X_train_transform,y_train)
        
        logger.info(f'Before Resample y_train: {y_train.shape} | After Resample y_train: {y_train_resample.shape}')

        # Step11: Return the data values 
        logger.info(f'The Data Preprocessing Completed Successfully .....')
        return X_train_resample,X_test_transform,y_train_resample,y_test 
    
    except Exception as e:
        logger.exception(f'Exception occurs {e}')
    raise
