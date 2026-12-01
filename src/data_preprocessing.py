# Step2: Data_Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer,KNNImputer
from src.logger import logger


def data_prepreprocessing(df):
    try:
    
        logger.info(f'The Data Preprocessing Started......')
        
        #step1: ensuring drop duplicated values
        df.drop_duplicates(inplace = True)
        logger.info(f'After dropping duplicated values : {df.shape}')
        
        
        #step2: feature engineering(optional)**
        
        
        #step3: split dataset into X and Y
        X = df.drop(columns = ['record_id', 'timestamp',
                               'mine_id', 'conveyor_id',
                               'idler_id','failure_within_7_days'])  #independent columns
        y = df['failure_within_7_days']    #dependent columns
        
        logger.info(f'Independent columns (X): {X.columns}')
        logger.info(f'Dependent column (y): {y.name}')
        
        
        #step4: split the dataset into seen and unseen (train and test)
        X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                                test_size = 0.3,
                                                                random_state = 1) #random state means shuffling
        
        logger.info(f'Train Data Shape: {X_train.shape} | Test Data Shape: {X_test.shape}')
        
        
        #step5: segregate the pipeline into numerical and categorical
        #segregate numerical columns and categorical columns
        numerical_col = X_train.select_dtypes(exclude = 'object').columns
        categorical_col = X_train.select_dtypes(include = 'object').columns
                
        #step6: Build numerical_pipeline
        numerical_pipeline = Pipeline([('Imputation', KNNImputer()),
                                        ('Scaling', MinMaxScaler())
                                        ])

        #step7: Build categorical_pipeline
        categorical_pipeline = Pipeline([('Imputation', SimpleImputer(strategy = 'most_frequent')),
                                          ('Encoding', OneHotEncoder(handle_unknown='ignore'))
                                         ])

        #step8: Use columntransformer to concat two pipelines
        Transformer = ColumnTransformer([('numerical_pipeline',
                                            numerical_pipeline,
                                            numerical_col),
                                        ('categorical_pipeline',
                                            categorical_pipeline,
                                            categorical_col)
                                        ])
        
        #step9: Fit the transformer on Seen and Unseen data
        X_train_transform = Transformer.fit_transform(X_train)   #Seen data
        X_test_transform = Transformer.transform(X_test)         #Unseen data


        logger.info(f' Transform Train Data Shape: {X_train.shape} |Transform Test Data Shape: {X_test.shape}')
         
        # Step10: Use SMOTE Technique to balance target column
        sm = SMOTE (random_state = 1)
        X_train_resample,y_train_resample = sm.fit_resample(X_train_resample,y_train_resample)
        
        logger.info(f'Before Resample y_train: {X_train.shape} |After Resample y_train: {X_test.shape}')
        
        # Step11: Return the data values
        logger.info(f'The Data Preprocessing completed successfully...')
        return X_train_resample,X_test_transform,y_train_resample,y_test
        
    except Exception as e:
        logger.exception(f'Exception occurs {e}')
    raise