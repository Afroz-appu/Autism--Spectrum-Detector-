# ====================== IMPORT PACKAGES ==============

import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn import metrics
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn import preprocessing 


# ===-------------------------= INPUT DATA -------------------------------


    
dataframe=pd.read_excel("Autism.xlsx")

print("--------------------------------")
print("Data Selection")
print("--------------------------------")
print()
print(dataframe.head(15))    
    
    
    
#-------------------------- PRE PROCESSING --------------------------------
   
   #------ checking missing values --------
   
print("----------------------------------------------------")
print("              Handling Missing values               ")
print("----------------------------------------------------")
print()
print(dataframe.isnull().sum())




res = dataframe.isnull().sum().any()
    
if res == False:
    
    print("--------------------------------------------")
    print("  There is no Missing values in our dataset ")
    print("--------------------------------------------")
    print()    
    

    
else:

    print("--------------------------------------------")
    print(" Missing values is present in our dataset   ")
    print("--------------------------------------------")
    print()    

    
    dataframe = dataframe.fillna(0)
    
    resultt = dataframe.isnull().sum().any()
    
    if resultt == False:
        
        print("--------------------------------------------")
        print(" Data Cleaned !!!   ")
        print("--------------------------------------------")
        print()    
        print(dataframe.isnull().sum())



               
# ---- LABEL ENCODING
        
print("--------------------------------")
print("Before Label Encoding")
print("--------------------------------")   

df_class=dataframe['Class']

print(dataframe['gender'].head(15))

   
              
print("--------------------------------")
print("After Label Encoding")
print("--------------------------------")            
        
label_encoder = preprocessing.LabelEncoder() 

dataframe['gender']=label_encoder.fit_transform(dataframe['gender'])     

dataframe['ethnicity']=label_encoder.fit_transform(dataframe['ethnicity'])     

dataframe['jundice']=label_encoder.fit_transform(dataframe['jundice'])     

dataframe['autism']=label_encoder.fit_transform(dataframe['autism'])     

dataframe['relation']=label_encoder.fit_transform(dataframe['relation'])     

dataframe['used_app_before']=label_encoder.fit_transform(dataframe['used_app_before'])  


dataframe['Class']=label_encoder.fit_transform(dataframe['Class'])  



            
print(dataframe['gender'].head(15))       



#-------------------------- FEATURE SCALING --------------------------------
   
#------ MIN MAX SCALAR --------

dataframe1 = dataframe

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

scaler.fit(dataframe1)


# ------------------------- DATA SPLITTING  -------------------------------

X1 = dataframe.drop(['Class'],axis=1)

y1 = dataframe['Class']

X_train1, X_test1, y_train1, y_test1 = train_test_split(X1, y1, test_size=0.3, random_state=0)


print("---------------------------------------------")
print("             Data Splitting                  ")
print("---------------------------------------------")

print()

print("Total no of input data   :",dataframe.shape[0])
print("Total no of test data    :",X_test1.shape[0])
print("Total no of train data   :",X_train1.shape[0])



# ------------------------- FEATURE SELECTION  -------------------------------


#------ CHI SQUARE --------


from sklearn.feature_selection import SelectKBest

from sklearn.feature_selection import chi2

chi2_features = SelectKBest(chi2,k=12)

x_kbest= chi2_features.fit_transform(X1, y1)

print("---------------------------------------------")
print("   Chi Square                 ")
print("---------------------------------------------")

print()

print("Total no of original Features =",X1.shape[1])
print()
print("Total no of reduced Features  =",x_kbest.shape[1])
print()


# ------------------------- CLASSIFICATION  -------------------------------



#==========================================
# o	Convolutional Neural Network (CNN-1D)
#==========================================



print("---------------------------------------------")
print("   Convlotional Neural Network - CNN         ")
print("---------------------------------------------")


from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

# Reshape input for CNN
X_train_cnn = X_train1.values.reshape(X_train1.shape[0], X_train1.shape[1], 1)
X_test_cnn = X_test1.values.reshape(X_test1.shape[0], X_test1.shape[1], 1)

# CNN model
model_cnn = Sequential()
model_cnn.add(Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=(X_train_cnn.shape[1], 1)))
model_cnn.add(MaxPooling1D(pool_size=2))
model_cnn.add(Flatten())
model_cnn.add(Dense(16, activation='relu'))
model_cnn.add(Dense(1, activation='sigmoid'))

model_cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model_cnn.fit(X_train_cnn, y_train1, epochs=10, batch_size=32, validation_data=(X_test_cnn, y_test1))


# Evaluate the CNN
loss_cnn, accuracy_cnn = model_cnn.evaluate(X_test_cnn, y_test1)
# print(f"CNN Accuracy: {accuracy_cnn}")
print("---------------------------------------------")
print("  Performance Analysis - CNN ")
print("---------------------------------------------")

print()

accuracy_cnn = accuracy_cnn * 100

from sklearn.metrics import classification_report

# Make predictions
y_pred_cnn_probs = model_cnn.predict(X_test_cnn)

y_pred_cnn = (y_pred_cnn_probs > 0.5).astype(int)  

print("1) Accuracy = " ,accuracy_cnn )
print()
print("2) Loss     = ",loss_cnn )
print()
print("3) Classification Report")
print()
print(classification_report(y_test1, y_pred_cnn, target_names=["Autism", "Non"]))



#==========================================
# o	Multi-layer Perceptron (MLP)
#==========================================


from sklearn.neural_network import MLPClassifier

clf = MLPClassifier(random_state=1, max_iter=300)

clf.fit(X_train1, y_train1)

pred_mlp = clf.predict(X_test1)

from sklearn import metrics

acc_mlp = metrics.accuracy_score(pred_mlp,y_test1) * 100

loss_mlp= 100 - acc_mlp

print("---------------------------------------------")
print("  Performance Analysis - MLP ")
print("---------------------------------------------")

print()

print("1) Accuracy = " ,acc_mlp )
print()
print("2) Loss     = ",loss_mlp )
print()
print("3) Classification Report")
print()
print(classification_report(y_test1, pred_mlp, target_names=["Autism", "Non"]))


import pickle
with open('model.pickle', 'wb') as f:
    pickle.dump(clf, f)


#==========================================
# o	Long Short Term Memory (LSTM)
#==========================================

print("---------------------------------------------")
print("   LONG SHORT TERM MEMORY - LSTM         ")
print("---------------------------------------------")


from keras.models import Sequential
from keras.layers import LSTM

# Reshape input for LSTM
X_train_lstm = X_train1.values.reshape(X_train1.shape[0], X_train1.shape[1], 1)
X_test_lstm = X_test1.values.reshape(X_test1.shape[0], X_test1.shape[1], 1)

# LSTM model
model_lstm = Sequential()
model_lstm.add(LSTM(50, return_sequences=True, input_shape=(X_train_lstm.shape[1], 1)))
model_lstm.add(LSTM(50))
model_lstm.add(Dense(1, activation='sigmoid'))

model_lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model_lstm.fit(X_train_lstm, y_train1, epochs=10, batch_size=32, validation_data=(X_test_lstm, y_test1))


# Evaluate the LSTM
loss_lstm, accuracy_lstm = model_lstm.evaluate(X_test_lstm, y_test1)

# Make predictions
y_pred_lstm_probs = model_lstm.predict(X_test_lstm)

y_pred_lstm = (y_pred_lstm_probs > 0.5).astype(int)  


accuracy_lstm = accuracy_lstm * 100



print("1) Accuracy = " ,accuracy_lstm )
print()
print("2) Loss     = ",loss_lstm )
print()
print("3) Classification Report")
print()
print(classification_report(y_test1, y_pred_lstm, target_names=["Autism", "Non"]))





#==========================================
# o	Deep Neural Network (DNN)
#==========================================


print("---------------------------------------------")
print("   Deep Neural Network - DNN         ")
print("---------------------------------------------")


# DNN model
model_dnn = Sequential()
model_dnn.add(Dense(128, activation='relu', input_shape=(X_train1.shape[1],)))
model_dnn.add(Dense(64, activation='relu'))
model_dnn.add(Dense(32, activation='relu'))
model_dnn.add(Dense(1, activation='sigmoid'))

model_dnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model_dnn.fit(X_train1, y_train1, epochs=10, batch_size=32, validation_data=(X_test1, y_test1))

# Evaluate the DNN
loss_dnn, accuracy_dnn = model_dnn.evaluate(X_test1, y_test1)

# Make predictions
y_pred_dnn_probs = model_dnn.predict(X_test_lstm)

y_pred_dnn = (y_pred_dnn_probs > 0.5).astype(int)  


accuracy_dnn = accuracy_dnn * 100


print("1) Accuracy = " ,accuracy_dnn )
print()
print("2) Loss     = ",loss_dnn )
print()
print("3) Classification Report")
print()
print(classification_report(y_test1, y_pred_dnn, target_names=["Autism", "Non"]))



# --------------- COMPARISON GRAPH


import seaborn as sns
sns.barplot(x=["CNN-1D","LSTM","MLP","DNN"],y=[accuracy_cnn,accuracy_lstm,acc_mlp,accuracy_dnn])
plt.title("Comparison Graph")
plt.savefig("com.png")
plt.show()










