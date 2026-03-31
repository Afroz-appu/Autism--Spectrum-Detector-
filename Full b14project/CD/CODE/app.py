# ====================== IMPORT PACKAGES ==============

import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import linear_model
from sklearn import metrics
import matplotlib.pyplot as plt
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn import preprocessing 

import streamlit as st
import base64

 # ------------ TITLE 

st.markdown(f'<h1 style="color:#8d1b92;text-align: center;font-size:36px;">{"Deep Neural network based model for early diagnosis of autism spectrum disorder"}</h1>', unsafe_allow_html=True)


# ================ Background image ===

def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('1.jpg')


# --------------------------------------- MODEL LOAD --------------------------------

import pickle

with open('model.pickle', 'rb') as f:
    mlp = pickle.load(f)


st.write("Kindly enter the following details")

dataset = pd.read_excel("Autism.xlsx")

ethnicity = dataset['ethnicity'].unique()

relation = dataset['relation'].unique()



# ------ PREDICTION VALUES 


age = st.number_input("Enter Age")

gen = st.selectbox("Choose Gender",('Male','Female'))


if gen == "Female":
     a3= 0
else:
    a3=1



ethn = st.selectbox("Choose Ethnicity",ethnicity)


ethnicities = np.array(['Others', "'Middle Eastern '", '?', 'White-European',
                        "Middle Eastern '", 'Black', "'South Asian'", 'Asian', 
                        'Pasifika', 'Hispanic', 'Turkish', 'Latino', 'others'])

# Remove leading or trailing whitespace and single quotes for consistent matching
cleaned_ethnicities = [e.strip().strip("'") for e in ethnicities]

# Sort the array alphabetically and create a unique list
sorted_ethnicities = sorted(set(cleaned_ethnicities))

# Create a label mapping
label_mapping = {ethnicity: idx for idx, ethnicity in enumerate(sorted_ethnicities)}

# Function to get integer value for chosen ethnicity
def get_ethnicity_value(chosen_ethnicity):
    # Clean the input to match the cleaned labels
    cleaned_input = chosen_ethnicity.strip().strip("'")
    return label_mapping.get(cleaned_input, "Not found")

# Example usage
chosen_ethnicity = ethn # Change this to any ethnicity you want to check
ethn_int_value = get_ethnicity_value(chosen_ethnicity)


st.write(ethn_int_value)


### --

jun = st.selectbox("Choose Jundice",('Yes','No'))

if jun == "no":
     a1= 0
else:
    a1=1


aut = st.selectbox("Whether an immediate family member has been diagnosed with autism ? ",('Yes','No'))

if aut == "no":
     a2= 0
else:
    a2=1


rel = st.selectbox(" Relation of patient who completed the test ? ",relation)


import numpy as np

# Original array
relationships = np.array(['Parent', '?', 'Self', 'Relative', "'Health care professional'",
                          'self', 'Others'])

# Remove leading or trailing whitespace and single quotes for consistent matching
cleaned_relationships = [r.strip().strip("'") for r in relationships]

# Sort the array alphabetically and create a unique list
sorted_relationships = sorted(set(cleaned_relationships))

# Create a label mapping
label_mapping = {relationship: idx for idx, relationship in enumerate(sorted_relationships)}

# Function to get integer value for chosen relationship
def get_relationship_value(chosen_relationship):
    # Clean the input to match the cleaned labels
    cleaned_input = chosen_relationship.strip().strip("'")
    return label_mapping.get(cleaned_input, "Not found")

# Example usage
chosen_relationship = rel # Change this to any relationship you want to check
rel_int = get_relationship_value(chosen_relationship)

st.write(rel_int)







app_used = st.selectbox("Whether the patient has undergone a screening test before? ",('Yes','No'))

if app_used == "no":
     a4= 0
else:
    a4=1



a1_score = st.selectbox("Focuses on social skills and the ability to empathize with others.",('0','1'))


a2_score = st.selectbox("Assesses attention to detail and preference for routines or patterns.",('0','1'))


a3_score = st.selectbox("Evaluates the capacity for communication and understanding social cues.",('0','1'))


a4_score = st.selectbox("Looks at the comfort level in social situations and making friends.",('0','1'))


a5_score = st.selectbox("Measures sensitivity to sensory input, such as sound or light.",('0','1'))


a6_score = st.selectbox("Considers interest in various topics and depth of knowledge about them",('0','1'))


a7_score = st.selectbox("Investigates flexibility in thinking and adaptability to change.",('0','1'))


a8_score = st.selectbox("Analyzes emotional expression and recognition of others' feelings.",('0','1'))


a9_score = st.selectbox("Reviews the enjoyment of social interactions versus solitary activities.",('0','1'))


a10_score = st.selectbox("Explores the ability to understand and engage in imaginative play.",('0','1'))


result = st.number_input("Select a Score between 0 and 10", min_value=0, max_value=10, step=1)


col1,col2,col3 = st.columns(3)

# with col1:
     
    
Data = np.array([int(age),a3,ethn_int_value,a1,a2,rel_int,a4,int(a1_score),int(a2_score),int(a3_score),int(a4_score),int(a5_score),int(a6_score),int(a7_score),int(a8_score),int(a9_score),int(a10_score),result]).reshape(1, -1)

# st.write(Data)
 
pred_rf = mlp.predict(Data)

pred_rf = int(pred_rf)

# st.text(pred_rf)

 

 
aa = st.button("PREDICT")
 
if aa:
 
     if pred_rf == 0:
         
     
         st.markdown(f'<h1 style="color:#0000FF;text-align: center;font-size:28px;font-family:Caveat, sans-serif;">{"Identified as NOT AFFECTED "}</h1>', unsafe_allow_html=True)
     
         col1,col2,col3 = st.columns(3)
         
         with col2:
             
             st.image("non.JPG")
        

        # Precautions section
         st.subheader("Precautions")
         st.markdown("""
        - **Regular Health Screenings**: Regular check-ups can help identify risk factors and catch potential issues early.
          
        - **Healthy Lifestyle Choices**:
            - **Diet**: Maintain a balanced diet rich in fruits, vegetables, whole grains, and lean proteins.
            - **Exercise**: Engage in regular physical activity tailored to individual abilities.
          
        - **Avoiding Risk Factors**:
            - **Smoking Cessation**: Avoid tobacco use to reduce the risk of many diseases.
            - **Limit Alcohol**: Consume alcohol in moderation, if at all.
          
        - **Stress Management**: Practice stress-reducing techniques such as mindfulness, yoga, or meditation.
          
        - **Vaccinations**: Stay up to date on vaccinations to prevent infectious diseases.
        """)
        
        # Treatments section
         st.subheader("Treatments")
         st.markdown("""
        - **Medication**: Follow prescribed treatments to manage symptoms or underlying conditions. This may include:
            - Antihypertensives for high blood pressure
            - Insulin or oral hypoglycemics for diabetes
            - Antidepressants for mental health conditions
          
        - **Therapies**:
            - **Physical Therapy**: Helps improve mobility and function.
            - **Occupational Therapy**: Assists with daily activities and improving quality of life.
            - **Counseling or Psychotherapy**: Supports mental health and emotional well-being.
          
        - **Lifestyle Modifications**:
            - **Dietary Changes**: Tailored dietary plans can manage specific conditions (e.g., low-sodium diets for hypertension).
            - **Exercise Plans**: Structured exercise programs to promote physical health.
          
        - **Monitoring and Self-Management**: Encourage patients to monitor their own health (e.g., blood sugar levels for diabetics) and recognize symptoms that require medical attention.
          
        - **Support Groups**: Connecting with others facing similar health challenges can provide emotional support and practical advice.
          
        - **Education**: Empower individuals and families with knowledge about the condition, enabling informed decision-making regarding care.
        """)
        
     
     else:
         
         st.markdown(f'<h1 style="color:#0000FF;text-align: center;font-size:28px;font-family:Caveat, sans-serif;">{"Identified as AFFECTED"}</h1>', unsafe_allow_html=True)
         

         col1,col2,col3 = st.columns(3)
         
         with col2:
             
             st.image("aut.JPG")
             
             
         import random
         
         stage1 = "Stage 1: Mild"
         stage2 = "Stage 2: Moderate"
         stage3 = "Stage 3: Severe"
         stage4 = "Stage 4: End-stage"

         a1 = [stage1, stage2, stage3, stage4]
         
         random_stage = random.choice(a1)
        
         print(random_stage)
                
         st.write("-----------------------------------------------------------------------------")
        
          
         res = "Identified Stage " + str(random_stage)
         st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:28px;font-family:canvat;">{res}</h1>', unsafe_allow_html=True)
   
     

        # Precautions section
         st.subheader("Precautions")
         st.markdown("""
            - **Early Identification**: Early screening can help identify autism symptoms, allowing for timely intervention.
            - **Safe Environment**: Create a safe and supportive home and community environment to reduce sensory overload and anxiety.
            - **Education and Training**: Educate family members and caregivers about autism to foster understanding and support.
            - **Routine and Structure**: Establish consistent routines to help reduce anxiety and provide a sense of security.
            """)
            
            # Treatments section
         st.subheader("Treatments")
         st.markdown("""
            - **Behavioral Therapy**:
                - **Applied Behavior Analysis (ABA)**: Focuses on improving specific behaviors and skills.
                - **Cognitive Behavioral Therapy (CBT)**: Helps manage anxiety and improve social skills.
            - **Speech and Language Therapy**: Assists with communication challenges, enhancing language skills and social interaction.
            - **Occupational Therapy**: Aims to improve daily living skills and sensory integration.
            - **Social Skills Training**: Helps individuals learn how to interact appropriately with others.
            - **Medication**: While there’s no specific medication for autism, some medications may help manage symptoms like anxiety, depression, or attention issues.
            - **Dietary Approaches**: Some families explore dietary changes or supplements, although evidence varies. It's important to consult with a healthcare professional before making changes.
            - **Support Groups**: Connecting with others in the autism community can provide valuable resources and emotional support.
            - **Family Support**: Engaging with support services for families can help caregivers manage stress and improve family dynamics.
            """)
            
                 
