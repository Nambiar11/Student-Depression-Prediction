import streamlit as st
import requests
import pickle
import pandas as pd
import base64
import ollama
st.set_page_config(page_title="Student Depression Predictor",layout="wide")
def add_bg(image):
    with open(image,"rb") as f:
        encoded=base64.b64encode(f.read()).decode()
#     st.markdown(
#         f"""
#         <style>
#         .stApp{{
#         background-image:
#         url("data:image/jpg;base64,{encoded}");
#         background-size:cover;
#         background-position:center;
#         background-repeat:no-repeat;
#         background-attachment:fixed;

#         }}
#         </style>
#         """,
#         unsafe_allow_html=True
    
#     )


# add_bg("image.jpg")
with open("model.pkl","rb") as file:
    model=pickle.load(file)
def generate_explanation(prediction,data):
    prompt=f"""
    A student has completed a Student Wellness Assessment.
    Machine Learning output : {prediction}
    Assessment information:{data}
    Explain the output in simple language.
    Instructions:
    1.Be very supportive and empathetic.
    2.Give the best possible solutions to overcome the issues faced by students as per the assessment report.
    3.Maintain Professional Language.
    4.Give mental health awareness.

    Keep the explanation simple and concise
    """
    response = ollama.chat(
        model="llama3.2",
        messages=[
        {
            "role":"system",
            "content":"You are a responsible student mental health wellness assistant."
       },
       {
           "role":"user",
           "content":prompt
       }
        ],
        options={"temerature":0.5,"num_predict":200}
    )
    return response["message"]["content"]
def chatbot_response(messages):

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": """
                You are an AI Student Mental Wellness Assistant.

                Your responsibilities:
                1. Help students manage academic pressure.
                2. Suggest healthy study habits.
                3. Provide general stress management techniques.
                4. Encourage healthy sleep routines.
                5. Promote mental health awareness.
                6. Respond in a supportive and empathetic manner.

                Important instructions:
                - Never diagnose depression.
                - Never prescribe medication.
                - Do not replace professional mental health care.
                - Encourage professional support when appropriate.
                - If someone may be in immediate danger,
                  encourage contacting emergency services
                  and a trusted person immediately.

                Keep answers simple, professional and concise.
                """
            }
        ] + messages,
         options={"temerature":0.5,"num_predict":200}
    )

    return response["message"]["content"]


st.header("Student Information")
gender=st.selectbox("Gender",["Female","Male"])
g_mapping={"Female":0,"Male":1}
gender_encoded=g_mapping[gender]
age=st.number_input("Age")
f_bg=st.selectbox("Family_background",['Lower Middle class', 'Middle class', 'Rich class'])
f_map={'Lower Middle class':0, 'Middle class':1, 'Rich class':2}
fam_bg=f_map[f_bg]
rln=st.selectbox("Relationship Status",['Complicated', 'In a Relationship', 'Single'])
rln_map={'Complicated':0, 'In a Relationship':1, 'Single':2}
relationship=rln_map[rln]
m_status=st.selectbox("Marital_status",['Married', 'Separated', 'Unmarried'])
m_map={'Married':0, 'Separated':1, 'Unmarried':2}
marital_status=m_map[m_status]
living=st.selectbox("Living_style",['Bachelor', 'Family'])
liv_map={'Bachelor':0, 'Family':1}
living_style=liv_map[living]
Current_semester=st.number_input("Current_semester",min_value=0,max_value=13)
cgpa=st.number_input("CGPA",min_value=0.0,max_value=4.0)
f_circle=st.selectbox("friend_circle",['No', 'Yes'])
f_c_map={'No':0, 'Yes':1}
friend_circle=f_c_map[f_circle]
health=st.selectbox("Health_condition",['Abnormal', 'Critical', 'Good', 'Normal'])
h_map={'Abnormal':0, 'Critical':1, 'Good':2, 'Normal':3}
health_condition=h_map[health]
Cost_without_study=st.number_input("Cost without study")

if st.button("Predict"):
    df=pd.DataFrame({
        'Gender':[gender_encoded], 'Age':[age], 'Family_background':[fam_bg], 'Relationship_status':[relationship],
       'Marital_status':[marital_status], 'Living_style':[living_style], 'Current_semester':[Current_semester], 'CGPA':[cgpa],
       'friend_circle':[friend_circle], 'Health_condition':[health_condition], 'Cost_without_study':[Cost_without_study]
    })

    result = model.predict(df)[0]
    if result == 0:
        st.success("Not in Depression")
    else:
        st.success("Falling in Depression")
   
    st.subheader("AI Generated Explanation")
    with st.spinner("AI is generating results..."):
        explanation=generate_explanation(result,df)
    st.write(explanation)
st.divider()
st.header("AI Student Wellness Chatbot")
st.write("Have questions about academic stress, sleep, "
    "study habits or mental wellness? Ask our AI assistant.")
if "messages" not in st.session_state:
    st.session_state.messages=[]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
prompt=st.chat_input("Ask your wellness Assistant..")
if prompt:
    st.session_state.messages.append({
        "role":"user",
        "content":prompt
    })
    with st.chat_message("user"):
        st.markdown(prompt)
    try:
        with st.chat_message("assistant"):
            with st.spinner("AI is thinking.."):
                answer=chatbot_response(
                    st.session_state.messages[-6:]
                )
            st.markdown(answer)
        st.session_state.messages.append({
            "role":"assistant",
            "content":answer
        })
    except Exception as e:
        st.error(
            f"Unable to connect to ollama:{e}"
        )
st.divider()