
import streamlit as st
import pickle
from streamlit_option_menu import option_menu

st.set_page_config(page_title="AI Health Assistant", page_icon="🩺", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header {visibility:hidden;}
[data-testid="stAppViewContainer"]{
background:linear-gradient(135deg,#0F172A,#1E293B,#0B1220);
}
[data-testid="stSidebar"]{background:#111827;}
h1,h2,h3,label,p,div{color:white;}
.stButton>button{width:100%;height:52px;border-radius:12px;font-weight:bold;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return {
        'diabetes': pickle.load(open('Models/diabetes_model.sav','rb')),
        'heart_disease': pickle.load(open('Models/heart_disease_model.sav','rb')),
        'parkinsons': pickle.load(open('Models/parkinsons_model.sav','rb')),
        'lung_cancer': pickle.load(open('Models/lungs_disease_model.sav','rb')),
        'thyroid': pickle.load(open('Models/Thyroid_model.sav','rb'))
    }

models = load_models()

with st.sidebar:
    selected = option_menu(
        "🩺 AI Health Assistant",
        ["Diabetes Prediction","Heart Disease Prediction","Parkinsons Prediction","Lung Cancer Prediction","Hypo-Thyroid Prediction"],
        icons=["activity","heart","person","lungs","clipboard2-pulse"],
        default_index=0
    )

st.title("🩺 AI Disease Prediction System")
a,b,c=st.columns(3)
a.metric("Models","5")
b.metric("Status","Online")
c.metric("Theme","Premium")

def result_box(pred):
    if pred == 1:
        st.error("⚠️ High Risk Detected")
    else:
        st.success("✅ Low Risk Detected")

if selected=="Diabetes Prediction":
    c1,c2=st.columns(2)
    with c1:
        Pregnancies=st.number_input("Pregnancies",0)
        Glucose=st.number_input("Glucose",0)
        BloodPressure=st.number_input("Blood Pressure",0)
        SkinThickness=st.number_input("Skin Thickness",0)
    with c2:
        Insulin=st.number_input("Insulin",0)
        BMI=st.number_input("BMI",0.0)
        DPF=st.number_input("Diabetes Pedigree Function",0.0)
        Age=st.number_input("Age",1)
    if st.button("Predict Diabetes"):
        p=models['diabetes'].predict([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DPF,Age]])
        result_box(p[0])

elif selected=="Heart Disease Prediction":
    c1,c2=st.columns(2)
    with c1:
        age=st.number_input("Age",1)
        sex=st.selectbox("Gender",[1,0])
        cp=st.number_input("Chest Pain Type",0)
        trestbps=st.number_input("Resting BP",0)
        chol=st.number_input("Cholesterol",0)
        fbs=st.number_input("FBS",0)
    with c2:
        restecg=st.number_input("Rest ECG",0)
        thalach=st.number_input("Max Heart Rate",0)
        exang=st.number_input("Exercise Angina",0)
        oldpeak=st.number_input("Old Peak",0.0)
        slope=st.number_input("Slope",0)
        ca=st.number_input("CA",0)
        thal=st.number_input("Thal",0)
    if st.button("Predict Heart Disease"):
        p=models['heart_disease'].predict([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]])
        result_box(p[0])

elif selected=="Parkinsons Prediction":
    vals=[]
    cols=st.columns(2)
    fields=["fo","fhi","flo","Jitter%","JitterAbs","RAP","PPQ","DDP","Shimmer","ShimmerDB","APQ3","APQ5","APQ","DDA","NHR","HNR","RPDE","DFA","spread1","spread2","D2","PPE"]
    for i,f in enumerate(fields):
        with cols[i%2]:
            vals.append(st.number_input(f,key=f))
    if st.button("Predict Parkinsons"):
        p=models['parkinsons'].predict([vals])
        result_box(p[0])

elif selected=="Lung Cancer Prediction":
    fields=["Gender","Age","Smoking","Yellow Fingers","Anxiety","Peer Pressure","Chronic Disease","Fatigue","Allergy","Wheezing","Alcohol","Coughing","Shortness Breath","Swallow Difficulty","Chest Pain"]
    vals=[]
    for f in fields:
        vals.append(st.number_input(f,key=f))
    if st.button("Predict Lung Cancer"):
        p=models['lung_cancer'].predict([vals])
        result_box(p[0])

elif selected=="Hypo-Thyroid Prediction":
    age=st.number_input("Age",1)
    sex=st.number_input("Sex",0)
    on_thyroxine=st.number_input("On Thyroxine",0)
    tsh=st.number_input("TSH",0.0)
    t3_measured=st.number_input("T3 Measured",0)
    t3=st.number_input("T3",0.0)
    tt4=st.number_input("TT4",0.0)
    if st.button("Predict Thyroid"):
        p=models['thyroid'].predict([[age,sex,on_thyroxine,tsh,t3_measured,t3,tt4]])
        result_box(p[0])

st.markdown("---")
st.markdown("<center>Developed by Gaurav Mali ❤️</center>", unsafe_allow_html=True)
