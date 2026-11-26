import streamlit as st,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
data=[("Council approved a public park after community vote","REAL"),("Scientists published peer reviewed research","REAL"),("Transport department released official schedules","REAL"),("School opened a new library","REAL"),("Officials published rainfall measurements","REAL"),("Secret potion cures every illness instantly","FAKE"),("All banks close tomorrow anonymous message","FAKE"),("Celebrity replaced by robot overnight","FAKE"),("One food makes people invisible","FAKE"),("Moon vanished according to viral post","FAKE")]
df=pd.DataFrame(data,columns=["text","label"]); m=Pipeline([("tfidf",TfidfVectorizer()),("clf",LogisticRegression())]); m.fit(df.text,df.label)
st.title("Fake News Text Classifier"); st.caption("Tiny educational demo—not a fact-checker.")
txt=st.text_area("Paste a statement")
if st.button("Analyze"):
 if txt.strip(): st.metric("Demo prediction",m.predict([txt])[0]); st.warning("This is not proof. Verify claims with reliable sources.")
st.dataframe(df)
