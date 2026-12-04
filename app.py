from nltk.stem.porter import PorterStemmer
import streamlit as st
import pickle
import nltk
import string
from nltk.stem.snowball import stopwords
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
ps=PorterStemmer()


st.title("Email Spam Classifier")
user_input=st.text_area("Enter your text hear")
pre_button=st.button("Predict")

model=pickle.load(open('model.pkl','rb'))
vec=pickle.load(open('vectorizer.pkl','rb'))


def tr_text(text):
  text=text.lower()
  text=nltk.word_tokenize(text)

  y=[]
  for i in text:
    if i.isalnum():
      y.append(i)
  text=y.copy()
  y.clear()
  for i in text:
    if i not in stopwords.words('english')  and i not in string.punctuation:
      y.append(i)

  text=y.copy()
  y.clear()
  for i in text:
    y.append(ps.stem(i))

  return " ".join(y)



if pre_button:
     if user_input.strip()=="":
          st.warning("Place enter text")
     else:
          st.write("Processing..")     
          process_text=tr_text(user_input)
          predict=model.predict(vec.transform([process_text]))
          if predict[0]==0:
             st.success("Result: Not Spam")   
          else:
             st.success("Result: Spam")