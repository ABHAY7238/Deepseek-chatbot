import streamlit as st
from langchain_openai import ChatOpenAI

#enter your API key here
API_KEY = st.sidebar.text_input("Enter your DeepSeek API Key", type="password") 


llm = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com",
    model="deepseek-chat"
)

st.title("DeepSeek Chatbot")

user_input = st.text_input("Ask something:")

if user_input:
    response = llm.invoke(user_input)
    st.write(response.content)