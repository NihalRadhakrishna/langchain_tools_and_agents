import os
import requests
import streamlit as st 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import initialize_agent, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain import hub
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain.memory import ConversationBufferMemory


load_dotenv()
os.environ['LANGCHAIN_TRACING_V2'] = "true"
os.environ['TAVILY_API_KEY'] = os.getenv('TAVILY_API_KEY')


st.title("Agents and tools chatbot")

if 'store' not in st.session_state:
    st.session_state.store = {}

session_id = st.text_input("Session ID", value="Default Session")

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

with st.sidebar:
    st.subheader("Adjust the params.")
    groq_api_key = st.text_input("Enter your Groq API Key", type="password")
    temperature = st.slider('Temperature', 0.0, 2.0, value=0.2, step=0.1, format='%0.1f')
    max_tokens = st.slider('Max Tokens', 10, 500, value=300, step=1)


llm = ChatGroq(model="llama-3.1-8b-instant",
               api_key=groq_api_key, 
               temperature=temperature, 
               max_tokens=max_tokens)


wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
tavily = TavilySearchResults(max_results=3)
tools = [wiki, arxiv, tavily]


prompt = hub.pull("hwchase17/openai-functions-agent")


memory = ConversationBufferMemory(
    memory_key="chat_history", 
    return_messages=True
)

agent = initialize_agent(llm=llm, 
                         tools=tools,
                         memory=memory, 
                         verbose=True,
                         agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION)


query = st.chat_input("Ask me anything!")

if not groq_api_key:
    st.warning("⚠️ Please enter your Groq API key in the sidebar.")
elif query:
    chat_history = get_session_history(session_id)
    chat_history.add_user_message(query)
    

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            callback = StreamlitCallbackHandler(st.container())
            result = agent.invoke(
                input=query,
                callbacks=[callback]
            )
    
        assistant_text = result.get("output") or str(result)
        st.markdown(assistant_text)
        chat_history.add_ai_message(assistant_text)
