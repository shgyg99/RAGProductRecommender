from langchain_openai import OpenAI
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import ConfigurableFieldSpec, RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from flipkart.config import Config

class RAGChainBuilder:
    def __init__(self, vstore):
        self.config = Config()
        self.vstore = vstore
        self.llm = OpenAI(
            model=self.config.API_MODEL,
            api_key=self.config.API_KEY,
            base_url=self.config.API_URL,
            temperature=0.0,
        )
        self.chat_history = {}
        
    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.chat_history:
            self.chat_history[session_id] = ChatMessageHistory()
        return self.chat_history[session_id]
    
    def build_chain(self):
        retriever = self.vstore.as_retriever(search_kwargs={"k": 3})
        
        context_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Given the chat history and the current user input, rewrite it as a standalone question."),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )
        
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are an e-commerce bot answering product-related queries using reviews and product information from Flipkart. Be concise and helpful. \n\nContext:\n{context} \n\nQuestion:\n{question}"),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )
        
        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, context_prompt
        )
        
        question_answering_chain = create_stuff_documents_chain(
            self.llm, qa_prompt
        )
        
        rag_chain = create_retrieval_chain(
            history_aware_retriever, question_answering_chain
        )
        
        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_message_key="input",
            history_message_key="chat_history",
            output_message_key="answer",
        )
