from langchain_astradb import AstraDBVectorStore
from langchain_openai import OpenAIEmbeddings
from flipkart.data_converter import DataConverter
from flipkart.config import Config

class DataIngestion:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.config = Config()
        self.data_converter = DataConverter(file_path)
        self.embeddings = OpenAIEmbeddings(
            model=self.config.EMBED_MODEL,
            api_key=self.config.API_KEY,
            base_url=self.config.API_URL,
        )
        self.vstore = AstraDBVectorStore(
            api_endpoint=self.config.ASTRA_DB_API_ENDPOINT,
            token=self.config.ASTRA_DB_APPLICATION_TOKEN,
            namespace=self.config.ASTRA_DB_KEYSPACE,
            embedding=self.embeddings,
            collection_name="Flipkart"
        )

    def ingest(self, load_existing: bool = False):
        
        if load_existing:
            print("Loading existing data from AstraDB...")
            self.vstore
            
        docs = self.data_converter.convert()
        self.vstore.add_documents(docs)
        
        return self.vstore
    