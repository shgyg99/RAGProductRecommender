from flask import render_template, Flask, request, Response
from prometheus_client import generate_latest, Counter
from flipkart.data_ingestion import DataIngestor
from flipkart.rag_chain import RAGChainBuilder

from dotenv import load_dotenv
load_dotenv()

REQUEST_COUNT = Counter('request_count', 'Total number of requests received')

def create_app():
    
    app = Flask(__name__)
    
    vector_store = DataIngestor(file_path='data/flipkart_product_review.csv').ingest(load_existing=True)
    rag_chain = RAGChainBuilder(vstore=vector_store).build_chain()
    
    @app.route("/")
    def index():
        REQUEST_COUNT.inc()
        return render_template("index.html")
    
    @app.route("/get", methods=["POST"])
    def get_response():
        
        user_input = request.form["msg"]
        
        response = rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": "user-session"}}
        )['answer']
        
        return response
    
    @app.route("/metrics")
    def metrics():
        return Response(generate_latest(), mimetype="text/plain")
    
    return app
    
    
if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)
    