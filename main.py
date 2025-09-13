import os
import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.schema import Document
import time
from urllib.parse import urlparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set Hugging Face token (optional for local pipeline)
HF_TOKEN = os.getenv("HF_TOKEN")

class WebQASystem:
    def __init__(self):
        self.llm = None
        self.embeddings = None
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the LLM and embeddings models once"""
        try:
            from transformers import pipeline
            
            logger.info("Loading text generation model...")
            pipe = pipeline(
                "text2text-generation",
                model="google/flan-t5-small",
                max_length=512,
                device=-1  # Use CPU, set to 0 for GPU
            )
            
            self.llm = HuggingFacePipeline(pipeline=pipe)
            
            logger.info("Loading embeddings model...")
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            logger.info("Models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise

    def is_valid_url(self, url: str) -> bool:
        """Validate URL format"""
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except:
            return False

    def load_website_content(self, url: str) -> str:
        """Load and clean web content with improved error handling"""
        if not self.is_valid_url(url):
            raise ValueError("Invalid URL format")
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
        
        try:
            logger.info(f"Fetching content from: {url}")
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Remove unwanted elements
            for tag in soup(["script", "style", "header", "footer", "nav", "aside", "advertisement"]):
                tag.extract()
            
            # Try to find main content areas first
            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
            if main_content:
                text = main_content.get_text(separator=" ", strip=True)
            else:
                text = soup.get_text(separator=" ", strip=True)
            
            # Clean up extra whitespace
            text = ' '.join(text.split())
            
            logger.info(f"Extracted {len(text)} characters of content")
            return text
            
        except requests.RequestException as e:
            raise Exception(f"Error fetching URL: {e}")
        except Exception as e:
            raise Exception(f"Error parsing content: {e}")

    def create_vector_store(self, text: str):
        """Create vector store from text content"""
        if not text.strip():
            raise ValueError("No content to process")

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,  # Increased overlap for better context
            separators=["\n\n", "\n", ".", "!", "?", " "]
        )
        
        chunks = splitter.split_text(text)
        
        if not chunks:
            raise ValueError("No text chunks created from content")
        
        logger.info(f"Created {len(chunks)} text chunks")
        
        # Create documents
        docs = [Document(page_content=chunk, metadata={'chunk_id': i}) 
                for i, chunk in enumerate(chunks)]

        # Create vector store
        vectorstore = FAISS.from_documents(docs, self.embeddings)
        return vectorstore

    def answer_question(self, url: str, question: str) -> dict:
        """Main method to answer questions from URL content"""
        start_time = time.time()
        
        try:
            # Load and process content
            text = self.load_website_content(url)
            
            if len(text.strip()) < 100:
                return {
                    "answer": "Insufficient content found on the webpage.",
                    "success": False,
                    "processing_time": time.time() - start_time
                }

            # Create vector store
            vectorstore = self.create_vector_store(text)
            
            # Create QA chain
            retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}  # Retrieve top 3 relevant chunks
            )
            
            qa = RetrievalQA.from_chain_type(
                llm=self.llm, 
                retriever=retriever,
                return_source_documents=True
            )

            # Get answer
            logger.info("Generating answer...")
            result = qa.invoke({"query": question})
            
            processing_time = time.time() - start_time
            
            return {
                "answer": result["result"],
                "source_documents": [doc.page_content[:200] + "..." 
                                   for doc in result["source_documents"]],
                "success": True,
                "processing_time": processing_time,
                "content_length": len(text),
                "num_chunks": len(text.split())
            }
        
        except Exception as e:
            return {
                "answer": f"Error processing request: {str(e)}",
                "success": False,
                "processing_time": time.time() - start_time
            }

def main():
    """Main interactive function"""
    print("🔍 Web Content Question Answering System")
    print("=" * 50)
    
    # Initialize system
    try:
        qa_system = WebQASystem()
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        return
    
    while True:
        print("\nOptions:")
        print("1. Ask a question about a webpage")
        print("2. Exit")
        
        choice = input("\nEnter your choice (1-2): ").strip()
        
        if choice == "1":
            url = input("\n📰 Enter news/webpage URL: ").strip()
            if not url:
                print("❌ Please enter a valid URL")
                continue
                
            question = input("❓ Enter your research question: ").strip()
            if not question:
                print("❌ Please enter a valid question")
                continue
            
            print("\n🔄 Processing... This may take a moment.")
            result = qa_system.answer_question(url, question)
            
            print(f"\n{'='*50}")
            if result["success"]:
                print(f"✅ Answer: {result['answer']}")
                print(f"\n📊 Stats:")
                print(f"   • Processing time: {result['processing_time']:.2f} seconds")
                print(f"   • Content length: {result['content_length']} characters")
                print(f"   • Number of chunks: {result['num_chunks']}")
                
                if result.get("source_documents"):
                    print(f"\n📚 Source excerpts:")
                    for i, doc in enumerate(result["source_documents"], 1):
                        print(f"   {i}. {doc}")
            else:
                print(f"❌ Error: {result['answer']}")
                
        elif choice == "2":
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1 or 2.")

if __name__ == "__main__":
    main()