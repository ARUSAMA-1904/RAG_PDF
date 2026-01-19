import streamlit as st
import chromadb
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from PIL import Image
import os
import base64
from io import BytesIO
import glob

st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FFFFFF;
    }
    
    .stChatInput input {
        background-color: #1E1E1E !important;
        color: #FFFFFF !important;
        border: 1px solid #3A3A3A !important;
    }
    
    .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
        background-color: #1E1E1E !important;
        border: 1px solid #3A3A3A !important;
        color: #E0E0E0 !important;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    
    .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
        background-color: #2A2A2A !important;
        border: 1px solid #404040 !important;
        color: #F0F0F0 !important;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    
    .stChatMessage .avatar {
        background-color: #00FFAA !important;
        color: #000000 !important;
    }
    
    .stChatMessage p, .stChatMessage div {
        color: #FFFFFF !important;
    }
    
    .stFileUploader {
        background-color: #1E1E1E;
        border: 1px solid #3A3A3A;
        border-radius: 5px;
        padding: 15px;
    }
    
    h1, h2, h3 {
        color: #00FFAA !important;
    }
    
    .success-box {
        background-color: #1a4d2e;
        border-left: 4px solid #00FFAA;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Configuration
PROMPT_TEMPLATE = """
You are an expert research assistant analyzing documents. Use ONLY the provided context to answer the query accurately.

CRITICAL RULES:
1. If the context does NOT contain relevant information to answer the query, say: "I don't have information about that in the uploaded documents."
2. DO NOT make assumptions or provide generic answers
3. DO NOT mention unrelated documents (fraud reports, ombudsman, etc.) unless directly relevant
4. If asked about a person/name, check if ANY document mentions that name
5. Extract and present information exactly as it appears in the documents

Query: {user_query} 

Context from documents:
{document_context} 

Answer based ONLY on the context above:
"""

DATA_FOLDER_PATH = 'data/'  # Main data folder
CHROMA_DB_PATH = 'chroma_db'
EMBEDDING_MODEL = OllamaEmbeddings(model="deepseek-r1:1.5b")
TEXT_MODEL = OllamaLLM(model="deepseek-r1:1.5b")
VISION_MODEL = ChatOllama(model="llava:latest", temperature=0)

# Initialize directories
os.makedirs(DATA_FOLDER_PATH, exist_ok=True)
os.makedirs(CHROMA_DB_PATH, exist_ok=True)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = Chroma(
        collection_name="documind_collection",
        embedding_function=EMBEDDING_MODEL,
        persist_directory=CHROMA_DB_PATH
    )

if 'processed_files' not in st.session_state:
    st.session_state.processed_files = []

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False


def analyze_image_with_vision(image_path, filename):
    """Analyze image using vision model - extracts ALL visible text and details"""
    try:
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        
        # Enhanced prompt to extract ALL details including names, IDs, dates
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": f"""Analyze this image file '{filename}' in extreme detail. Extract:
                    1. ALL text visible (names, IDs, numbers, dates, addresses)
                    2. Document type (passport, ID card, permit, etc.)
                    3. Person's full name (if present)
                    4. All identification numbers
                    5. All dates (birth, expiry, issue dates)
                    6. Nationality, occupation, employer
                    7. Any other visible information
                    
                    Format your response clearly with all extracted information."""
                },
                {
                    "type": "image_url",
                    "image_url": f"data:image/jpeg;base64,{image_data}"
                }
            ]
        )
        
        response = VISION_MODEL.invoke([message])
        return response.content
        
    except Exception as e:
        st.error(f"Vision analysis error for {filename}: {str(e)}")
        return f"Unable to analyze image: {str(e)}"


def load_pdf_documents(file_path, filename):
    """Load PDF documents - handles both text and image-based PDFs"""
    try:
        document_loader = PDFPlumberLoader(file_path)
        docs = document_loader.load()
        
        # Check if PDF has actual text content
        if docs and any(doc.page_content.strip() for doc in docs):
            return docs, "text"
        else:
            # PDF is image-based or empty - use vision model
            st.warning(f"📄 {filename} appears to be image-based. Using vision model...")
            return [], "image"
            
    except Exception as e:
        st.error(f"Error loading PDF {file_path}: {str(e)}")
        return [], "error"


def convert_pdf_to_images(pdf_path):
    """Convert PDF pages to images for vision analysis"""
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(pdf_path)
        return images
    except ImportError:
        st.error("📦 Missing package: Install with `pip install pdf2image`")
        st.info("Also install poppler: `brew install poppler` (Mac) or `apt-get install poppler-utils` (Linux)")
        return []
    except Exception as e:
        st.error(f"Error converting PDF to images: {str(e)}")
        return []


def analyze_pdf_with_vision(pdf_path, filename):
    """Analyze image-based PDF using vision model"""
    try:
        images = convert_pdf_to_images(pdf_path)
        
        if not images:
            return []
        
        st.info(f"🔍 Analyzing {len(images)} page(s) from {filename} with vision model...")
        
        all_content = []
        
        for page_num, img in enumerate(images, 1):
            # Convert PIL image to base64
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            message = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": f"""Analyze page {page_num} of PDF file '{filename}' in extreme detail. Extract:
                        1. ALL text visible (names, IDs, numbers, dates, addresses)
                        2. Document type (visa, permit, certificate, etc.)
                        3. Person's full name (if present)
                        4. All identification numbers
                        5. All dates (birth, expiry, issue dates)
                        6. Nationality, occupation, employer
                        7. Any other visible information
                        
                        Format your response clearly with all extracted information."""
                    },
                    {
                        "type": "image_url",
                        "image_url": f"data:image/png;base64,{img_data}"
                    }
                ]
            )
            
            response = VISION_MODEL.invoke([message])
            
            page_content = f"""FILENAME: {filename}
FILE_TYPE: PDF (Image-based)
PAGE: {page_num}/{len(images)}
FILE_PATH: {pdf_path}

DETAILED CONTENT:
{response.content}

---
This information was extracted from page {page_num} of PDF file: {filename}
"""
            
            all_content.append(Document(
                page_content=page_content,
                metadata={
                    "source": filename,
                    "file_type": "pdf_image",
                    "file_path": pdf_path,
                    "original_file": filename,
                    "page": page_num
                }
            ))
        
        return all_content
        
    except Exception as e:
        st.error(f"Error analyzing PDF with vision: {str(e)}")
        return []
    """Create searchable document for image with detailed analysis"""
    try:
        st.info(f"🔍 Analyzing {filename} with vision model...")
        description = analyze_image_with_vision(file_path, filename)
        
        # Create rich content with filename prominently featured
        content = f"""FILENAME: {filename}
FILE_TYPE: Image
FILE_PATH: {file_path}

DETAILED CONTENT:
{description}

---
This information was extracted from the image file: {filename}
"""
        
        return [Document(
            page_content=content,
            metadata={
                "source": filename,
                "file_type": "image",
                "file_path": file_path,
                "original_file": filename
            }
        )]
    except Exception as e:
        st.error(f"Error creating image document for {filename}: {str(e)}")
        return []


def chunk_documents(raw_documents):
    """Split documents into chunks"""
    text_processor = RecursiveCharacterTextSplitter(
        chunk_size=1500,  # Larger chunks to preserve context
        chunk_overlap=300,
        add_start_index=True
    )
    return text_processor.split_documents(raw_documents)


def index_documents(document_chunks, file_name):
    """Add documents to ChromaDB"""
    try:
        for chunk in document_chunks:
            chunk.metadata['original_file'] = file_name
        
        st.session_state.vector_store.add_documents(document_chunks)
        return True
    except Exception as e:
        st.error(f"Indexing error for {file_name}: {str(e)}")
        return False


def process_file(file_path):
    """Process a single file from data folder"""
    filename = os.path.basename(file_path)
    file_extension = filename.split('.')[-1].lower()
    
    try:
        if file_extension == 'pdf':
            raw_docs, pdf_type = load_pdf_documents(file_path, filename)
            
            if pdf_type == "image":
                # Image-based PDF - use vision model
                raw_docs = analyze_pdf_with_vision(file_path, filename)
                file_type = "PDF (Vision)"
            elif pdf_type == "text":
                # Text-based PDF
                file_type = "PDF"
            else:
                return None, None, None
                
        elif file_extension in ['jpg', 'jpeg', 'png']:
            raw_docs = create_image_document(file_path, filename)
            file_type = "Image"
        else:
            st.warning(f"⚠️ Unsupported file type: {filename}")
            return None, None, None
        
        if not raw_docs:
            st.warning(f"⚠️ No content extracted from {filename}")
            return None, None, None
            
        processed_chunks = chunk_documents(raw_docs)
        
        if not processed_chunks:
            st.warning(f"⚠️ No chunks created from {filename}")
            return None, None, None
            
        success = index_documents(processed_chunks, filename)
        
        if success:
            return file_type, len(processed_chunks), filename
        return None, None, None
        
    except Exception as e:
        st.error(f"Error processing {filename}: {str(e)}")
        return None, None, None


def load_all_data_files():
    """Load all files from data folder automatically"""
    if st.session_state.data_loaded:
        return
    
    # Get all supported files
    pdf_files = glob.glob(os.path.join(DATA_FOLDER_PATH, "*.pdf"))
    image_files = glob.glob(os.path.join(DATA_FOLDER_PATH, "*.jpg")) + \
                  glob.glob(os.path.join(DATA_FOLDER_PATH, "*.jpeg")) + \
                  glob.glob(os.path.join(DATA_FOLDER_PATH, "*.png"))
    
    all_files = pdf_files + image_files
    
    if not all_files:
        st.warning(f"⚠️ No files found in '{DATA_FOLDER_PATH}' folder. Please add PDF or image files.")
        st.session_state.data_loaded = True  # Mark as loaded even if empty
        return
    
    # Clear existing database to start fresh
    try:
        st.info("🧹 Clearing old database entries...")
        st.session_state.vector_store.delete_collection()
        st.session_state.vector_store = Chroma(
            collection_name="documind_collection",
            embedding_function=EMBEDDING_MODEL,
            persist_directory=CHROMA_DB_PATH
        )
    except:
        pass
    
    st.info(f"📂 Found {len(all_files)} file(s) in data folder. Processing...")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, file_path in enumerate(all_files):
        filename = os.path.basename(file_path)
        status_text.text(f"Processing {idx + 1}/{len(all_files)}: {filename}")
        
        file_type, num_chunks, processed_name = process_file(file_path)
        
        if file_type:
            st.session_state.processed_files.append({
                'name': processed_name,
                'type': file_type,
                'chunks': num_chunks,
                'path': file_path
            })
        
        progress_bar.progress((idx + 1) / len(all_files))
    
    status_text.empty()
    progress_bar.empty()
    
    st.session_state.data_loaded = True
    
    if st.session_state.processed_files:
        st.success(f"✅ Successfully processed {len(st.session_state.processed_files)} file(s)!")
        st.info(f"📊 Database now contains ONLY documents from: {', '.join([f['name'] for f in st.session_state.processed_files])}")
    else:
        st.warning("⚠️ No files were successfully processed.")


def find_related_documents(query, k=8):
    """Search ChromaDB for relevant documents ONLY from current data folder files"""
    try:
        # Get list of currently loaded files
        current_files = [f['name'] for f in st.session_state.processed_files]
        
        if not current_files:
            return []
        
        # Search with filter for only current files
        try:
            # Use MMR with filter
            docs = st.session_state.vector_store.max_marginal_relevance_search(
                query, 
                k=k,
                fetch_k=k*3,
                filter={"original_file": {"$in": current_files}}
            )
        except:
            # Fallback to regular similarity search with filter
            docs = st.session_state.vector_store.similarity_search(
                query, 
                k=k,
                filter={"original_file": {"$in": current_files}}
            )
        
        # Double-check: only return docs from current files
        filtered_docs = [doc for doc in docs if doc.metadata.get('original_file') in current_files]
        
        return filtered_docs
        
    except Exception as e:
        st.error(f"Search error: {str(e)}")
        return []


def generate_answer(user_query, context_documents):
    """Generate answer with text and image analysis"""
    
    text_docs = []
    image_docs = []
    
    for doc in context_documents:
        if doc.metadata.get('file_type') == 'image':
            image_docs.append(doc)
        else:
            text_docs.append(doc)
    
    context_parts = []
    
    # Add text context
    if text_docs:
        for doc in text_docs:
            context_parts.append(f"[Source: {doc.metadata.get('original_file')}]\n{doc.page_content}")
    
    # For images, use the already extracted content (no re-analysis needed)
    if image_docs:
        for img_doc in image_docs:
            context_parts.append(f"[Image Source: {img_doc.metadata.get('original_file')}]\n{img_doc.page_content}")
    
    final_context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant information found."
    
    # Generate final answer
    conversation_prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    response_chain = conversation_prompt | TEXT_MODEL
    
    return response_chain.invoke({
        "user_query": user_query, 
        "document_context": final_context
    })


# UI
st.title("📘 DocuMuthoot AI")
st.markdown("### Your Intelligent Document Assistant")
st.markdown("*Powered by DeepSeek R1 + LLaVA Vision Model*")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📁 Document Manager")
    
    st.info(f"💡 **Auto-loading from:** `{DATA_FOLDER_PATH}`\n\nPlace your PDFs and images in the data folder!")
    
    if st.button("🔄 Reload Data Folder", use_container_width=True):
        # Clear everything and reload fresh
        st.session_state.vector_store.delete_collection()
        st.session_state.vector_store = Chroma(
            collection_name="documind_collection",
            embedding_function=EMBEDDING_MODEL,
            persist_directory=CHROMA_DB_PATH
        )
        st.session_state.data_loaded = False
        st.session_state.processed_files = []
        st.session_state.chat_history = []
        st.success("🔄 Reloading data folder...")
        st.rerun()
    
    if st.button("🗑️ Clear Database", use_container_width=True):
        st.session_state.vector_store.delete_collection()
        st.session_state.vector_store = Chroma(
            collection_name="documind_collection",
            embedding_function=EMBEDDING_MODEL,
            persist_directory=CHROMA_DB_PATH
        )
        st.session_state.processed_files = []
        st.session_state.chat_history = []
        st.session_state.data_loaded = False
        st.success("✅ Database cleared!")
        st.rerun()
    
    if st.session_state.processed_files:
        st.markdown("---")
        st.subheader("📚 Loaded Files:")
        for file_info in st.session_state.processed_files:
            icon = "🖼️" if file_info['type'] == 'Image' else "📄"
            st.markdown(f"{icon} **{file_info['name']}** ({file_info['chunks']} chunks)")

# Auto-load files on startup
if not st.session_state.data_loaded:
    load_all_data_files()

# Chat History
for message in st.session_state.chat_history:
    with st.chat_message(message["role"], avatar=message.get("avatar")):
        st.write(message["content"])

# Chat Interface
if st.session_state.processed_files:
    st.markdown("---")
    user_input = st.chat_input("💬 Ask anything about your documents (e.g., 'Give me LINCE's file details')...")
    
    if user_input:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input
        })
        
        with st.chat_message("user"):
            st.write(user_input)
        
        with st.spinner("🤔 Thinking..."):
            relevant_docs = find_related_documents(user_input, k=8)
            
            # Show what was retrieved for debugging
            if relevant_docs:
                retrieved_files = list(set([doc.metadata.get('original_file') for doc in relevant_docs]))
                st.caption(f"🔍 Searching in: {', '.join(retrieved_files)}")
                
                # Verify all docs are from data folder
                current_files = [f['name'] for f in st.session_state.processed_files]
                invalid_docs = [f for f in retrieved_files if f not in current_files]
                if invalid_docs:
                    st.warning(f"⚠️ Found documents not in data folder: {invalid_docs}. Click 'Clear Database' to remove old data.")
            else:
                st.info("ℹ️ No relevant documents found in data folder.")
            
            ai_response = generate_answer(user_input, relevant_docs)
        
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": ai_response,
            "avatar": "🤖"
        })
        
        with st.chat_message("assistant", avatar="🤖"):
            st.write(ai_response)
            
            if relevant_docs:
                with st.expander("📚 Sources Used"):
                    for i, doc in enumerate(relevant_docs, 1):
                        file_type = doc.metadata.get('file_type', 'text')
                        icon = "🖼️" if file_type == 'image' else "📄"
                        st.markdown(f"{icon} **{doc.metadata.get('original_file')}**")
                        st.caption(doc.page_content[:200] + "...")
else:
    st.info(f"👆 **Add files to the `{DATA_FOLDER_PATH}` folder and click 'Reload Data Folder'**")
    st.markdown("""
    ### How to use:
    1. Create a `data/` folder in your project directory
    2. Add PDFs and images (JPG, PNG, JPEG) to the folder
    3. The app will automatically process all files
    4. Ask questions like "Give me LINCE's file details" or "What documents do we have?"
    """)

# Footer
st.markdown("---")
st.caption("🚀 Powered by DeepSeek R1 & LLaVA Vision | ChromaDB Storage | Auto Data Folder Processing")