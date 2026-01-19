import streamlit as st
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
from huggingface_hub import login
import os

# Page configuration
st.set_page_config(
    page_title="MedGemma Medical Imaging Assistant",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stChatMessage {
        background-color: #1e2330;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    .upload-section {
        background-color: #1e2330;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("🏥 MedGemma Medical Imaging Assistant")
st.markdown("*AI-powered medical image analysis assistant*")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'uploaded_images' not in st.session_state:
    st.session_state.uploaded_images = []


@st.cache_resource
def load_model():
    """Load the MedGemma model and processor - cached to load only once"""
    try:
        # Login to Hugging Face
        hf_token = os.getenv("HUGGING_FACE_TOKEN", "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")
        login(token=hf_token)
        
        model_id = "google/medgemma-1.5-4b-it"
        
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_id)
        
        return model, processor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None


def process_images_and_query(images, query, model, processor):
    """Process uploaded images with the query"""
    if model is None or processor is None:
        st.error("Model not loaded. Please check the error messages above.")
        return None
    
    try:
        # Convert uploaded files to PIL Images if needed
        image_list = []
        for img in images:
            if isinstance(img, Image.Image):
                image_list.append(img.convert("RGB"))
            else:
                image_list.append(Image.open(img).convert("RGB"))
        
        # Build the content list for the model
        user_content = [
            {"type": "image", "image": img} for img in image_list
        ]
        
        # Add the text query
        user_content.append(
            {"type": "text", "text": query}
        )
        
        # Create messages with system prompt
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text", 
                        "text": (
                            "You are a medical imaging assistant. "
                            "You provide descriptive observations only. "
                            "You do not provide diagnoses. "
                            "You summarize visible findings in neutral clinical language."
                        )
                    }
                ],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]
        
        # Process inputs
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)
        
        input_len = inputs["input_ids"].shape[-1]
        
        # Generate response
        with torch.inference_mode():
            generation = model.generate(
                **inputs, max_new_tokens=2000, do_sample=False
            )
            generation = generation[0][input_len:]
        
        decoded = processor.decode(generation, skip_special_tokens=True)
        return decoded
    
    except Exception as e:
        st.error(f"Error processing images: {str(e)}")
        return None


# Sidebar for image upload
with st.sidebar:
    st.header("📤 Upload Medical Images")
    
    uploaded_files = st.file_uploader(
        "Upload CT scans or medical images",
        type=['png', 'jpg', 'jpeg', 'dcm'],
        accept_multiple_files=True,
        help="Upload one or more medical images for analysis"
    )
    
    if uploaded_files:
        st.session_state.uploaded_images = uploaded_files
        st.success(f"✅ {len(uploaded_files)} image(s) uploaded")
        
        # Display thumbnails
        st.subheader("Uploaded Images")
        cols = st.columns(3)
        for idx, file in enumerate(uploaded_files):
            with cols[idx % 3]:
                image = Image.open(file)
                st.image(image, caption=f"Image {idx+1}", use_container_width=True)
    
    if st.button("🗑️ Clear Images"):
        st.session_state.uploaded_images = []
        st.rerun()
    
    st.divider()
    
    # Model status
    st.subheader("🤖 Model Status")
    st.info("Model loads automatically on first message")

# Main chat interface
st.header("💬 Chat Interface")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "images" in message and message["images"]:
            cols = st.columns(min(len(message["images"]), 4))
            for idx, img in enumerate(message["images"]):
                with cols[idx % 4]:
                    st.image(img, use_container_width=True)

# Chat input
if prompt := st.chat_input("Ask about the uploaded medical images..."):
    # Check if images are uploaded
    if not st.session_state.uploaded_images:
        st.warning("⚠️ Please upload at least one image before asking questions.")
        st.stop()
    
    # Load model once (cached by Streamlit)
    with st.spinner("Loading MedGemma model... This may take a few minutes on first use."):
        model, processor = load_model()
    
    if model is None or processor is None:
        st.error("Failed to load model. Please check the error messages above.")
        st.stop()
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
        # Display images with user message
        cols = st.columns(min(len(st.session_state.uploaded_images), 4))
        for idx, file in enumerate(st.session_state.uploaded_images):
            with cols[idx % 4]:
                img = Image.open(file)
                st.image(img, use_container_width=True)
    
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "images": [Image.open(f) for f in st.session_state.uploaded_images]
    })
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing images..."):
            response = process_images_and_query(st.session_state.uploaded_images, prompt, model, processor)
        
        if response:
            st.markdown(response)
            # Add assistant message to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #888;'>
        <small>⚠️ This is an AI assistant for medical imaging analysis. It provides observations only, not diagnoses. 
        Always consult with qualified healthcare professionals for medical decisions.</small>
    </div>
    """, unsafe_allow_html=True)
