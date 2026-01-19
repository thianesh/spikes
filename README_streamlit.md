# MedGemma Medical Imaging Assistant - Streamlit Chat App

A Streamlit-based chat interface for analyzing medical images using Google's MedGemma-1.5-4b-it model.

## Features

- 🖼️ **Multiple Image Upload**: Upload multiple CT scans or medical images (PNG, JPG, JPEG, DCM)
- 💬 **Chat Interface**: Interactive chat to ask questions about your uploaded images
- 🤖 **AI-Powered Analysis**: Uses MedGemma model for medical image analysis
- 📊 **Image Thumbnails**: View all uploaded images in the sidebar
- 🎨 **Modern UI**: Clean, dark-themed interface with professional styling

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set your Hugging Face token (optional if using default):
```bash
export HUGGING_FACE_TOKEN="your_token_here"
```

## Usage

Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

## How to Use

1. **Upload Images**: Use the sidebar to upload one or more medical images
2. **View Thumbnails**: Check the uploaded images in the sidebar
3. **Ask Questions**: Type your question in the chat input at the bottom
4. **Get Analysis**: The AI will analyze your images and provide observations

## Example Queries

- "Describe these CT scans and the changes between slices."
- "What do you observe in these medical images?"
- "Summarize the visible findings in these scans."

## Important Notes

⚠️ **Medical Disclaimer**: This is an AI assistant for medical imaging analysis. It provides observations only, not diagnoses. Always consult with qualified healthcare professionals for medical decisions.

## Model Information

- **Model**: google/medgemma-1.5-4b-it
- **Purpose**: Medical imaging assistant that provides descriptive observations
- **Limitations**: Does not provide diagnoses, only neutral clinical observations
