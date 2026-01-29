# Translation API Service - app.py

## Overview

The main FastAPI application (`app.py`) provides a production-ready translation endpoint powered by GPT-4o. This is a lightweight API service that handles language detection, normalization, and accurate text translation.

## Key Features

- **Automatic Language Detection**: Detects source language using GPT-4o if not provided in the request
- **Language Normalization**: Converts language names/codes to ISO 639-1 format (e.g., "en", "vi")
- **GPT-4o Powered Translation**: Uses OpenAI's GPT-4o model for context-aware, accurate translations
- **Intelligent Edge Case Handling**: Properly handles URLs, non-translatable content, and already-translated text
- **AWS Lambda Ready**: Includes Mangum adapter for serverless AWS Lambda deployment
- **Robust Error Handling**: Comprehensive error handling for language detection failures, invalid inputs, and API issues

## API Endpoint

### POST /translate

Translates text to a target language with optional source language specification.

**Request Parameters:**
- `text` (string, required): The text to translate
- `output_language` (string, required): Target language (name or code, e.g., "Vietnamese", "vi")
- `input_language` (string, optional): Source language. If omitted, GPT-4o will auto-detect

**Request Example:**
```json
{
  "text": "Hello, how are you?",
  "output_language": "Vietnamese"
}
```

**Response Example:**
```json
{
  "translated_text": "Xin chào, bạn khỏe không?",
  "input_language": "en",
  "target_language": "vi",
  "note": null
}
```

## How It Works

1. **Normalize Target Language**: Converts the output language to ISO 639-1 code using GPT-4o
2. **Detect Source Language**: 
   - If `input_language` is provided, normalizes it
   - If not provided, uses GPT-4o to auto-detect from text content
3. **Language Validation**: Ensures source and target languages are different and valid
4. **Translation**: Uses GPT-4o with a precise prompt to translate text while preserving URLs and non-translatable content
5. **Response**: Returns translated text with language codes and optional detection notes

## Technical Details

- **Framework**: FastAPI
- **LLM Provider**: OpenAI (GPT-4o and GPT-4o-mini for language detection)
- **Language Normalization**: Regex-based with AI fallback for edge cases
- **Deployment**: Compatible with AWS Lambda via Mangum
- **Error Codes**:
  - `400`: Invalid target language
  - `500`: Translation or language detection failed
  - `502`: OpenAI API communication error

## Environment Variables

- `OPENAI_API_KEY`: Required. Your OpenAI API key for accessing GPT models

## Installation & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Set OpenAI API key
export OPENAI_API_KEY=your_key_here

# Run the server
python app.py

# Server runs on http://localhost:8000
# API docs available at http://localhost:8000/docs
```

## Dependencies

- `fastapi`: Web framework
- `pydantic`: Request/response validation
- `openai`: OpenAI API client
- `mangum`: AWS Lambda adapter

---

**Last Updated**: January 2026
