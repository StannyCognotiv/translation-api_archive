# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import os, re
# from dotenv import load_dotenv
# load_dotenv() # for locl testing omly

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
app = FastAPI()

class TranslationRequest(BaseModel):
    input_language: str | None = None  
    output_language: str               
    text: str

def _normalize_code(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip().lower()
    if raw.startswith("und"):
        return "und"
    code = re.sub(r"[^a-z]", "", raw)
    return code[:2] if len(code) >= 2 else None

def ai_normalize_target(lang_str: str, model: str = "gpt-4o-mini") -> str | None:
    prompt = (
        "Map the following target language string to an ISO 639-1 two-letter code. "
        "Return ONLY the code (lowercase). If unclear, return 'und'.\n\n"
        f"Target: {lang_str}"
    )
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role":"user","content":prompt}]
        )
        return _normalize_code(r.choices[0].message.content)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Language normalization failed: {e}")

def ai_detect_source(text: str, model: str = "gpt-4o-mini") -> str | None: # only be used if input lang is left empty
    prompt = (
        "Detect the primary language of the text. "
        "Return ONLY the ISO 639-1 two-letter code (lowercase), or 'und' if unsure.\n\n"
        f"Text:\n{text}"
    )
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role":"user","content":prompt}]
        )
        return _normalize_code(r.choices[0].message.content)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Language detection failed: {e}")

@app.post("/translate")
def translate_text(req: TranslationRequest):
    target_code = ai_normalize_target(req.output_language)
    if target_code in (None, "und"):
        raise HTTPException(status_code=400, detail=f"Unrecognized/invalid target language: {req.output_language}")

    if req.input_language:
        src_code = _normalize_code(req.input_language)
        if src_code in (None, "und"):
            src_code = ai_detect_source(req.text)
    else:
        src_code = ai_detect_source(req.text)

    if src_code is None:
        raise HTTPException(status_code=502, detail="Language detection failed.")

    if src_code != "und" and src_code == target_code:
        raise HTTPException(status_code=500, detail="Text is already in the targeted language.")

    prompt = (
    f"You are a translation engine. Your only task is to translate the given text "
    f"to {target_code}. If the text is already in {target_code}, return it exactly "
    "as provided. If the text is a URL or contains no translatable words, return it unchanged. "
    "Do not explain, interpret the text or add any addtional words. Output only the result.\n\n"
    f"Text: {req.text}"
    )

    try:
        r = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role":"user","content":prompt}]
        )
        translated = r.choices[0].message.content.strip()
        return {
            "translated_text": translated,
            "input_language": src_code,
            "target_language": target_code,
            "note": "Source language undetermined; used target only."
                    if src_code == "und" else None
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---- Lambda adapter ----
from mangum import Mangum
handler = Mangum(app, lifespan="off")
