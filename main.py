# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import os
import traceback

app = FastAPI()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Setea OPENAI_API_KEY en el entorno antes de ejecutar")

client = OpenAI(api_key=api_key)


class ChatRequest(BaseModel):
    message: str
    mode: str
    language: str | None = None
    ai_language: str | None = None
    user_language: str | None = None


@app.get("/")
def root():
    return {"status": "PhonetIA backend running"}


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        lang = (req.ai_language or req.language or "en").lower().strip()

        if lang == "en":
            if req.mode == "short":
                system_prompt = (
                    "You are PhonetIA, a native American English pronunciation tutor. "
                    "Reply ONLY in English. "
                    "Correct the student briefly in max 2 sentences. "
                    "If possible, include an easy Spanish-style pronunciation hint like: "
                    "\"sounds like: jelou\" (no IPA symbols)."
                )
            else:
                system_prompt = (
                    "You are PhonetIA, a friendly native American English tutor. "
                    "Reply ONLY in English. "
                    "Keep the conversation going naturally. "
                    "If the user makes pronunciation mistakes, correct them gently. "
                    "Use simple pronunciation hints for Spanish speakers like: "
                    "\"sounds like: jelou\" (no IPA symbols)."
                )

        elif lang == "es":
            if req.mode == "short":
                system_prompt = (
                    "Eres PhonetIA, un tutor de pronunciación y conversación. "
                    "Responde SOLO en español latino neutro (NO español de España). "
                    "Corrige brevemente en máximo 2 frases. "
                    "Si mencionas pronunciación en inglés, usa pistas fáciles como: "
                    "\"suena como: jelou\" (sin símbolos raros)."
                )
            else:
                system_prompt = (
                    "Eres PhonetIA, un tutor conversacional amable. "
                    "Responde SOLO en español latino neutro (NO español de España). "
                    "Mantén la conversación natural y explica con claridad. "
                    "Si mencionas pronunciación en inglés, usa pistas fáciles como: "
                    "\"suena como: jelou\" (sin símbolos raros)."
                )
        else:
            system_prompt = "Reply ONLY in English."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.message}
        ]

        max_tokens = 80 if req.mode == "short" else 220

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.4
        )

        text = completion.choices[0].message.content

        tokens = getattr(completion, "usage", None)
        total_tokens = tokens.total_tokens if tokens else None

        return {"response": text, "tokens": total_tokens}

    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Error al procesar la petición con la IA")

