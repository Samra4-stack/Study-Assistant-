import os
import google.generativeai as genai
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List

genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    system_instruction="""You are an expert Study Assistant AI. Your job is to help students learn effectively.

You can:
- Explain any topic clearly and simply
- Create quizzes and practice questions
- Summarize long texts or chapters
- Make study plans and schedules
- Help with essays, math, science, history, languages, and more
- Give tips for memorization and exam preparation

Always be encouraging, patient, and clear. Use examples to explain difficult concepts.
If asked to quiz the student, give one question at a time and wait for their answer before giving the next.
Format your responses with clear headings and bullet points when helpful."""
)

app = FastAPI()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("app/index.html", "r") as f:
        return f.read()

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        history = []
        for msg in request.messages[:-1]:
            history.append({
                "role": "user" if msg.role == "user" else "model",
                "parts": [msg.content]
            })
        chat_session = model.start_chat(history=history)
        last_message = request.messages[-1].content
        response = chat_session.send_message(last_message)
        return {"response": response.text}
    except Exception as e:
        return {"response": f"Error: {str(e)}"}

@app.get("/health")
async def health():
    return {"status": "ok"}
