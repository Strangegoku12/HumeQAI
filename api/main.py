
from backend.services import chat_service
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


app = FastAPI(
    title="HumaQ AI API",
    description="HR Policy RAG Chatbot API",
    version="1.0.0"
)


# Request model
class ChatRequest(BaseModel):
    question: str


@app.post("/chat")
def chat(details: ChatRequest):

    try:
        answer = chat_service.chat(details.question)

        return {
            "question": details.question,
            "answer": answer
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while processing your question."
        )


@app.get("/")
def home():
    return {
        "message": "Welcome to HumaQ AI API"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }
