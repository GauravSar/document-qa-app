from pydantic import BaseModel

class AskRequest(BaseModel):
    document_id: str
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: list[int]

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    total_chunks: int