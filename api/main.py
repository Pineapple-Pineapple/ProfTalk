from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.query import router

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router, prefix="/api")
