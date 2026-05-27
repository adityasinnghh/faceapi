from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FastAPI()

face_model = FaceAnalysis()
face_model.prepare(ctx_id=0)

stored_embedding = None


def get_embedding(img):
    faces = face_model.get(img)

    if len(faces) == 0:
        return None

    return faces[0].embedding


@app.post("/register")
async def register(image: UploadFile = File(...)):
    global stored_embedding

    content = await image.read()

    nparr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    emb = get_embedding(img)

    if emb is None:
        return {"error":"No face found"}

    stored_embedding = emb

    return {"status":"Face saved"}


@app.post("/verify")
async def verify(image: UploadFile = File(...)):
    global stored_embedding

    content = await image.read()

    nparr = np.frombuffer(content,np.uint8)
    img = cv2.imdecode(nparr,cv2.IMREAD_COLOR)

    emb = get_embedding(img)

    if emb is None:
        return {"match":False}

    similarity = np.dot(
        stored_embedding,
        emb
    ) / (
        np.linalg.norm(stored_embedding)
        *
        np.linalg.norm(emb)
    )

    match = similarity > 0.5

    return {
        "match": match,
        "confidence": float(similarity)
    }