# Extras: /model_info, /labels, /redact for iiiorg/piiranha-v1-detect-personal-information
# Model card: 17 labels, 6 languages, context length 256, license cc-by-nc-nd-4.0. :contentReference[oaicite:1]{index=1}
import os, random
from typing import List, Optional
import numpy as np, torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

MODEL_ID="iiiorg/piiranha-v1-detect-personal-information"
DEVICE=0 if torch.cuda.is_available() else -1

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
nlp = pipeline("token-classification", model=model, tokenizer=tokenizer,
               aggregation_strategy="simple", device=DEVICE)

LABELS = [
 "ACCOUNTNUM","BUILDINGNUM","CITY","CREDITCARDNUMBER","DATEOFBIRTH","DRIVERLICENSENUM",
 "EMAIL","GIVENNAME","SURNAME","IDCARDNUM","PASSWORD","SOCIALNUM","STREET","TAXNUM",
 "TELEPHONENUM","USERNAME","ZIPCODE"
]  # from card. :contentReference[oaicite:2]{index=2}

app = FastAPI(title="Piiranha-v1 PII API", version="1.1")

class PredictIn(BaseModel):
    text: Optional[str]=None
    texts: Optional[List[str]]=None
    max_length: int=256
    stride: int=32
    score_threshold: float=0.0

class Span(BaseModel):
    start:int; end:int; label:str; score:float; text:str

class PredictOut(BaseModel):
    items: List[List[Span]]

@app.get("/health") 
def health(): 
    return {"status":"ok","device":"cuda" if DEVICE>=0 else "cpu"}

@app.get("/labels") 
def labels(): 
    return {"labels": LABELS}

@app.get("/model_info")
def model_info():
    return {
        "model_id": MODEL_ID,
        "base_model": "microsoft/mdeberta-v3-base",
        "context_length_tokens": 256,
        "languages": ["en","es","fr","de","it","nl"],
        "license": "cc-by-nc-nd-4.0",
    }  # facts from card. :contentReference[oaicite:3]{index=3}

def _chunk(text: str, max_len: int, stride: int):
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) <= max_len: return [(text, 0)]
    chunks=[]; start=0
    while start < len(ids):
        end=min(start+max_len, len(ids))
        c0, c1 = offsets[start][0], offsets[end-1][1]
        chunks.append((text[c0:c1], c0))
        if end==len(ids): break
        start = max(0, end - stride)
    return chunks

def _predict_one(text:str, max_length:int, stride:int, thr:float)->List[Span]:
    spans=[]
    for chunk, base in _chunk(text, max_length, stride):
        for p in nlp(chunk):
            if p["score"] < thr: continue
            spans.append(Span(
                start=p["start"]+base, end=p["end"]+base,
                label=p["entity_group"], score=float(p["score"]),
                text=text[p["start"]+base:p["end"]+base]
            ))
    # dedup by (start,end,label) keeping max score
    best={}
    for s in spans: best[(s.start,s.end,s.label)] = max(best.get((s.start,s.end,s.label),0.0), s.score)
    merged=[Span(start=a,end=b,label=c,score=best[(a,b,c)], text=text[a:b]) for (a,b,c) in best.keys()]
    merged.sort(key=lambda x:(x.start,-x.score))
    return merged

@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn):
    texts = payload.texts if payload.texts else ([payload.text] if payload.text else [])
    return {"items":[_predict_one(t, payload.max_length, payload.stride, payload.score_threshold) for t in texts]}

class RedactIn(BaseModel):
    text: str
    placeholder: str = "[PII:{label}]"
    score_threshold: float = 0.0

@app.post("/redact")
def redact(payload: RedactIn):
    spans = _predict_one(payload.text, 256, 32, payload.score_threshold)
    # apply left-to-right replacement without breaking indices
    out=[]; i=0
    for s in spans:
        if s.start < i: continue
        out.append(payload.text[i:s.start])
        out.append(payload.placeholder.format(label=s.label))
        i=s.end
    out.append(payload.text[i:])
    return {"redacted": "".join(out), "spans": [s.dict() for s in spans]}
