"""Loopback FastAPI service for the frozen inference engine."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, model_validator

from ..inference import PreferenceRankEngine, PredictionRequest
from ..inference.registry import ALIASES, REGISTRY, resolve
from .research import load_results, ROOT

MAX_BODY_BYTES=2*1024*1024
CLASSES=["A wins","B wins","Tie"]


class BodyLimit:
    """Bound actual received bytes, including requests without Content-Length."""
    def __init__(self, app):
        self.app=app

    async def __call__(self, scope, receive, send):
        if scope["type"]!="http" or scope["method"] not in ("POST","PUT","PATCH"):
            return await self.app(scope,receive,send)
        headers=dict(scope.get("headers",[]))
        try:
            size=int(headers.get(b"content-length",b"0"))
        except ValueError:
            return await JSONResponse({"detail":"Invalid Content-Length"},400)(scope,receive,send)
        if size>MAX_BODY_BYTES:
            return await JSONResponse({"detail":"HTTP request exceeds 2 MiB"},413)(scope,receive,send)
        body=bytearray()
        while True:
            message=await receive()
            if message["type"]=="http.disconnect":
                return
            body.extend(message.get("body",b""))
            if len(body)>MAX_BODY_BYTES:
                return await JSONResponse({"detail":"HTTP request exceeds 2 MiB"},413)(scope,receive,send)
            if not message.get("more_body",False):
                break
        delivered=False
        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered=True
            return {"type":"http.request","body":bytes(body),"more_body":False}
        await self.app(scope,replay,send)


class Comparison(BaseModel):
    model_config=ConfigDict(extra="forbid")
    prompt: StrictStr | list[StrictStr]
    response_a: StrictStr | list[StrictStr | None] | None
    response_b: StrictStr | list[StrictStr | None] | None
    calibrated: StrictBool=True
    include_pair: StrictBool=False

    @model_validator(mode="after")
    def validate_comparison(self):
        PredictionRequest(self.prompt,self.response_a,self.response_b).record()
        return self


class PredictRequest(Comparison):
    mode: StrictStr="lightweight"

    @model_validator(mode="after")
    def validate_mode(self):
        resolve(self.mode)
        return self


class CompareRequest(Comparison):
    modes: Annotated[list[StrictStr],Field(min_length=1,max_length=7)]=Field(default_factory=lambda:["lightweight","contextual"])

    @model_validator(mode="after")
    def validate_modes(self):
        names=[resolve(mode).name for mode in self.modes]
        if len(set(names))!=len(names):
            raise ValueError("Select distinct model configurations")
        return self


class PredictResponse(BaseModel):
    configuration:str
    class_order:list[str]=Field(default_factory=lambda:CLASSES.copy())
    probabilities:tuple[float,float,float]
    predicted_preference:str
    maximal_classes:tuple[str,...]
    maximum_probability:float
    predictive_entropy:float
    calibrated:bool
    temperature:float|None
    symmetric:bool
    raw_original_probabilities:tuple[float,float,float]|None
    raw_remapped_swapped_probabilities:tuple[float,float,float]|None
    raw_order_discrepancy:float|None
    final_order_discrepancy:float|None
    truncation:dict|None
    latency_ms:float
    device:str


class CompareResponse(BaseModel):
    results:list[PredictResponse]


def create_app(engine=None, root=None):
    root=Path(root) if root else ROOT
    lock=Lock()
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine=engine if engine is not None else PreferenceRankEngine(root,device="cpu")
        app.state.research=load_results(root)
        yield
    app=FastAPI(title="PreferenceRank",version="1.0.0",lifespan=lifespan)
    app.add_middleware(BodyLimit)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request:Request, exc:RequestValidationError):
        return JSONResponse({"detail":[{"location":list(item["loc"]),"message":item["msg"]}
                                       for item in exc.errors()]},422)

    def prediction(body,mode):
        try:
            with lock:
                result=app.state.engine.predict(body.prompt,body.response_a,body.response_b,mode,
                                                body.calibrated,body.include_pair)
            return result.to_dict()
        except (FileNotFoundError,RuntimeError,ImportError,ValueError,OSError):
            raise HTTPException(503,"Requested model or frozen artifact is unavailable. Check local setup.") from None
        except Exception:
            raise HTTPException(500,"Inference failed.") from None

    @app.get("/health")
    def health():
        return {"status":"ok","device":app.state.engine.device,
                "loaded_artifacts":sorted(app.state.engine.loading_seconds)}

    @app.get("/models")
    def models():
        return {"class_order":CLASSES,"default":"lightweight","max_turns":128,"max_characters":100000,
                "max_http_body_bytes":MAX_BODY_BYTES,"aliases":ALIASES,
                "configurations":[{"name":s.name,"family":s.family,"symmetric":s.symmetric,
                                   "supports_calibration":True,"max_tokens":512 if s.family=="transformer" else None}
                                  for s in REGISTRY.values()]}

    @app.post("/predict",response_model=PredictResponse)
    def predict(body:PredictRequest):
        return prediction(body,body.mode)

    @app.post("/compare",response_model=CompareResponse)
    def compare(body:CompareRequest):
        return {"results":[prediction(body,mode) for mode in body.modes]}

    @app.get("/research/results")
    def research():
        return app.state.research

    return app


app=create_app()
