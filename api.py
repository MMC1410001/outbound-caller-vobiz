"""
FastAPI routes: token, config, single/multicall, recordings.
Mount this router in main.py.
"""
import json
import logging
import os
import random
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from livekit import api
from pydantic import BaseModel
from pymongo import MongoClient

from utils import (
    load_config,
    save_config,
    MONGO_URI,
    MONGO_DB,
    MONGO_COLLECTION,
)

logger = logging.getLogger("api")
router = APIRouter()

# ----------------- Environment -----------------
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
AGENT_NAME = "outbound-caller"


def _get_livekit_api() -> api.LiveKitAPI:
    if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        raise HTTPException(
            status_code=503,
            detail="LiveKit credentials (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET) not configured.",
        )
    return api.LiveKitAPI(url=LIVEKIT_URL, api_key=LIVEKIT_API_KEY, api_secret=LIVEKIT_API_SECRET)


# ----------------- Pydantic models -----------------
class TokenRequest(BaseModel):
    identity: Optional[str] = None
    name: Optional[str] = None
    room: Optional[str] = None


class TokenResponse(BaseModel):
    room: str
    token: str


class ConfigUpdate(BaseModel):
    voice: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = None
    prompt: Optional[str] = None
    temperature: Optional[float] = None
    guardrails: Optional[str] = None
    greeting: Optional[str] = None


class SingleCallRequest(BaseModel):
    phone_number: str


class SingleCallResponse(BaseModel):
    room_name: str
    dispatch_id: str
    message: str


class MultiCallRequest(BaseModel):
    phone_numbers: List[str]


class MultiCallResponse(BaseModel):
    batch_id: str
    total: int
    rooms: List[Dict[str, str]]  # [{ "phone_number": "+91...", "room_name": "...", "dispatch_id": "..." }]
    message: str


# ----------------- Token & Config (moved from main) -----------------
@router.get("/getToken", response_model=TokenResponse)
def get_token(
    identity: Optional[str] = None,
    name: Optional[str] = None,
    room: Optional[str] = None,
):
    if not (LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        raise HTTPException(status_code=503, detail="LiveKit API key/secret not configured.")
    identity = identity or f"user-{uuid.uuid4()}"
    name = name or "User"
    room_name = room or f"room-{uuid.uuid4().hex[:8]}"
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_name(name)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
    )
    jwt = token.to_jwt()
    return TokenResponse(room=room_name, token=jwt)


@router.get("/config")
def get_config_endpoint():
    return load_config()


@router.post("/config")
def update_config_endpoint(update: ConfigUpdate):
    current = load_config()
    payload = update.model_dump(exclude_none=True)
    for key, value in payload.items():
        current[key] = value
    save_config(current)
    return {"status": "updated", "new_config": current}


@router.get("/health")
def health():
    return {"status": "ok"}


# ----------------- Single call -----------------
@router.post("/calls/single", response_model=SingleCallResponse)
async def single_call(req: SingleCallRequest):
    """Dispatch a single outbound call to the given phone number."""
    phone_number = req.phone_number.strip()
    if not phone_number.startswith("+"):
        raise HTTPException(
            status_code=400,
            detail="Phone number must start with '+' and country code (e.g. +91...).",
        )
    lk_api = _get_livekit_api()
    room_name = f"call-{phone_number.replace('+', '')}-{random.randint(1000, 9999)}"
    metadata = json.dumps({"phone_number": phone_number})
    try:
        dispatch_request = api.CreateAgentDispatchRequest(
            agent_name=AGENT_NAME,
            room=room_name,
            metadata=metadata,
        )
        dispatch = await lk_api.agent_dispatch.create_dispatch(dispatch_request)
        await lk_api.aclose()
        return SingleCallResponse(
            room_name=room_name,
            dispatch_id=dispatch.id,
            message="Call dispatched; agent will join and dial the number.",
        )
    except Exception as e:
        logger.exception("Single call dispatch failed")
        try:
            await lk_api.aclose()
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=f"Dispatch failed: {str(e)}")


# ----------------- Multicall (batch) -----------------
@router.post("/calls/batch", response_model=MultiCallResponse)
async def multi_call(req: MultiCallRequest):
    """Dispatch multiple outbound calls in a batch. Each call gets the same batch_id for recordings."""
    phone_numbers = [p.strip() for p in req.phone_numbers if p and p.strip().startswith("+")]
    if not phone_numbers:
        raise HTTPException(
            status_code=400,
            detail="At least one phone number starting with '+' is required.",
        )
    batch_id = str(uuid.uuid4())
    lk_api = _get_livekit_api()
    rooms: List[Dict[str, str]] = []
    try:
        for phone_number in phone_numbers:
            room_name = f"call-{phone_number.replace('+', '')}-{random.randint(1000, 9999)}"
            metadata = json.dumps({
                "phone_number": phone_number,
                "batch_id": batch_id,
            })
            dispatch_request = api.CreateAgentDispatchRequest(
                agent_name=AGENT_NAME,
                room=room_name,
                metadata=metadata,
            )
            dispatch = await lk_api.agent_dispatch.create_dispatch(dispatch_request)
            rooms.append({
                "phone_number": phone_number,
                "room_name": room_name,
                "dispatch_id": dispatch.id,
            })
        await lk_api.aclose()
        return MultiCallResponse(
            batch_id=batch_id,
            total=len(rooms),
            rooms=rooms,
            message=f"Batch of {len(rooms)} call(s) dispatched.",
        )
    except Exception as e:
        logger.exception("Multicall dispatch failed")
        try:
            await lk_api.aclose()
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=f"Dispatch failed: {str(e)}")


# ----------------- Recordings (single API for list, batches, and get-by-id) -----------------
@router.get("/recordings")
def get_recordings(
    id: Optional[str] = Query(None, description="Get one recording by session_id or MongoDB _id"),
    view: Optional[str] = Query(None, description="'batches' = list batch summaries; omit for recording list"),
    call_type: Optional[str] = Query(None, description="Filter list: 'single' or 'batch'"),
    batch_id: Optional[str] = Query(None, description="Filter by batch_id (for batch calls)"),
    phone_number: Optional[str] = Query(None, description="Filter by phone number"),
    limit: int = Query(50, ge=1, le=500),
    skip: int = Query(0, ge=0),
):
    """
    Single recordings API:
    - **id** provided → return that one recording (by session_id or Mongo _id).
    - **view=batches** → return batch summaries (batch_id, call_count, latest_ended_at).
    - Otherwise → return paginated list of recordings (optional: call_type, batch_id, phone_number).
    """
    try:
        from bson import ObjectId
        from bson.errors import InvalidId

        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            collection = client[MONGO_DB][MONGO_COLLECTION]

            # 1) Get single recording by id
            if id is not None:
                doc = None
                try:
                    if len(id) == 24 and all(c in "0123456789abcdef" for c in id.lower()):
                        doc = collection.find_one({"_id": ObjectId(id)})
                except (InvalidId, TypeError):
                    pass
                if doc is None:
                    doc = collection.find_one({"session_id": id})
                if not doc:
                    raise HTTPException(status_code=404, detail="Recording not found.")
                doc["_id"] = str(doc["_id"])
                return doc

            # 2) List batches (multicall batch summaries)
            if view == "batches":
                pipeline = [
                    {"$match": {"batch_id": {"$exists": True, "$nin": [None, ""]}}},
                    {"$group": {"_id": "$batch_id", "count": {"$sum": 1}, "latest": {"$max": "$ended_at"}}},
                    {"$sort": {"latest": -1}},
                    {"$skip": skip},
                    {"$limit": min(limit, 200)},
                ]
                batches = list(collection.aggregate(pipeline))
                return {
                    "batches": [
                        {"batch_id": b["_id"], "call_count": b["count"], "latest_ended_at": b["latest"]}
                        for b in batches
                    ],
                    "skip": skip,
                    "limit": min(limit, 200),
                }

            # 3) List recordings (paginated, with filters)
            query: Dict[str, Any] = {}
            if batch_id:
                query["batch_id"] = batch_id
            elif call_type == "single":
                query["$or"] = [{"batch_id": {"$exists": False}}, {"batch_id": {"$in": [None, ""]}}]
            elif call_type == "batch":
                query["batch_id"] = {"$exists": True, "$nin": [None, ""]}
            if phone_number:
                query["sip.phoneNumber"] = phone_number
            cursor = collection.find(query).sort("ended_at", -1).skip(skip).limit(limit)
            items = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                items.append(doc)
            total = collection.count_documents(query)
            return {
                "total": total,
                "skip": skip,
                "limit": limit,
                "recordings": items,
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Recordings API failed")
        raise HTTPException(status_code=503, detail=f"Database error: {str(e)}")
