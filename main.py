"""
LiveKit Voice Agent with FastAPI.
- Speech-to-Text: Deepgram
- Text-to-Speech: Google Chirp (via livekit-plugins-google)
- Transcripts persisted to MongoDB
"""
import asyncio
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from livekit import api, rtc
from livekit.agents import JobContext, WorkerOptions, cli
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import google, silero
from livekit.plugins.deepgram import STT
from pymongo import MongoClient

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("main")

load_dotenv()
os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "accounts_key.json"))

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
# Outbound SIP trunk (create via LiveKit CLI or setup_trunk.py; get ID with 'python setup_trunk.py --list')
OUTBOUND_TRUNK_ID = os.getenv("OUTBOUND_TRUNK_ID", "").strip() or None
SIP_DOMAIN = os.getenv("VOBIZ_SIP_DOMAIN")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")
if not LIVEKIT_URL:
    raise RuntimeError("LIVEKIT_URL must be set (e.g. wss://your-project.livekit.cloud). Add it to .env or .env.local.")
if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY must be set as an environment variable.")

# ---------------- MongoDB & config (from utils) ----------------
from utils import (
    MONGO_URI,
    MONGO_DB,
    MONGO_COLLECTION,
    load_config,
    save_config,
    CONFIG_PATH,
    DEFAULT_CONFIG,
    SYSTEM_PROMPT,
    SYSTEM_GUARDRAILS,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: Optional[datetime] = None) -> str:
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def _hms(total_seconds: int) -> str:
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _build_transcript_from_history(session: AgentSession["UserData"]) -> List[Dict[str, Any]]:
    hist = session.history.to_dict()
    items = hist.get("items", [])
    transcript = []
    turn = 1
    for it in items:
        role = it.get("role")
        content = it.get("content")
        if role in ("user", "assistant") and content:
            transcript.append({
                "id": it.get("id"),
                "role": role,
                "text": content,
                "turn": turn,
            })
            turn += 1
    return transcript


def save_session_to_mongo(
    session: AgentSession["UserData"], room_name: str, batch_id: Optional[str] = None
) -> Optional[str]:
    try:
        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            db = client[MONGO_DB]
            collection = db[MONGO_COLLECTION]
            started_dt = session.userdata.started_at_dt or _utcnow()
            ended_dt = _utcnow()
            duration_seconds = int((ended_dt - started_dt).total_seconds())
            doc = {
                "session_id": str(uuid.uuid4()),
                "room": {"name": room_name},
                "agent_identity": os.getenv("AGENT_IDENTITY"),
                "language_preference": session.userdata.language_preference.value,
                "sip": {
                    "attributes": session.userdata.sip_attrs or {},
                    "status": (session.userdata.sip_attrs or {}).get("sip.callStatus"),
                    "phoneNumber": (session.userdata.sip_attrs or {}).get("sip.phoneNumber"),
                    "callID": (session.userdata.sip_attrs or {}).get("sip.callID"),
                    "trunkID": (session.userdata.sip_attrs or {}).get("sip.trunkID"),
                    "trunkPhoneNumber": (session.userdata.sip_attrs or {}).get("sip.trunkPhoneNumber"),
                    "ruleID": (session.userdata.sip_attrs or {}).get("sip.ruleID"),
                },
                "transcript": _build_transcript_from_history(session),
                "started_at": _utc_iso(started_dt),
                "ended_at": _utc_iso(ended_dt),
                "duration": {"seconds": duration_seconds, "hms": _hms(duration_seconds)},
            }
            if batch_id:
                doc["batch_id"] = batch_id
            res = collection.insert_one(doc)
            logger.info(f"[Mongo] Insert OK, _id={res.inserted_id}")
            return str(res.inserted_id)
    except Exception as e:
        logger.error(f"[Mongo] Failed to save session: {e}")
        return None


# ----------------- FastAPI app -----------------
app = FastAPI(title="LiveKit Voice Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Config: load_config, save_config, CONFIG_PATH, DEFAULT_CONFIG from utils ---
playground_sessions: Dict[str, Dict[str, Any]] = {}


def get_config_for_room(room_name: str) -> Dict[str, Any]:
    if room_name in playground_sessions:
        return playground_sessions[room_name]
    return load_config()


# --- API routes (see api.py) ---
from api import router as api_router
app.include_router(api_router)


# ----------------- Data models for agent -----------------
class Language(Enum):
    ENGLISH = "english"
    HINDI = "hindi"


@dataclass
class UserData:
    ctx: Optional[JobContext] = None
    user_name: Optional[str] = None
    language_preference: Language = Language.ENGLISH
    sip_attrs: Dict[str, str] = field(default_factory=dict)
    started_at: Optional[str] = None
    started_at_dt: Optional[datetime] = None
    greeted: bool = False


# ----------------- Acmevoice Agent (Google Chirp TTS) -----------------
class AcmevoiceAgent(Agent):
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            config = load_config()
        instructions = config.get("prompt", SYSTEM_PROMPT)
        guardrails = config.get("guardrails", SYSTEM_GUARDRAILS)
        if guardrails:
            instructions += f"\n\nGuardrails:\n{guardrails}"
        # Create a fresh STT instance per agent/call to avoid sharing
        # a closed aiohttp session across concurrent or sequential calls
        _stt = STT(model="nova-3", language="multi", api_key=DEEPGRAM_API_KEY)
        # Text-to-Speech: Google Chirp
        super().__init__(
            instructions=instructions,
            stt=_stt,
            llm=google.LLM(model="gemini-2.5-flash", temperature=config.get("temperature", 0.8)),
            tts=google.TTS(
                voice_name=config.get("voice", "hi-IN-Chirp3-HD-Despina"),
                language=config.get("language", "hi-IN"),
                speaking_rate=config.get("speed", 1.0),
            ),
            vad=silero.VAD.load(
                activation_threshold=0.4,
                min_silence_duration=0.2,
                min_speech_duration=0.03,
                prefix_padding_duration=0.3,
            ),
        )

    async def _set_language_directive(self, lang_pref: Language) -> None:
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.items = [i for i in chat_ctx.items if not (i.role == "system" and "respond in" in i.content)]
        if lang_pref == Language.HINDI:
            chat_ctx.add_message(role="system", content="You should now respond in Hindi.")
            self.tts.voice_name = "hi-IN-Chirp3-HD-Despina"
            self.tts.language = "hi-IN"
        else:
            chat_ctx.add_message(role="system", content="You should now respond in English.")
            self.tts.voice_name = "en-US-Chirp3-HD-Despina"
            self.tts.language = "en-US"
        await self.update_chat_ctx(chat_ctx)

    async def on_enter(self) -> None:
        if self.session.userdata.greeted:
            return
        chat_ctx = self.chat_ctx.copy()
        if not any(i.role == "system" for i in chat_ctx.items):
            chat_ctx.add_message(role="system", content=SYSTEM_PROMPT)
            await self.update_chat_ctx(chat_ctx)
        greet_default = "Hello! Welcome to acmefinance. I'm Acmevoice, your AI assistant. Would you like to continue in English or Hindi?"
        greet = load_config().get("greeting", greet_default)
        await self.session.say(greet)
        chat_ctx.add_message(role="assistant", content=greet)
        await self.update_chat_ctx(chat_ctx)
        self.session.userdata.greeted = True
        logger.info("Initial greeting sent")

    async def on_transcript(self, segment) -> None:
        ud = self.session.userdata
        lang_code = (segment.language or "").lower()
        transcript_text = (segment.text or "").strip()
        if lang_code.startswith("hi") and ud.language_preference != Language.HINDI:
            if any("\u0900" <= char <= "\u097F" for char in transcript_text):
                ud.language_preference = Language.HINDI
                await self._set_language_directive(Language.HINDI)
                await self.session.say("ठीक है, अब हम हिंदी में बात करेंगे।")
        elif lang_code.startswith("en") and ud.language_preference != Language.ENGLISH:
            ud.language_preference = Language.ENGLISH
            await self._set_language_directive(Language.ENGLISH)
            await self.session.say("Sure, I'll continue in English.")
        try:
            await super().on_transcript(segment)
        except asyncio.CancelledError:
            logger.warning("on_transcript cancelled")
            raise
        except Exception as e:
            logger.error(f"Error in on_transcript: {e}")
            raise


# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    session: Optional[AgentSession[UserData]] = None
    _room_name = ctx.room.name

    # Parse metadata from the dispatch script (single call or batch)
    phone_number = None
    batch_id = None
    try:
        if ctx.job.metadata:
            data = json.loads(ctx.job.metadata)
            phone_number = data.get("phone_number")
            batch_id = data.get("batch_id")
    except Exception:
        logger.warning("No valid JSON metadata found. This might be an inbound call.")

    if phone_number:
        logger.info(f"Outbound mode: phone_number from metadata = {phone_number}")
    else:
        logger.info("Inbound mode: no phone_number in job metadata, waiting for participant.")

    async def shutdown_hook(reason: str):
        logger.info(f"Shutdown hook: {reason}")
        if session is not None:
            try:
                inserted_id = save_session_to_mongo(session, _room_name, batch_id=batch_id)
                if inserted_id:
                    logger.info(f"Saved session to MongoDB, _id: {inserted_id}")
            except Exception as e:
                logger.error(f"Failed to save session to MongoDB: {e}")

    try:
        await ctx.connect()
        config = get_config_for_room(ctx.room.name)
        session = AgentSession[UserData](userdata=UserData(ctx=ctx))
        session.userdata.started_at_dt = _utcnow()
        session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

        @ctx.room.on("participant_attributes_changed")
        def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs.update(changed_attributes or {})

        @ctx.room.on("disconnected")
        def on_room_disconnected(reason: str):
            logger.info(f"Room disconnected: {reason}")

        ctx.add_shutdown_callback(shutdown_hook)

        if phone_number:
            # Outbound path (mirror agent.py): agent joins first, then we dial out via SIP trunk
            if not OUTBOUND_TRUNK_ID:
                logger.error(
                    "OUTBOUND_TRUNK_ID is not set. Set it in .env and run "
                    "'python setup_trunk.py' to configure the SIP trunk."
                )
                ctx.shutdown()
                return

            logger.info(f"Initiating outbound SIP call to {phone_number} (trunk={OUTBOUND_TRUNK_ID})...")
            await session.start(agent=AcmevoiceAgent(config=config), room=ctx.room)
            logger.info("Session started (outbound); dialing...")
            try:
                # Pass raw phone number — the SIP trunk already has the domain configured
                await ctx.api.sip.create_sip_participant(
                    api.CreateSIPParticipantRequest(
                        room_name=ctx.room.name,
                        sip_trunk_id=OUTBOUND_TRUNK_ID,
                        sip_call_to=phone_number,
                        participant_identity=f"sip_{phone_number}",
                        wait_until_answered=True,
                    )
                )
                # SIP participant has joined; capture attributes for MongoDB
                for p in ctx.room.remote_participants.values():
                    if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                        session.userdata.sip_attrs = dict(p.attributes or {})
                        logger.info(f"[SIP:outbound] {session.userdata.sip_attrs}")
                        break
                logger.info("Outbound call answered; agent is now in conversation.")
            except Exception as e:
                logger.error(
                    "Failed to place outbound call: %s. "
                    "If you see 'max auth retry': run 'python setup_trunk.py' "
                    "with correct VOBIZ_* in .env, then retry.",
                    e,
                )
                ctx.shutdown()
        else:
            # Inbound path: wait for a participant (e.g. SIP or browser), then start session
            participant = await ctx.wait_for_participant()
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs = dict(participant.attributes or {})
                logger.info(f"[SIP:init] {session.userdata.sip_attrs}")
            else:
                logger.info(f"[SIP:init] First participant is not SIP (kind={participant.kind})")
            await session.start(agent=AcmevoiceAgent(config=config), room=ctx.room)
            logger.info("Session started")
    except asyncio.CancelledError:
        logger.warning("Entrypoint cancelled")
        raise
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}")
        raise
    finally:
        await shutdown_hook("entrypoint finally block")


def run_fastapi():
    import uvicorn
    host = os.getenv("FASTAPI_HOST", "0.0.0.0")
    port = int(os.getenv("FASTAPI_PORT", "5065"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    threading.Thread(target=run_fastapi, daemon=True).start()
    room_name = os.getenv("ROOM_NAME", "vobiz-outbound-room")
    os.environ.setdefault("AGENT_IDENTITY", f"vobiz-outbound-{uuid.uuid4().hex[:8]}")
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, agent_name="outbound-caller"))
