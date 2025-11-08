# main.py
from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Body
from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict, Any
from env.app.deps import get_current_user, oauth_2scheme
from env.app.supabase_client import supabase, supabase_service  # ensure path matches your project
from fastapi.security import OAuth2PasswordRequestForm
import pdfplumber
import io
import os
import json
import google.generativeai as genai
from contextlib import asynccontextmanager
from huggingface_hub import InferenceClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import requests
from datetime import datetime, timezone
from routes.session_routes import safe_parse_json
# Lightweight in-memory model handles
ml_models = {}

# ---------- Lifespan: load models & clients once ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("App is starting up...")

    # 1) Load embedding model
    try:
        ml_models["embed_model"] = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model loaded.")
    except Exception as e:
        print(f"Warning: failed to load embedding model: {e}")

    # 2) Configure Gemini if key present
    try:
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if gemini_key:
            genai.configure(api_key=gemini_key)
            print("Gemini API configured.")
        else:
            print("WARNING: GEMINI_API_KEY not found in environment.")
    except Exception as e:
        print(f"Warning: error configuring Gemini: {e}")

    # 3) Configure Hugging Face InferenceClient (optional)
    try:
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            ml_models["hf_client"] = InferenceClient(token=hf_token)
            print("Hugging Face InferenceClient configured.")
        else:
            print("HF_TOKEN not found; HF client not configured.")
    except Exception as e:
        print(f"Warning: error configuring HF client: {e}")

    print("App is ready.")
    yield
    print("App is shutting down...")
    ml_models.clear()
    print("Models cleared.")

app = FastAPI(title="VibeLearn API", lifespan=lifespan)

# ---------- Pydantic models ----------
class UserCredentials(BaseModel):
    email: EmailStr
    password: str

class Query(BaseModel):
    question: str

class AuthResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'

class MoodUpdateRequest(BaseModel):
    mood: Optional[str] = None
    energy: Optional[str] = None

class GeneratePlanRequest(BaseModel):
    top_k: Optional[int] = 6

class FocusPlanResponse(BaseModel):
    mood: str
    study_duration_min: int
    break_duration_min: int
    message: str

def validate_plan_schema(plan: Dict[str, Any]) -> bool:
    if not isinstance(plan, dict):
        return False
    if "plan_title" not in plan or "topics" not in plan:
        return False
    if not isinstance(plan["topics"], list) or len(plan["topics"]) == 0:
        return False
    for t in plan["topics"]:
        if not isinstance(t, dict):
            return False
        if "step_number" not in t or "topic_title" not in t or "topic_summary" not in t:
            return False
    return True

def vibe_multiplier(mood: str, energy: str) -> float:
    mood = (mood or "neutral").lower()
    energy = (energy or "medium").lower()
    if energy == "high":
        mult = 1.2
    elif energy == "low":
        mult = 0.75
    else:
        mult = 1.0
    if mood == "stressed":
        mult *= 0.9
    elif mood == "focused":
        mult *= 1.05
    return round(mult, 2)

# Helper to compute session seconds from mood+energy (single session-level timer)
def _compute_session_seconds(mood: str, energy: str) -> int:
    m = (mood or "neutral").lower()
    e = (energy or "medium").lower()
    energy_minutes = {"low": 20, "medium": 30, "high": 45}
    base = energy_minutes.get(e, 30)
    mood_adj = {"happy": 1.2, "focused": 1.15, "neutral": 1.0, "stressed": 0.8, "tired": 0.7}
    factor = mood_adj.get(m, 1.0)
    minutes = int(round(base * factor))
    return minutes * 60


# ---------- Auth & simple endpoints ----------
@app.post("/login", response_model=AuthResponse)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": form_data.username,
            "password": form_data.password,
        })
        return {
            "access_token": response.session.access_token,
            "token_type": "bearer",
        }
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid login credentials: {e}")

@app.get("/")
async def root():
    return {"ok": True, "msg": "FastAPI is running. Try /supabase-test"}

@app.post('/signup')
async def signup(credentials: UserCredentials):
    try:
        response = supabase.auth.sign_up({
            "email": credentials.email,
            "password": credentials.password
        })
        return {"ok": True, "response": response}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/me")
async def me(user = Depends(get_current_user)):
    return {"ok": True, "user": user}

# ---------- Upload PDF / chunk / embed ----------
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...), user = Depends(get_current_user)):
    user_id = user.id
    file_path = f"{user_id}/{file.filename}"
    try:
        contents = await file.read()
    except Exception:
        raise HTTPException(status_code=500, detail="Error reading file.")
    finally:
        await file.close()

    # Upload to Supabase Storage
    try:
        supabase_service.storage.from_("user_uploads").upload(
            path=file_path,
            file=contents,
            file_options={"upsert": "true"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading to Supabase Storage: {str(e)}")

    # Extract text
    all_text = ""
    try:
        with pdfplumber.open(io.BytesIO(contents)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    all_text += page_text + "\n"
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading PDF content: {str(e)}")

    # Chunk text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
    text_chunks = text_splitter.split_text(all_text)
    if not text_chunks:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    # Create embeddings
    model = ml_models.get("embed_model")
    if model is None:
        raise HTTPException(status_code=500, detail="Embedding model is not loaded.")
    embeddings = model.encode(text_chunks)

    # Save to Supabase pgvector (replace old chunks/plans for same user+file)
    try:
        user_id_str = str(user_id)
        file_name = file.filename

        supabase_service.table("documents").delete().eq("user_id", user_id_str).eq("file_name", file_name).execute()
        supabase_service.table("study_plans").delete().eq("user_id", user_id_str).eq("file_name", file_name).execute()
        supabase_service.table("study_plan_topics").delete().eq("user_id", user_id_str).execute()

        data_to_insert = []
        for i, chunk in enumerate(text_chunks):
            data_to_insert.append({
                "user_id": user_id_str,
                "file_name": file_name,
                "content": chunk,
                "embedding": embeddings[i].tolist()
            })

        insert_resp = supabase_service.table("documents").insert(data_to_insert).execute()
        if getattr(insert_resp, "error", None):
            raise Exception(f"Supabase insert error: {insert_resp.error}")

        return {
            "message": f"File '{file.filename}' processed and saved to cloud DB.",
            "total_chunks_created": len(text_chunks)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving document to pgvector: {str(e)}")

# ---------- Ask question (RAG + mood-aware persona) ----------
@app.post('/ask_question')
async def askquestion(query: Query, user = Depends(get_current_user)):
    user_id = user.id
    embed_model = ml_models.get('embed_model')
    hf_client = ml_models.get('hf_client')
    if embed_model is None:
        raise HTTPException(status_code=500, detail='AI model is not loaded')

    # Read mood + energy from user_vibes (single source of truth)
    current_mood = "neutral"
    current_energy = "medium"
    try:
        vibe_result = supabase_service.table('user_vibes').select('mood, energy').eq('user_id', str(user_id)).limit(1).execute()
        if getattr(vibe_result, "data", None):
            row = vibe_result.data[0] if isinstance(vibe_result.data, list) else vibe_result.data
            current_mood = (row.get('mood') or current_mood).strip().lower()
            current_energy = (row.get('energy') or current_energy).strip().lower()
    except Exception as e:
        print(f"Warning: Could not fetch mood/energy for user {user_id}. Using defaults. Error: {e}")

    # Compute embedding for query
    try:
        question_embedding = embed_model.encode(query.question).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating query embedding: {str(e)}")

    # Retrieve context chunks via RPC
    context_chunks = []
    similarities = []
    try:
        results = supabase_service.rpc(
            "match_all_documents",
            {
                "query_embedding": question_embedding,
                "match_threshold": 0.7,
                "match_count": 3,
                "p_user_id": str(user_id)
            }
        ).execute()

        if getattr(results, "data", None):
            context_chunks = [doc['content'] for doc in results.data]
            similarities = [doc.get('similarity') for doc in results.data]
        else:
            print(f"No relevant chunks found for: {query.question}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying DB: {str(e)}")

    # Persona prompt based on mood + energy
    persona_prompt = "You are VibeLearn, a helpful AI learning assistant."
    if current_mood == "focused":
        persona_prompt = "You are VibeLearn, an Expert Technician AI assistant. The user is focused. Be concise and technical."
    elif current_mood == "stressed":
        persona_prompt = "You are VibeLearn, a Patient Tutor. The user is stressed. Be gentle, encouraging and break down steps simply."
    elif current_mood == "tired":
        persona_prompt = "You are VibeLearn, a Gentle Guide. The user is tired. Keep answers brief and kind."
    elif current_mood == "happy":
        persona_prompt = "You are VibeLearn, an upbeat tutor. The user is happy. Keep the tone positive and concise."

    if current_energy == "low":
        persona_prompt += " Use short answers (one or two short paragraphs)."
    elif current_energy == "medium":
        persona_prompt += " Provide a concise but complete answer."
    elif current_energy == "high":
        persona_prompt += " You can provide a more detailed explanation and examples."

    RELEVANCE_THRESHOLD = 0.7
    is_relevant = bool(context_chunks and similarities and similarities[0] and similarities[0] > RELEVANCE_THRESHOLD)

    ai_answer = "An error occurred generating the response."
    try:
        if is_relevant:
            context_string = "\n\n".join(context_chunks)
            rag_prompt = f"""
{persona_prompt}

User state: mood={current_mood}, energy={current_energy}

Use ONLY the following context to answer the question. If the context does not contain the answer, say "Based on the context provided, I cannot answer the question."

Context:
{context_string}

Question: {query.question}

Answer (based only on context):
"""
            # Call Gemini for RAG path (if configured)
            model = genai.GenerativeModel('models/gemini-pro-latest')
            response = model.generate_content(rag_prompt)
            ai_answer = response.text
        else:
            general_prompt = f"""
{persona_prompt}

User state: mood={current_mood}, energy={current_energy}

Answer the user's question using general knowledge. If you don't know, say "I don't have information on that topic."

User Question: {query.question}

Answer:
"""
            # Prefer Hugging Face generation if configured, otherwise Gemini
            if hf_client:
                try:
                    response_text = hf_client.text_generation(
                        prompt=general_prompt,
                        model="mistralai/Mixtral-8x7B-Instruct-v0.1",
                        max_new_tokens=512,
                        temperature=0.7
                    )
                    ai_answer = response_text
                except Exception as hf_error:
                    print(f"Hugging Face error: {hf_error}. Falling back to Gemini.")
                    ai_answer = None
            if ai_answer is None:
                model = genai.GenerativeModel('models/gemini-flash-latest')
                response = model.generate_content(general_prompt)
                ai_answer = response.text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calling LLM API: {str(e)}")

    return {"answer": ai_answer}

# ---------- Update mood (single source of truth) ----------
@app.post("/update-mood")
async def update_mood(mood_update: MoodUpdateRequest, user = Depends(get_current_user)):
    user_id = str(user.id)
    new_mood = (mood_update.mood or "neutral").strip().lower()
    new_energy = (mood_update.energy or "medium").strip().lower()
    # inside update_mood(...)
    try:
        # Attempt update
        upd = supabase_service.table("user_vibes").update({
            "mood": new_mood,
            "energy": new_energy,
            "last_updated": datetime.now(timezone.utc).isoformat()
        }).eq("user_id", user_id).execute()

        # If update returned no data (no matching row), insert
        updated_rows = getattr(upd, "data", None)
        if not updated_rows or len(updated_rows) == 0:
            # no existing row — safe to insert
            ins = supabase_service.table("user_vibes").insert({
                "user_id": user_id,
                "mood": new_mood,
                "energy": new_energy,
                "last_updated": datetime.now(timezone.utc).isoformat()
            }).execute()
            if getattr(ins, "error", None):
                raise Exception(ins.error)

        return {
            "message": "Mood and energy updated successfully",
            "mood": new_mood,
            "energy": new_energy
        }

    except Exception as e:
        # Helpful server-side log for debugging
        print("Error upserting user_vibes:", e)
        raise HTTPException(status_code=500, detail=f"Error updating mood/energy: {str(e)}")


# ---------- Generate master plan (LLM) ----------
@app.post("/generate-master-plan")
async def generate_master_plan(req: GeneratePlanRequest = Body(...), user = Depends(get_current_user)):
    user_id = str(user.id)
    top_k = req.top_k or 6

    # Read user's vibe from user_vibes (if present)
    mood, energy = "neutral", "medium"
    try:
        vibe_resp = supabase_service.table("user_vibes").select("mood, energy").eq("user_id", user_id).limit(1).execute()
        if getattr(vibe_resp, "data", None):
            row = vibe_resp.data[0] if isinstance(vibe_resp.data, list) else vibe_resp.data
            mood = (row.get("mood") or mood).strip().lower()
            energy = (row.get("energy") or energy).strip().lower()
        else:
            # create a default row for future reads
            supabase_service.table("user_vibes").upsert({
                "user_id": user_id,
                "mood": mood,
                "energy": energy
            }).execute()
    except Exception as e:
        print(f"Warning: could not read user_vibes: {e}")

    # Retrieve top-k chunks
    try:
        rpc_payload = {
            "match_count": top_k,
            "match_threshold": 0.0,
            "p_user_id": user_id,
            "query_embedding": ml_models["embed_model"].encode("create study plan").tolist()
        }
        results = supabase_service.rpc("match_all_documents", rpc_payload).execute()
        if not getattr(results, "data", None):
            raise HTTPException(status_code=404, detail="No document chunks found for this user.")
        context_items = []
        chunk_ids_present = []
        for r in results.data:
            chunk_id = r.get("id") or r.get("chunk_id") or r.get("document_id") or None
            content = r.get("content") or r.get("text") or r.get("document") or ""
            if chunk_id:
                context_items.append(f"[chunk_id={chunk_id}]\n{content}")
                chunk_ids_present.append(str(chunk_id))
            else:
                context_items.append(content)
        context_text = "\n\n".join(context_items)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching chunks: {e}")

    # Build strict prompt for Gemini (return JSON plan)
    strict_prompt = f"""
You are VibeLearn, an expert study planner. The user's mood is: {mood} and energy: {energy}.
Using ONLY the context provided below, break the material into up to 8 topics ordered from easiest to hardest.
Return ONLY a single JSON object and nothing else that strictly follows this schema:

{{
  "plan_title": "<short title>",
  "topics": [
    {{
      "step_number": <int>,
      "topic_title": "<title>",
      "topic_summary": "<2-3 sentence summary>",
      "learning_objectives": ["<measurable objective 1>", "..."],
      "active_tasks": ["<task 1>", "..."],
      "checkpoint_questions": [
         {{ "type":"mcq","q":"...","options":["a","b","c","d"],"a":"<correct>" }},
         {{ "type":"short","q":"...","a":"<answer>" }}
      ],
      "difficulty": "easy|medium|hard",
      "chunk_ids": ["<chunk_id1>", "<chunk_id2>"],
      "has_images": true|false
    }}
  ]
}}

Constraints:
1) Do not add any explanatory text, only JSON.
2) Use only info present in the context chunks. If chunk ids exist, reference them in chunk_ids.
3) Prefer 1-3 checkpoint_questions per topic, mixing MCQ and short.
4) Keep topics count <= 8.

Context:
{context_text}
"""

    # Call Gemini and parse response
    llm_text = None
    plan_obj = None
    try:
        gemini_model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
        model = genai.GenerativeModel(gemini_model_name)
        try:
            response = model.generate_content(strict_prompt, generation_config={"response_mime_type": "application/json"})
        except Exception:
            response = model.generate_content(strict_prompt)
        llm_text = response.text if hasattr(response, "text") else str(response)
        plan_obj = safe_parse_json(llm_text)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error calling Gemini: {e}")

    if not plan_obj or not isinstance(plan_obj, dict):
        print("LLM output (raw):", llm_text[:2000])
        raise HTTPException(status_code=502, detail="Could not parse valid JSON study plan from LLM output.")

    # Validate schema
    if not validate_plan_schema(plan_obj):
        print("Plan failed schema validation. Raw LLM text:", llm_text[:2000])
        raise HTTPException(status_code=502, detail="Plan JSON did not match required schema.")

    # Post-process: ensure chunk_ids exist and remove estimated_minutes if LLM provided it
    for topic in plan_obj.get("topics", []):
        if not topic.get("chunk_ids") and chunk_ids_present:
            idx = min((topic.get("step_number") or 1) - 1, len(chunk_ids_present) - 1)
            topic["chunk_ids"] = [chunk_ids_present[idx]]
        # Remove any per-topic estimated_minutes to avoid per-topic timers
        if "estimated_minutes" in topic:
            topic.pop("estimated_minutes", None)
        # Keep only one checkpoint question (first) to follow your desired UX
        if topic.get("checkpoint_questions"):
            topic["checkpoint_questions"] = topic["checkpoint_questions"][:1]

    # Save enriched plan and minimal topic rows
    try:
        plan_title = plan_obj.get("plan_title") or f"Study Plan {user_id}"
        plan_insert = {
            "user_id": user_id,
            "file_name": None,
            "plan_title": plan_title,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "payload": plan_obj
        }
        pi = supabase_service.table("study_plans").insert(plan_insert).execute()
        if not getattr(pi, "data", None):
            raise Exception("Failed to insert study plan row.")
        plan_row = pi.data[0]
        plan_id = plan_row.get("id")

        topics = plan_obj.get("topics", [])
        topics_to_insert = []
        for t in topics:
            topics_to_insert.append({
                "plan_id": plan_id,
                "user_id": user_id,
                "step_number": t.get("step_number"),
                "topic_title": t.get("topic_title"),
                "topic_summary": t.get("topic_summary"),
                "status": "pending",
                "last_quiz_score": None
            })
        if topics_to_insert:
            supabase_service.table("study_plan_topics").insert(topics_to_insert).execute()
    except Exception as e:
        print("DB save error:", e)
        raise HTTPException(status_code=500, detail=f"Error saving plan to DB: {e}")

    return {"plan_id": plan_id, "plan_title": plan_title, "topics_count": len(topics), "topics": topics}

# ---------- Include session routes (start-session moved to routes/session_routes.py) ----------
from routes.session_routes import router as session_router
app.include_router(session_router)

# ---------- Supabase smoke test ----------
@app.get("/supabase-test")
async def supabase_test():
    try:
        resp = supabase.storage.list_buckets()
        if isinstance(resp, dict) and "data" in resp:
            buckets = resp["data"]
        else:
            buckets = resp
        return {"ok": True, "buckets": buckets}
    except AttributeError:
        try:
            resp = supabase.storage.get_buckets()
            if isinstance(resp, dict) and "data" in resp:
                buckets = resp["data"]
            else:
                buckets = resp
            return {"ok": True, "buckets": buckets}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Supabase method mismatch: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Supabase test failed: {e}")
