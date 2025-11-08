# routes/session_routes.py
from fastapi import APIRouter, Depends, HTTPException, Body
from pydantic import BaseModel
from typing import Optional, List, Any, Dict, Tuple
from datetime import datetime, timezone
import os
import google.generativeai as genai
import json

from env.app.deps import get_current_user
from env.app.supabase_client import supabase_service

# ---------- Utility helpers ----------
def parse_llm_json(llm_output: str) -> Optional[Dict[str, Any]]:
    """
    Try a robust extraction of JSON from an LLM output string.
    """
    try:
        return json.loads(llm_output)
    except Exception:
        try:
            json_start = llm_output.find('{')
            json_end = llm_output.rfind('}') + 1
            if json_start != -1 and json_end != -1 and json_end > json_start:
                json_str = llm_output[json_start:json_end]
                return json.loads(json_str)
        except Exception as e:
            print(f"Error parsing LLM json: {e}\n output was: {llm_output[:400]}")
    return None

def safe_parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return parse_llm_json(text)

router = APIRouter(prefix="/session", tags=["session"])

# --- Pydantic Models ---

class StartSessionRequest(BaseModel):
    plan_id: int

class StartSessionResponse(BaseModel):
    session_id: int
    plan_id: int
    plan_title: str
    session_timer_seconds: int
    mood: str
    energy: str
    first_topic_preview: dict # Just { step_number, topic_title }

class TopicContentResponse(BaseModel):
    step_number: int
    topic_title: str
    main_content: str
    key_points: List[str]
    checkpoint_questions: List[dict]

class QuizQuestion(BaseModel):
    type: str
    q: str
    options: Optional[List[str]] = None
    a: str

class FinalQuizResponse(BaseModel):
    session_id: int
    plan_id: int
    questions: List[QuizQuestion]
# --- Helper Functions (from your original file) ---

class SubmitQuizRequest(BaseModel):
    score: float  # The score as a decimal, e.g., 0.88 for 88%

class SubmitQuizResponse(BaseModel):
    message: str
    history_id: int
    session_status: str
    passed:bool
def _compute_session_seconds(mood: str, energy: str) -> int:
    """
    Compute single session-level timer (seconds) from mood+energy.
    """
    m = (mood or "neutral").lower()
    e = (energy or "medium").lower()
    energy_minutes = {"low": 20, "medium": 30, "high": 45}
    base = energy_minutes.get(e, 30)
    mood_adj = {
        "happy": 1.2,
        "focused": 1.15,
        "neutral": 1.0,
        "stressed": 0.8,
        "tired": 0.7
    }
    factor = mood_adj.get(m, 1.0)
    minutes = int(round(base * factor))
    return minutes * 60

# --- Endpoints ---

@router.post("/start-session", response_model=StartSessionResponse)
async def start_session(req: StartSessionRequest, user = Depends(get_current_user)):
    """
    NEW (Simplified): Starts a session, creates the DB row, and returns the timer.
    It does NOT generate AI content. It is built to be fast.
    """
    user_id = str(user.id)

    # 1. Get user's vibe
    mood, energy = "neutral", "medium"
    try:
        vibe_q = supabase_service.table("user_vibes").select("mood,energy").eq("user_id", user_id).limit(1).execute()
        if getattr(vibe_q, "data", None):
            row = vibe_q.data[0]
            mood = (row.get("mood") or "neutral").strip().lower()
            energy = (row.get("energy") or "medium").strip().lower()
    except Exception as e:
        print(f"Warning: could not get user vibe: {e}")

    # 2. Compute session timer
    session_seconds = _compute_session_seconds(mood, energy)

    # 3. Fetch plan title and first topic
    plan_title = "Study Plan"
    first_topic_preview = {"step_number": 1, "topic_title": "Introduction"}
    try:
        pr = supabase_service.table("study_plans").select("plan_title, payload").eq("id", req.plan_id).limit(1).execute()
        if getattr(pr, "data", None):
            plan_row = pr.data[0]
            plan_title = plan_row.get("plan_title")
            payload = plan_row.get("payload", {})
            if payload and "topics" in payload and len(payload["topics"]) > 0:
                first_topic = payload["topics"][0]
                first_topic_preview = {
                    "step_number": first_topic.get("step_number", 1),
                    "topic_title": first_topic.get("topic_title", "Introduction")
                }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching plan: {e}")

    # 4. Insert study_session row
    new_session = {
        "user_id": user_id,
        "plan_id": req.plan_id,
        "status": "active",
        "session_timer_seconds": session_seconds,
        "session_started_at": datetime.now(timezone.utc).isoformat(),
        "mood": mood,
        "energy": energy,
        "last_read_step": 0
        # We can remove chunks_order if we always fetch by step_number
    }
    try:
        ins = supabase_service.table("study_sessions").insert(new_session).execute()
        if getattr(ins, "error", None):
            raise Exception(ins.error)
        session_id = ins.data[0].get("id")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed creating session: {e}")

    # 5. Return fast response
    return {
        "session_id": session_id,
        "plan_id": req.plan_id,
        "plan_title": plan_title,
        "session_timer_seconds": session_seconds,
        "mood": mood,
        "energy": energy,
        "first_topic_preview": first_topic_preview
    }

@router.get("/session/{session_id}/topic/{step_number}", response_model=TopicContentResponse)
async def get_topic_content(session_id: int, step_number: int, user = Depends(get_current_user)):
    """
    UPDATED (Smarter): Generates an AI lesson based on mood.
    It NOW checks if the user failed the FINAL QUIZ for THIS PLAN
    and tells the AI to re-teach the topic differently.
    """
    user_id = str(user.id)

    # 1. Get Session Info (Plan ID) and User's CURRENT Mood
    try:
        session_q = supabase_service.table("study_sessions").select("plan_id").eq("id", session_id).eq("user_id", user_id).limit(1).execute()
        if not getattr(session_q, "data", None):
            raise HTTPException(status_code=404, detail="Session not found")
        plan_id = session_q.data[0]["plan_id"]
        
        vibe_q = supabase_service.table("user_vibes").select("mood").eq("user_id", user_id).limit(1).execute()
        if not getattr(vibe_q, "data", None):
            raise HTTPException(status_code=404, detail="User vibe not found")
        mood = vibe_q.data[0].get("mood", "neutral")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching session/vibe: {e}")

    # 2. Get Plan Payload (AND plan title/file name)
    # --- THIS STEP IS UPGRADED TO GET MORE INFO ---
    plan_title = "Study Plan"
    file_name = None
    try:
        plan_q = supabase_service.table("study_plans").select("payload, plan_title, file_name").eq("id", plan_id).limit(1).execute()
        if not getattr(plan_q, "data", None):
            raise HTTPException(status_code=404, detail="Study plan not found")
        
        plan_row = plan_q.data[0]
        payload = plan_row.get("payload", {})
        plan_title = plan_row.get("plan_title", "Topic")
        file_name = plan_row.get("file_name") # Get the file name for the quiz check
        
        topics = payload.get("topics", [])
        target_topic = next((t for t in topics if t.get("step_number") == step_number), None)
        
        if not target_topic:
            raise HTTPException(status_code=404, detail=f"Topic step {step_number} not found in plan.")
            
        chunk_ids = target_topic.get("chunk_ids", [])
        topic_title = target_topic.get("topic_title", "Topic")
        checkpoint_questions = target_topic.get("checkpoint_questions", [])
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading plan payload: {e}")

    # 3. Fetch Raw Content from Chunks (This is unchanged)
    raw_content = ""
    if chunk_ids:
        try:
            chunk_resp = supabase_service.table("documents").select("content").in_("id", chunk_ids).execute()
            if getattr(chunk_resp, "data", None):
                raw_content = "\n\n".join([c['content'] for c in chunk_resp.data])
        except Exception as e:
            print(f"Warning: could not fetch chunks: {e}")
            
    if not raw_content:
        raw_content = target_topic.get("topic_summary", "No content available.")

    # 4. Create the new, powerful Gemini prompt
    
    # --- NEW ADAPTIVE LOGIC ---
    failed_quiz = False
    try:
        PASS_THRESHOLD = 70 # 70%
        # Use file_name or plan_title to find the correct quiz history
        quiz_identifier = file_name or plan_title 
        
        failed_q = supabase_service.table("quiz_history").select("score").eq("user_id", user_id).eq("file_name", quiz_identifier).eq("topic", "Final Quiz").lt("score", PASS_THRESHOLD).order("created_at", desc=True).limit(1).execute()
        
        if getattr(failed_q, "data", None):
            failed_quiz = True
    except Exception as e:
        print(f"Warning: could not check quiz history: {e}")
    # --- END OF NEW LOGIC ---

    # --- Mood-based persona (This is unchanged) ---
    persona = "You are VibeLearn, a helpful AI study assistant."
    if mood == "focused":
        persona = "You are VL, an Expert Technician. Be concise and technical."
    elif mood == "stressed":
        persona = "You are VL, a Patient Tutor. Use simple, gentle, and encouraging words."
    elif mood == "tired":
        persona = "You are VL, a Gentle Guide. Keep explanations brief and clear."

    # --- NEW ADAPTIVE INSTRUCTION ---
    adaptive_instruction = ""
    if failed_quiz:
        adaptive_instruction = f"IMPORTANT: The user recently took a final quiz on the plan '{plan_title}' and did not pass. They are now re-studying this specific topic: '{topic_title}'. Please re-teach this topic in a *new*, simpler way. Use different examples and analogies to help them understand the key concepts."
    # --- END OF NEW INSTRUCTION ---
    
    prompt = f"""
{persona}
The user is studying the topic: "{topic_title}"
Their current mood is: {mood}
{adaptive_instruction}

Based ONLY on the following raw text, generate a JSON object with two keys: "main_content" and "key_points".
- "main_content": Re-teach this topic. Write a clear, easy-to-understand lesson (3-5 paragraphs) in the persona's tone. Do NOT just summarize.
- "key_points": A list of the 3-5 most important bullet points.

Respond ONLY with the single JSON object.

RAW TEXT:
---
{raw_content}
---
"""

    # 5. Call Gemini and Parse Response (This is unchanged)
    try:
        model = genai.GenerativeModel('models/gemini-pro-latest')
        response = model.generate_content(prompt)
        
        ai_json = safe_parse_json(response.text)
        
        if not ai_json or "main_content" not in ai_json or "key_points" not in ai_json:
            # Fallback if JSON fails
            raise Exception("Failed to get valid JSON from AI.")
            
        main_content = ai_json["main_content"]
        key_points = ai_json["key_points"]

    except Exception as e:
        print(f"Gemini error: {e}")
        # Fallback on error
        main_content = "An error occurred generating the lesson. Here is the raw summary:" + target_topic.get("topic_summary", "")
        key_points = ["Error generating key points."]
        
    # 6. Return the final, complete response (This is unchanged)
    return {
        "step_number": step_number,
        "topic_title": topic_title,
        "main_content": main_content,
        "key_points": key_points,
        "checkpoint_questions": checkpoint_questions
    }

@router.get("/session/{session_id}/final-quiz", response_model=FinalQuizResponse)
async def get_final_quiz(session_id: int, user = Depends(get_current_user)):
    """
    NEW (Smart): Generates a NEW, comprehensive final quiz based on ALL
    topics studied in the session. It does NOT reuse checkpoint questions.
    """
    user_id = str(user.id)

    # 1. Get Session Info (Plan ID)
    try:
        session_q = supabase_service.table("study_sessions").select("plan_id").eq("id", session_id).eq("user_id", user_id).limit(1).execute()
        if not getattr(session_q, "data", None):
            raise HTTPException(status_code=404, detail="Session not found")
        plan_id = session_q.data[0]["plan_id"]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching session: {e}")

    # 2. Get Plan Payload and ALL chunk_ids
    all_chunk_ids = []
    try:
        plan_q = supabase_service.table("study_plans").select("payload").eq("id", plan_id).limit(1).execute()
        if not getattr(plan_q, "data", None):
            raise HTTPException(status_code=404, detail="Study plan not found")
        
        payload = plan_q.data[0].get("payload", {})
        topics = payload.get("topics", [])
        
        if not topics:
            raise HTTPException(status_code=400, detail="Plan has no topics to quiz.")

        for topic in topics:
            chunk_ids = topic.get("chunk_ids", [])
            if chunk_ids:
                all_chunk_ids.extend(chunk_ids)
        
        if not all_chunk_ids:
            raise HTTPException(status_code=400, detail="No content chunks found in plan to generate quiz from.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading plan payload: {e}")

    # 3. Fetch ALL Raw Content from Chunks
    raw_content = ""
    try:
        # Remove duplicates
        unique_chunk_ids = list(set(all_chunk_ids))
        
        chunk_resp = supabase_service.table("documents").select("content").in_("id", unique_chunk_ids).execute()
        if getattr(chunk_resp, "data", None):
            raw_content = "\n\n".join([c['content'] for c in chunk_resp.data])
        else:
             raise Exception("Could not fetch document content for quiz.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching chunks: {e}")

    # 4. Create the new, powerful Gemini prompt for a FINAL QUIZ
    prompt = f"""
You are VibeLearn, an expert AI quiz-maker.
Based ONLY on the following context, generate a final quiz of 5-10 questions (a mix of 'mcq' and 'short' answer types) that comprehensively covers all the material.

- For 'mcq' questions, provide "q", "options" (a list of 4), and "a" (the correct answer text).
- For 'short' questions, provide "q" and "a" (a brief, correct answer).

Respond ONLY with a single JSON object with a "questions" key.
Example: {{ "questions": [ {{ "type": "mcq", ... }}, {{ "type": "short", ... }} ] }}

RAW TEXT CONTEXT:
---
{raw_content}
---
"""

    # 5. Call Gemini and Parse Response
    questions = []
    try:
        model = genai.GenerativeModel('models/gemini-pro-latest')
        response = model.generate_content(prompt)
        
        ai_json = safe_parse_json(response.text) # We already have this function in the file
        
        if not ai_json or "questions" not in ai_json or not isinstance(ai_json["questions"], list):
            raise Exception("Failed to get valid quiz JSON from AI.")
            
        questions = ai_json["questions"]
        
        if not questions:
             raise Exception("AI returned no questions.")

    except Exception as e:
        print(f"Gemini quiz error: {e}")
        # Fallback on error
        questions = [{
            "type": "short",
            "q": "Was there an error generating the quiz?",
            "a": "Yes"
        }]
        
    # 6. Return the final quiz
    return {
        "session_id": session_id,
        "plan_id": plan_id,
        "questions": questions
    }

@router.post("/session/{session_id}/submit-final-quiz", response_model=SubmitQuizResponse)
async def submit_final_quiz_score(session_id: int, req: SubmitQuizRequest, user = Depends(get_current_user)):
    """
    UPDATED (Smart): Submits the score for the final quiz.
    It marks the session 'completed', saves to 'quiz_history',
    and returns whether the user passed or failed.
    """
    user_id = str(user.id)
    score_decimal = req.score # e.g., 0.88
    score_percentage = int(round(score_decimal * 100)) # e.g., 88
    PASS_THRESHOLD = 70 # 70%
    
    passed = score_percentage >= PASS_THRESHOLD

    # 1. Get Session Info (Plan ID)
    try:
        session_q = supabase_service.table("study_sessions").select("plan_id").eq("id", session_id).eq("user_id", user_id).limit(1).execute()
        if not getattr(session_q, "data", None):
            raise HTTPException(status_code=404, detail="Session not found")
        plan_id = session_q.data[0]["plan_id"]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching session: {e}")

    # 2. Get Plan Title/File Name (for quiz_history log)
    history_name = "Study Session Quiz"
    try:
        plan_q = supabase_service.table("study_plans").select("file_name, plan_title").eq("id", plan_id).limit(1).execute()
        if getattr(plan_q, "data", None):
            row = plan_q.data[0]
            history_name = row.get("file_name") or row.get("plan_title") or history_name
            
    except Exception as e:
        print(f"Warning: could not fetch plan details for history: {e}")

    # 3. Update Session Status to 'completed'
    try:
        upd_resp = supabase_service.table("study_sessions").update({
            "status": "completed",
            "ended_at": datetime.now(timezone.utc).isoformat()
        }).eq("id", session_id).eq("user_id", user_id).execute()
        
        if not getattr(upd_resp, "data", None):
            raise Exception("Failed to update session status.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating session: {e}")

    # 4. Insert into quiz_history
    try:
        hist_insert = {
            "user_id": user_id,
            "file_name": history_name, 
            "topic": "Final Quiz",
            "score": score_percentage 
        }
        
        ins_resp = supabase_service.table("quiz_history").insert(hist_insert).execute()
        
        if not getattr(ins_resp, "data", None):
            raise Exception("Failed to save quiz history.")
            
        history_id = ins_resp.data[0]['id']
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving quiz history: {e}")

    # 5. Return smart response
    message = ""
    if passed:
        message = f"Great job! You scored {score_percentage}%. Time for a well-deserved break."
    else:
        message = f"You scored {score_percentage}%. It's a good idea to review the material before your next session."

    return {
        "message": message,
        "history_id": history_id,
        "session_status": "completed",
        "passed": passed
    }