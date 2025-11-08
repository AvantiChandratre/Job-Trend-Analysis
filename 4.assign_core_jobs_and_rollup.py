#!/usr/bin/env python3
"""
Assign core job labels to responsibilities and roll up jobs to dominant core jobs.

Part A: Classify responsibilities into core jobs using LLM
Part B: Roll up each job to its dominant core job based on responsibility counts
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
    from bson import ObjectId
    import certifi
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install pymongo certifi python-dotenv openai")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def load_env_file():
    """Load environment variables from .env file."""
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists() and load_dotenv:
        load_dotenv(env_file)
    # Also try loading from Project files/db.env as fallback
    fallback_env = Path(__file__).parent.parent / "Project files" / "db.env"
    if fallback_env.exists() and load_dotenv:
        load_dotenv(fallback_env)


def connect(uri: str) -> MongoClient:
    """Connect to MongoDB with TLS."""
    try:
        client = MongoClient(uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=15000)
        client.admin.command("ping")
        print("Connected to MongoDB")
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        print(f"Mongo connection error: {type(e).__name__}: {e}")
        sys.exit(5)
    except Exception as e:
        print(f"MongoDB error: {type(e).__name__}: {e}")
        sys.exit(5)


def build_classification_prompt(responsibility_text: str) -> str:
    """Build a few-shot prompt for classifying responsibilities into core jobs."""
    prompt = """You classify one responsibility into a concise, industry standard core job label. Return only JSON with a single field named core_job. Prefer common titles like Data Analyst, BI Analyst, Data Engineer, Analytics Engineer, Data Scientist, ML Engineer, Product Analyst. If uncertain, choose the closest general role.

Examples:

Example 1
Responsibility: "Build dashboards and reports using Power BI and SQL"
Answer: {{ "core_job": "Data Analyst" }}

Example 2
Responsibility: "Design and maintain data pipelines using Airflow and dbt"
Answer: {{ "core_job": "Data Engineer" }}

Example 3
Responsibility: "Train, evaluate, and deploy machine learning models"
Answer: {{ "core_job": "ML Engineer" }}

Example 4
Responsibility: "Run A/B tests and analyze experiment results for product decisions"
Answer: {{ "core_job": "Product Analyst" }}

Example 5
Responsibility: "Develop data ingestion APIs and ensure data reliability"
Answer: {{ "core_job": "Data Engineer" }}

---

Now classify this responsibility:
Responsibility: "{responsibility_text}"
Answer:"""
    
    return prompt.format(responsibility_text=responsibility_text)


def classify_responsibility(client: OpenAI, model: str, responsibility_text: str, retry: bool = False) -> Optional[str]:
    """Call OpenAI API to classify a responsibility into a core job."""
    prompt = build_classification_prompt(responsibility_text)
    temperature = 0.0 if retry else 0.3
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You classify one responsibility into a concise, industry standard core job label. Return only JSON with a single field named core_job. Prefer common titles like Data Analyst, BI Analyst, Data Engineer, Analytics Engineer, Data Scientist, ML Engineer, Product Analyst. If uncertain, choose the closest general role."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=temperature,
        )
        
        content = response.choices[0].message.content
        if not content:
            return None
        
        result = json.loads(content)
        core_job = result.get("core_job", "").strip()
        return core_job if core_job else None
        
    except json.JSONDecodeError as e:
        if not retry:
            # Retry once with temperature 0
            return classify_responsibility(client, model, responsibility_text, retry=True)
        print(f"  ⚠️  JSON parse error: {e}")
        return None
    except Exception as e:
        if not retry:
            # Retry once with temperature 0
            return classify_responsibility(client, model, responsibility_text, retry=True)
        print(f"  ⚠️  LLM error: {e}")
        return None


def get_or_create_core_job(db, core_job_cache: Dict[str, ObjectId], core_job_name: str) -> Tuple[Optional[ObjectId], bool]:
    """Get existing core job ID or create new one, using cache to avoid duplicates.
    
    Returns:
        (core_job_id, is_new): Tuple of the ObjectId and whether it was newly created
    """
    # Check cache first
    if core_job_name in core_job_cache:
        return core_job_cache[core_job_name], False
    
    # Validate core job name is not None or empty
    if not core_job_name or not core_job_name.strip():
        return None, False
    
    # Normalize
    core_job_name = core_job_name.strip()
    
    # Check database - try both field names for compatibility
    core_jobs_coll = db["core-jobs"]
    existing = core_jobs_coll.find_one({"$or": [{"coreJob": core_job_name}, {"name": core_job_name}]})
    
    if existing:
        core_job_id = existing["_id"]
        core_job_cache[core_job_name] = core_job_id
        return core_job_id, False
    
    # Create new core job - use coreJob field as specified
    now = datetime.now(timezone.utc)
    try:
        result = core_jobs_coll.insert_one({
            "coreJob": core_job_name,
            "createdAt": now,
        })
        core_job_id = result.inserted_id
        core_job_cache[core_job_name] = core_job_id
        return core_job_id, True
    except Exception as e:
        # If insert fails (e.g., duplicate), try to find it again
        existing = core_jobs_coll.find_one({"$or": [{"coreJob": core_job_name}, {"name": core_job_name}]})
        if existing:
            core_job_id = existing["_id"]
            core_job_cache[core_job_name] = core_job_id
            return core_job_id, False
        print(f"  ⚠️  Failed to create core job '{core_job_name}': {e}")
        return None, False


def rollup_job_to_core_job(db, job_id: ObjectId, update_job_resp: bool) -> Optional[ObjectId]:
    """Roll up a job to its dominant core job based on responsibility counts.
    
    Returns:
        The dominant coreJobId, or None if no responsibilities found
    """
    job_resp_coll = db["job-responsibilities"]
    resp_coll = db["responsibilities"]
    
    # Get all job-responsibilities for this job
    job_resps = list(job_resp_coll.find({"jobId": job_id}))
    
    if not job_resps:
        return None
    
    # Build core job scores
    core_job_scores = defaultdict(lambda: {"count": 0, "similarities": []})
    
    for jr in job_resps:
        resp_id = jr.get("responsibilityId")
        if not resp_id:
            continue
        
        # Get the responsibility to read its coreJobId
        resp = resp_coll.find_one({"_id": resp_id}, {"coreJobId": 1})
        if not resp or not resp.get("coreJobId"):
            continue
        
        core_job_id = resp["coreJobId"]
        core_job_scores[core_job_id]["count"] += 1
        
        # Collect similarity scores for averaging
        sim_score = jr.get("similarityScore")
        if sim_score is not None:
            core_job_scores[core_job_id]["similarities"].append(float(sim_score))
    
    if not core_job_scores:
        return None
    
    # Calculate scores: count is primary, avg similarity is secondary
    scored = []
    for core_job_id, data in core_job_scores.items():
        count = data["count"]
        similarities = data["similarities"]
        avg_sim = sum(similarities) / len(similarities) if similarities else 0.0
        
        # Primary score: count, secondary: avg similarity (normalized to 0-1 range)
        score = count + (avg_sim * 0.1)  # Weight similarity as 10% of count
        
        scored.append({
            "coreJobId": core_job_id,
            "count": count,
            "avgSim": round(avg_sim, 4),
            "score": round(score, 4),
        })
    
    # Sort by score descending
    scored.sort(key=lambda x: x["score"], reverse=True)
    
    # Get dominant core job
    dominant_core_job_id = scored[0]["coreJobId"]
    
    # Update job document
    jobs_coll = db["jobs"]
    jobs_coll.update_one(
        {"_id": job_id},
        {
            "$set": {
                "coreJobId": dominant_core_job_id,
                "coreJobScores": scored,
            }
        }
    )
    
    # Optionally update job-responsibilities.coreJobId
    if update_job_resp:
        for jr in job_resps:
            resp_id = jr.get("responsibilityId")
            if not resp_id:
                continue
            
            resp = resp_coll.find_one({"_id": resp_id}, {"coreJobId": 1})
            if resp and resp.get("coreJobId"):
                job_resp_coll.update_one(
                    {"_id": jr["_id"]},
                    {"$set": {"coreJobId": resp["coreJobId"]}}
                )
    
    return dominant_core_job_id


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Assign core jobs to responsibilities and roll up jobs"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N responsibilities (for testing)"
    )
    parser.add_argument(
        "--update-job-resp-core",
        action="store_true",
        help="Also update job-responsibilities.coreJobId"
    )
    args = parser.parse_args()
    
    load_env_file()
    
    mongodb_uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
    db_name = os.getenv("DB_NAME", "mentor_me_db")
    openai_key = os.getenv("OPENAI_API_KEY")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    
    if not mongodb_uri:
        print("Error: MONGODB_URI or MONGO_URI is required")
        sys.exit(1)
    if not openai_key:
        print("Error: OPENAI_API_KEY is required")
        sys.exit(1)
    if OpenAI is None:
        print("Error: openai package not installed. pip install openai")
        sys.exit(1)
    
    client = connect(mongodb_uri)
    db = client[db_name]
    openai_client = OpenAI(api_key=openai_key)
    
    print(f"DB: {db_name} | Model: {llm_model}")
    if args.limit:
        print(f"Limit: {args.limit} responsibilities")
    if args.update_job_resp_core:
        print("Will update job-responsibilities.coreJobId")
    print("─" * 50)
    
    # ============================================================
    # PART A: Classify responsibilities
    # ============================================================
    print("\n📋 PART A: Classifying responsibilities...")
    print("─" * 50)
    
    responsibilities_coll = db["responsibilities"]
    cursor = responsibilities_coll.find({
        "$or": [
            {"coreJobId": {"$exists": False}},
            {"coreJobId": None}
        ]
    })
    
    if args.limit:
        responsibilities = list(cursor.limit(args.limit))
    else:
        responsibilities = list(cursor)
    
    total = len(responsibilities)
    
    if total == 0:
        print("No responsibilities need core job assignment.")
    else:
        print(f"Found {total} responsibilities without coreJobId")
        
        # Core job cache to avoid duplicate inserts
        core_job_cache: Dict[str, ObjectId] = {}
        
        # Process in batches
        batch_size = 20
        processed = 0
        new_core_jobs = 0
        reused_core_jobs = 0
        errors = 0
        
        for i in range(0, total, batch_size):
            batch = responsibilities[i:i + batch_size]
            
            for resp in batch:
                resp_id = resp["_id"]
                resp_text = resp.get("responsibility", "") or resp.get("text", "")
                
                if not resp_text:
                    print(f"  ⚠️  Skipping {resp_id}: empty responsibility text")
                    errors += 1
                    continue
                
                # Classify using LLM
                core_job_name = classify_responsibility(openai_client, llm_model, resp_text)
                
                if not core_job_name or not core_job_name.strip():
                    print(f"  ⚠️  Failed to classify {resp_id}: {resp_text[:50]}... (got empty/null)")
                    errors += 1
                    continue
                
                # Normalize the core job name
                core_job_name = core_job_name.strip()
                
                # Get or create core job
                try:
                    core_job_id, is_new = get_or_create_core_job(db, core_job_cache, core_job_name)
                except Exception as e:
                    print(f"  ⚠️  Error getting/creating core job '{core_job_name}': {e}")
                    errors += 1
                    continue
                
                if not core_job_id:
                    print(f"  ⚠️  Failed to get/create core job: {core_job_name}")
                    errors += 1
                    continue
                
                if is_new:
                    new_core_jobs += 1
                else:
                    reused_core_jobs += 1
                
                # Update responsibility with coreJobId
                responsibilities_coll.update_one(
                    {"_id": resp_id},
                    {"$set": {"coreJobId": core_job_id}}
                )
                
                processed += 1
                
                if processed % 10 == 0:
                    print(f"  Progress: {processed}/{total} processed...")
        
        print(f"\n✅ Responsibilities updated: {processed}")
        print(f"   New core jobs created: {new_core_jobs}")
        print(f"   Existing core jobs reused: {reused_core_jobs}")
        if errors > 0:
            print(f"   Errors: {errors}")
    
    # ============================================================
    # PART B: Roll up jobs
    # ============================================================
    print("\n📊 PART B: Rolling up jobs to dominant core jobs...")
    print("─" * 50)
    
    jobs_coll = db["jobs"]
    jobs = list(jobs_coll.find({}))
    
    jobs_rolled_up = 0
    jobs_no_responsibilities = 0
    
    for job in jobs:
        job_id = job["_id"]
        dominant_core_job = rollup_job_to_core_job(db, job_id, args.update_job_resp_core)
        
        if dominant_core_job:
            jobs_rolled_up += 1
        else:
            jobs_no_responsibilities += 1
    
    print(f"✅ Jobs rolled up: {jobs_rolled_up}")
    if jobs_no_responsibilities > 0:
        print(f"   Jobs with no responsibilities: {jobs_no_responsibilities}")
    
    # ============================================================
    # Summary: Top 10 core jobs by mapped responsibilities
    # ============================================================
    print("\n📈 Top 10 core jobs by mapped responsibilities:")
    print("─" * 50)
    
    # Count responsibilities per core job
    pipeline = [
        {"$match": {"coreJobId": {"$ne": None}}},
        {"$group": {
            "_id": "$coreJobId",
            "count": {"$sum": 1}
        }},
        {"$sort": {"count": -1}},
        {"$limit": 10}
    ]
    
    top_core_jobs = list(responsibilities_coll.aggregate(pipeline))
    
    if top_core_jobs:
        core_jobs_coll = db["core-jobs"]
        for i, item in enumerate(top_core_jobs, 1):
            core_job_id = item["_id"]
            count = item["count"]
            
            # Get core job name
            core_job_doc = core_jobs_coll.find_one(
                {"_id": core_job_id},
                {"coreJob": 1, "name": 1}
            )
            
            if core_job_doc:
                core_job_name = core_job_doc.get("coreJob") or core_job_doc.get("name") or "Unknown"
                print(f"  {i}. {core_job_name}: {count} responsibilities")
            else:
                print(f"  {i}. (ID: {core_job_id}): {count} responsibilities")
    else:
        print("  No core jobs found")
    
    print("\n✅ Assignment and rollup complete.")
    print("─" * 50)
    
    client.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user")
        sys.exit(130)
    except Exception as e:
        print(f"Unexpected error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

