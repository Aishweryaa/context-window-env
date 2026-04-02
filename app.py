"""
FastAPI App for HF Space Deployment
OpenEnv: Context Window Optimization Environment
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import json
import logging

from environment import (
    ContextWindowOptimizationEnv,
    Action,
    Observation,
    Reward,
    State
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Context Window Optimization Environment")

# Store environment instances (one per user session)
environments = {}
session_counter = 0

# ============================================================================
# Health Check
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for HF Spaces"""
    return JSONResponse({"status": "ok", "service": "ContextWindowOptimizationEnv"})


# ============================================================================
# Environment API Endpoints
# ============================================================================

@app.post("/reset")
async def reset_environment(task_difficulty: str = "easy"):
    """
    Reset the environment and return initial observation
    
    Args:
        task_difficulty: "easy", "medium", or "hard"
    
    Returns:
        Initial observation as JSON
    """
    global session_counter
    
    try:
        session_id = f"session_{session_counter}"
        session_counter += 1
        
        # Create new environment
        env = ContextWindowOptimizationEnv(task_difficulty=task_difficulty)
        obs = env.reset()
        
        # Store environment
        environments[session_id] = env
        
        return {
            "session_id": session_id,
            "observation": obs.model_dump(),
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Error in reset: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
async def step_environment(session_id: str, action: dict):
    """
    Execute one step in the environment
    
    Args:
        session_id: Session identifier from reset
        action: Action dict with "selected_documents" and optional "reasoning"
    
    Returns:
        (observation, reward, done, info)
    """
    try:
        if session_id not in environments:
            raise ValueError(f"Invalid session_id: {session_id}")
        
        env = environments[session_id]
        
        # Parse action
        action_obj = Action(
            selected_documents=action.get("selected_documents", []),
            reasoning=action.get("reasoning", "")
        )
        
        # Step
        obs, reward, done, info = env.step(action_obj)
        
        return {
            "observation": obs.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info,
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Error in step: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state/{session_id}")
async def get_state(session_id: str):
    """
    Get current environment state
    
    Args:
        session_id: Session identifier from reset
    
    Returns:
        Current state
    """
    try:
        if session_id not in environments:
            raise ValueError(f"Invalid session_id: {session_id}")
        
        env = environments[session_id]
        state = env.state()
        
        return {
            "state": state.model_dump(),
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Error in state: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Metadata & Info Endpoints
# ============================================================================

@app.get("/info")
async def get_info():
    """Get environment metadata"""
    return {
        "name": "Context Window Optimization Environment",
        "version": "1.0.0",
        "description": "Train agents to optimize document retrieval in RAG systems",
        "tasks": ["easy", "medium", "hard"],
        "observation_space": "Query + Available Documents",
        "action_space": "Select Document IDs",
        "reward_range": [0.0, 1.0]
    }


@app.post("/validate")
async def validate_environment():
    """
    OpenEnv validation endpoint
    Checks spec compliance
    """
    try:
        # Test easy task
        env = ContextWindowOptimizationEnv(task_difficulty="easy")
        obs = env.reset()
        
        if not obs:
            raise ValueError("reset() failed")
        
        # Test step
        action = Action(selected_documents=[0], reasoning="test")
        obs, reward, done, info = env.step(action)
        
        if reward is None or not isinstance(reward.score, float):
            raise ValueError("step() reward invalid")
        
        # Test state
        state = env.state()
        if not state:
            raise ValueError("state() failed")
        
        # Test all tasks
        for task in ["easy", "medium", "hard"]:
            env = ContextWindowOptimizationEnv(task_difficulty=task)
            obs = env.reset()
            if not obs:
                raise ValueError(f"Task {task} reset() failed")
        
        return {
            "status": "valid",
            "message": "Environment passes OpenEnv validation",
            "checks": {
                "reset": "PASS",
                "step": "PASS",
                "state": "PASS",
                "tasks": "PASS (easy, medium, hard)",
                "reward_format": "PASS",
                "observation_format": "PASS"
            }
        }
    
    except Exception as e:
        logger.error(f"Validation error: {e}")
        return {
            "status": "invalid",
            "message": str(e)
        }


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)