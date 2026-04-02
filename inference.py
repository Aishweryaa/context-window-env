"""
Baseline Inference Script for Context Window Optimization Environment

This script runs an LLM agent against the environment to establish baseline scores.
Uses OpenAI Client API for all LLM calls.

REQUIRED ENVIRONMENT VARIABLES:
- API_BASE_URL: Base URL for LLM API
- MODEL_NAME: Name of model to use
- HF_TOKEN: Hugging Face token (or API_KEY)
"""

import os
import sys
import json
import re
import time
from typing import List, Dict, Any, Optional
import textwrap

# Install dependencies if needed
try:
    from openai import OpenAI
except ImportError:
    print("Installing openai package...")
    os.system("pip install openai --break-system-packages -q")
    from openai import OpenAI

from environment import (
    ContextWindowOptimizationEnv, 
    Action,
    Observation,
    Reward
)

# ============================================================================
# Configuration
# ============================================================================

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-2-7b-chat-hf")

MAX_STEPS = 10
MAX_TOKENS = 500
TEMPERATURE = 0.3

DEBUG = True

# ============================================================================
# Agent Logic
# ============================================================================

class DocumentRetrievalAgent:
    """LLM-based agent that learns to select relevant documents"""
    
    def __init__(self, api_base_url: str, api_key: str, model_name: str):
        self.client = OpenAI(api_key=api_key, base_url=api_base_url)
        self.model_name = model_name
        self.conversation_history = []
    
    def select_documents(self, observation: Observation, task_difficulty: str) -> Action:
        """
        Use LLM to decide which documents to select.
        
        Returns Action with selected document IDs.
        """
        
        # Build prompt
        doc_list = "\n".join([
            f"- ID {doc['id']}: {doc['title']} ({doc['category']}, {doc['tokens']} tokens)"
            for doc in observation.available_documents[:15]  # Limit for readability
        ])
        
        prompt = f"""You are an agent optimizing document retrieval for RAG systems.

TASK: Select the MINIMUM documents needed to answer this query accurately.
GOAL: Balance accuracy with token efficiency (fewer tokens = lower costs).

Query: {observation.query}

Available Documents:
{doc_list}

Task Difficulty: {task_difficulty}
Current Step: {observation.step_count}/{MAX_STEPS}

Instructions:
1. Identify which documents are necessary to answer the query
2. Prefer documents with lower token counts when equally relevant
3. Return document IDs as a JSON array
4. Include 2-3 sentences explaining your reasoning

Respond ONLY with JSON in this format:
{{
  "selected_document_ids": [0, 3],
  "reasoning": "Selected documents 0 and 3 because they contain the core password reset process and requirements."
}}"""
        
        try:
            response = self.client.messages.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE
            )
            
            response_text = response.content[0].text if response.content else ""
            
            if DEBUG:
                print(f"\n[Agent Response] {response_text[:200]}...")
            
            # Parse JSON response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                selected_ids = parsed.get("selected_document_ids", [])
                reasoning = parsed.get("reasoning", "")
                
                return Action(
                    selected_documents=selected_ids,
                    reasoning=reasoning
                )
        
        except Exception as e:
            print(f"Error calling LLM: {e}")
            # Fallback: select first few documents
            return Action(
                selected_documents=[0, 1],
                reasoning="Fallback selection due to API error"
            )
        
        # Fallback
        return Action(
            selected_documents=[0],
            reasoning="Unable to parse LLM response"
        )


# ============================================================================
# Evaluation Loop
# ============================================================================

def evaluate_task(env: ContextWindowOptimizationEnv, agent: DocumentRetrievalAgent, 
                  task_difficulty: str, num_episodes: int = 3) -> Dict[str, Any]:
    """
    Run multiple episodes on a specific task and collect metrics.
    
    Args:
        env: Environment instance
        agent: Agent instance
        task_difficulty: "easy", "medium", or "hard"
        num_episodes: Number of episodes to run
    
    Returns:
        Dictionary with metrics
    """
    
    print(f"\n{'='*60}")
    print(f"Evaluating Task: {task_difficulty.upper()}")
    print(f"{'='*60}")
    
    episode_rewards = []
    episode_accuracies = []
    episode_efficiencies = []
    
    for episode_id in range(num_episodes):
        print(f"\n[Episode {episode_id + 1}/{num_episodes}]")
        
        obs = env.reset(task_id=task_difficulty)
        episode_reward = 0.0
        episode_done = False
        step = 0
        
        while not episode_done and step < MAX_STEPS:
            # Agent selects documents
            action = agent.select_documents(obs, task_difficulty)
            
            # Environment step
            obs, reward, done, info = env.step(action)
            episode_reward += reward.score
            
            print(f"  Step {step + 1}: Reward={reward.score:.3f}, Accuracy={reward.accuracy:.3f}, Efficiency={reward.efficiency:.3f}")
            print(f"    Selected: {action.selected_documents}")
            print(f"    Info: {info.get('correct_selections', 0)}/{len(env.current_query.required_documents)} correct")
            
            episode_done = done
            step += 1
        
        episode_rewards.append(episode_reward / max(1, step))
        episode_accuracies.append(info.get('accuracy_component', 0))
        episode_efficiencies.append(info.get('efficiency_component', 0))
        
        print(f"  Episode Reward: {episode_reward / max(1, step):.3f}")
    
    # Calculate statistics
    avg_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0.0
    avg_accuracy = sum(episode_accuracies) / len(episode_accuracies) if episode_accuracies else 0.0
    avg_efficiency = sum(episode_efficiencies) / len(episode_efficiencies) if episode_efficiencies else 0.0
    
    return {
        "task": task_difficulty,
        "num_episodes": num_episodes,
        "avg_reward": avg_reward,
        "avg_accuracy": avg_accuracy,
        "avg_efficiency": avg_efficiency,
        "episode_rewards": episode_rewards
    }


def main():
    """Main evaluation script"""
    
    print("\n" + "="*60)
    print("CONTEXT WINDOW OPTIMIZATION ENVIRONMENT")
    print("Baseline Inference Script")
    print("="*60)
    
    # Verify API configuration
    if not API_KEY:
        print("ERROR: API_KEY or HF_TOKEN not set")
        sys.exit(1)
    
    print(f"\nConfiguration:")
    print(f"  API Base URL: {API_BASE_URL}")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Max Steps: {MAX_STEPS}")
    print(f"  Temperature: {TEMPERATURE}")
    
    # Initialize
    agent = DocumentRetrievalAgent(API_BASE_URL, API_KEY, MODEL_NAME)
    env = ContextWindowOptimizationEnv()
    
    # Evaluate each task
    results = {}
    tasks = ["easy", "medium", "hard"]
    
    for task in tasks:
        try:
            task_result = evaluate_task(env, agent, task, num_episodes=2)
            results[task] = task_result
        except Exception as e:
            print(f"ERROR evaluating {task}: {e}")
            results[task] = {"error": str(e)}
    
    # Print summary
    print("\n" + "="*60)
    print("BASELINE RESULTS SUMMARY")
    print("="*60)
    
    overall_rewards = []
    for task in tasks:
        if "error" not in results[task]:
            task_data = results[task]
            avg_reward = task_data["avg_reward"]
            overall_rewards.append(avg_reward)
            
            print(f"\n{task.upper()}:")
            print(f"  Average Reward: {avg_reward:.3f}")
            print(f"  Average Accuracy: {task_data['avg_accuracy']:.3f}")
            print(f"  Average Efficiency: {task_data['avg_efficiency']:.3f}")
        else:
            print(f"\n{task.upper()}: ERROR - {results[task]['error']}")
    
    # Overall score
    if overall_rewards:
        overall_score = sum(overall_rewards) / len(overall_rewards)
        print(f"\nOVERALL BASELINE SCORE: {overall_score:.3f}")
    
    # Save results
    with open("baseline_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to baseline_results.json")
    
    return 0 if overall_rewards else 1


if __name__ == "__main__":
    sys.exit(main())