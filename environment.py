"""
ContextWindowOptimizationEnv - OpenEnv Environment for Document Retrieval Optimization

Agent learns to select MINIMUM necessary documents from a knowledge base to answer queries,
optimizing for accuracy while minimizing token waste and inference costs.

This environment trains agents that reduce GPU token consumption in RAG systems.
"""

from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import random
from pydantic import BaseModel, Field
import numpy as np


# ============================================================================
# PYDANTIC MODELS - OpenEnv Spec Compliance
# ============================================================================

class Document(BaseModel):
    """Represents a single document in the knowledge base"""
    id: int = Field(..., description="Unique document ID")
    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content")
    relevance_score: float = Field(default=0.0, description="Ground truth relevance (0-1)")
    category: str = Field(default="general", description="Document category")
    token_count: int = Field(default=0, description="Approximate token count")


class Query(BaseModel):
    """Represents a user query"""
    id: int = Field(..., description="Query ID")
    text: str = Field(..., description="Query text")
    expected_answer: str = Field(..., description="Ground truth answer")
    required_documents: List[int] = Field(default_factory=list, description="IDs of documents needed to answer")
    difficulty: str = Field(default="easy", description="Task difficulty: easy, medium, hard")


class Observation(BaseModel):
    """OpenEnv: What the agent observes"""
    query: str = Field(..., description="Current query")
    available_documents: List[Dict[str, Any]] = Field(..., description="List of available documents with summaries")
    selected_documents: List[int] = Field(default_factory=list, description="Already selected document IDs")
    step_count: int = Field(default=0, description="Current step number")
    episode_info: str = Field(default="", description="Episode metadata")
    max_documents_needed: int = Field(default=5, description="Estimated max docs needed")


class Action(BaseModel):
    """OpenEnv: What the agent does"""
    selected_documents: List[int] = Field(..., description="IDs of documents to retrieve")
    reasoning: Optional[str] = Field(default=None, description="Agent's reasoning for selection")


class Reward(BaseModel):
    """OpenEnv: Feedback signal"""
    score: float = Field(..., description="Total reward (0.0-1.0)")
    accuracy: float = Field(..., description="Accuracy component (0.0-1.0)")
    efficiency: float = Field(..., description="Token efficiency component (0.0-1.0)")
    done: bool = Field(..., description="Is episode done?")
    info: Dict[str, Any] = Field(default_factory=dict, description="Additional info")


class State(BaseModel):
    """OpenEnv: Current environment state"""
    query_id: int = Field(..., description="Current query ID")
    selected_documents: List[int] = Field(..., description="Selected document IDs")
    total_tokens_used: int = Field(..., description="Total tokens in selected documents")
    total_reward: float = Field(..., description="Cumulative reward")
    step_count: int = Field(..., description="Steps taken")
    task_difficulty: str = Field(..., description="Current task difficulty")


# ============================================================================
# DATASET - Real-world scenarios
# ============================================================================

class DatasetGenerator:
    """Generate realistic Q&A scenarios with documents"""
    
    @staticmethod
    def create_easy_dataset() -> Tuple[List[Query], List[Document]]:
        """Simple QA with 20 documents - clear relevance"""
        documents = [
            Document(id=0, title="How to Reset Password", content="Click on 'Forgot Password' button on login page. Enter your email. Check your inbox for reset link. Click link and create new password.", category="account", token_count=35, relevance_score=1.0),
            Document(id=1, title="Account Security Best Practices", content="Use strong passwords. Enable 2FA. Don't share credentials. Review login activity regularly.", category="security", token_count=25, relevance_score=0.7),
            Document(id=2, title="Company History", content="Founded in 2010, our company has grown to serve millions. We focus on innovation and customer satisfaction.", category="general", token_count=30, relevance_score=0.1),
            Document(id=3, title="Password Requirements", content="Passwords must be 8+ chars, contain uppercase, lowercase, number, special char. No personal info allowed.", category="account", token_count=25, relevance_score=0.8),
            Document(id=4, title="API Documentation", content="Our REST API uses OAuth 2.0. Base URL: api.example.com. Rate limit: 1000 req/hour.", category="technical", token_count=30, relevance_score=0.0),
            Document(id=5, title="Email Settings", content="Configure email notifications in Settings > Notifications. Choose frequency: daily, weekly, or never.", category="settings", token_count=25, relevance_score=0.1),
            Document(id=6, title="Two-Factor Authentication Setup", content="Enable 2FA in Security settings. Scan QR with authenticator app. Save backup codes. Confirm setup.", category="security", token_count=35, relevance_score=0.5),
            Document(id=7, title="Billing FAQ", content="We accept credit cards, PayPal, bank transfer. Invoices emailed monthly. Cancel anytime.", category="billing", token_count=25, relevance_score=0.0),
            Document(id=8, title="Data Privacy Policy", content="We collect data to improve service. Data encrypted at rest. GDPR compliant. No third-party sharing.", category="legal", token_count=30, relevance_score=0.1),
            Document(id=9, title="Mobile App Download", content="Download from App Store or Google Play. Available for iOS and Android. Free to download.", category="general", token_count=20, relevance_score=0.0),
            Document(id=10, title="Contact Support", content="Email: support@example.com. Phone: 1-800-555-1234. Live chat 9am-5pm EST.", category="support", token_count=20, relevance_score=0.0),
            Document(id=11, title="Features Overview", content="Core features: user accounts, file storage, collaboration, analytics, integrations.", category="general", token_count=20, relevance_score=0.0),
            Document(id=12, title="Login Troubleshooting", content="Forgot password? Use reset link. Account locked? Wait 30min. Still stuck? Contact support.", category="support", token_count=25, relevance_score=0.6),
            Document(id=13, title="Profile Settings", content="Edit name, email, timezone, language in Profile section. Changes apply immediately.", category="settings", token_count=20, relevance_score=0.0),
            Document(id=14, title="Team Management", content="Invite members via Settings > Team. Assign roles: admin, editor, viewer. Remove members anytime.", category="collaboration", token_count=25, relevance_score=0.0),
            Document(id=15, title="Storage Limits", content="Free plan: 5GB. Pro plan: 1TB. Enterprise: custom. Upgrade anytime.", category="billing", token_count=20, relevance_score=0.0),
            Document(id=16, title="Integration Marketplace", content="Connect with 500+ apps. Zapier, IFTTT supported. API for custom integrations.", category="technical", token_count=20, relevance_score=0.0),
            Document(id=17, title="Keyboard Shortcuts", content="Ctrl+S: Save. Ctrl+Z: Undo. Ctrl+K: Command palette. Spacebar: Play.", category="general", token_count=20, relevance_score=0.0),
            Document(id=18, title="Dark Mode Settings", content="Toggle dark mode in Settings > Appearance. Auto mode available. Default on in beta.", category="settings", token_count=20, relevance_score=0.0),
            Document(id=19, title="Export Data", content="Export as CSV, JSON, or PDF. Go to Settings > Export. Data exports within 24 hours.", category="general", token_count=20, relevance_score=0.0),
        ]
        
        query = Query(
            id=0,
            text="How do I reset my password?",
            expected_answer="Click on 'Forgot Password' button on login page, enter your email, check inbox for reset link, click it, and create new password.",
            required_documents=[0, 3],
            difficulty="easy"
        )
        
        return [query], documents
    
    @staticmethod
    def create_medium_dataset() -> Tuple[List[Query], List[Document]]:
        """Multi-hop reasoning with 50 documents"""
        documents = []
        
        # Create 50 documents covering various topics
        topics = {
            "account": [
                Document(id=i, title=f"Account Topic {i}", content=f"This is about account management concept {i}.", 
                        category="account", token_count=20, relevance_score=random.random() * 0.3)
                for i in range(0, 10)
            ],
            "security": [
                Document(id=i, title=f"Security Topic {i}", content=f"Security best practice {i}.",
                        category="security", token_count=25, relevance_score=random.random() * 0.4)
                for i in range(10, 20)
            ],
            "billing": [
                Document(id=i, title=f"Billing Topic {i}", content=f"Billing and payment information {i}.",
                        category="billing", token_count=22, relevance_score=random.random() * 0.3)
                for i in range(20, 30)
            ],
            "technical": [
                Document(id=i, title=f"Technical Topic {i}", content=f"Technical documentation {i}.",
                        category="technical", token_count=30, relevance_score=random.random() * 0.2)
                for i in range(30, 40)
            ],
            "general": [
                Document(id=i, title=f"General Topic {i}", content=f"General information {i}.",
                        category="general", token_count=18, relevance_score=random.random() * 0.15)
                for i in range(40, 50)
            ]
        }
        
        for docs in topics.values():
            documents.extend(docs)
        
        query = Query(
            id=1,
            text="I want to upgrade my account and enable two-factor authentication for security. How do I do both?",
            expected_answer="First upgrade your billing plan. Then enable 2FA in Security settings by scanning QR code with authenticator app.",
            required_documents=[20, 10, 11],
            difficulty="medium"
        )
        
        return [query], documents
    
    @staticmethod
    def create_hard_dataset() -> Tuple[List[Query], List[Document]]:
        """Ambiguous query with 100 documents + noise"""
        documents = []
        
        # Create 100 documents with varied relevance
        for i in range(100):
            relevance = random.random()
            documents.append(Document(
                id=i,
                title=f"Document {i}",
                content=f"Content for document {i} with various information that may or may not be relevant.",
                category=random.choice(["account", "security", "billing", "technical", "general"]),
                token_count=random.randint(15, 50),
                relevance_score=relevance
            ))
        
        query = Query(
            id=2,
            text="I need to secure my account and manage my subscription but I'm not sure which documents have what I need.",
            expected_answer="You need documents covering account security settings and billing/subscription management.",
            required_documents=[random.randint(0, 50), random.randint(50, 100)],
            difficulty="hard"
        )
        
        return [query], documents


# ============================================================================
# MAIN ENVIRONMENT CLASS - OpenEnv Specification
# ============================================================================

class ContextWindowOptimizationEnv:
    """
    OpenEnv Environment: Context Window Optimization
    
    Agent learns to select minimum necessary documents from knowledge base
    to answer queries, optimizing for accuracy while minimizing token waste.
    
    Real-world application: RAG systems, customer support, document retrieval
    """
    
    def __init__(self, task_difficulty: str = "easy"):
        self.task_difficulty = task_difficulty
        self.current_query: Optional[Query] = None
        self.available_documents: List[Document] = []
        self.selected_documents: List[int] = []
        self.step_count = 0
        self.max_steps = 10
        self.total_reward = 0.0
        self.episode_done = False
        
        # Load dataset based on difficulty
        self._load_dataset()
    
    def _load_dataset(self):
        """Load appropriate dataset based on difficulty"""
        if self.task_difficulty == "easy":
            queries, docs = DatasetGenerator.create_easy_dataset()
        elif self.task_difficulty == "medium":
            queries, docs = DatasetGenerator.create_medium_dataset()
        else:
            queries, docs = DatasetGenerator.create_hard_dataset()
        
        self.all_queries = queries
        self.all_documents = docs
    
    def reset(self, task_id: Optional[str] = None) -> Observation:
        """
        OpenEnv: Reset environment and return initial observation
        
        Args:
            task_id: Optional task identifier (can be "easy", "medium", "hard")
        
        Returns:
            Observation: Initial state observation
        """
        if task_id:
            self.task_difficulty = task_id
            self._load_dataset()
        
        self.current_query = random.choice(self.all_queries)
        self.selected_documents = []
        self.step_count = 0
        self.total_reward = 0.0
        self.episode_done = False
        
        return self._get_observation()
    
    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        OpenEnv: Execute one step of the environment
        
        Args:
            action: Agent's action (which documents to select)
        
        Returns:
            Tuple of (observation, reward, done, info)
        """
        self.selected_documents = action.selected_documents
        self.step_count += 1
        
        # Calculate reward
        reward_obj = self._calculate_reward()
        
        # Check if episode is done
        self.episode_done = reward_obj.done or self.step_count >= self.max_steps
        
        # Accumulate reward
        self.total_reward += reward_obj.score
        
        observation = self._get_observation()
        
        return observation, reward_obj, self.episode_done, reward_obj.info
    
    def state(self) -> State:
        """
        OpenEnv: Return current environment state
        
        Returns:
            State: Complete current state
        """
        total_tokens = sum(
            doc.token_count for doc in self.available_documents 
            if doc.id in self.selected_documents
        )
        
        return State(
            query_id=self.current_query.id,
            selected_documents=self.selected_documents,
            total_tokens_used=total_tokens,
            total_reward=self.total_reward,
            step_count=self.step_count,
            task_difficulty=self.task_difficulty
        )
    
    def _get_observation(self) -> Observation:
        """Generate current observation for agent"""
        doc_summaries = []
        for doc in self.available_documents:
            doc_summaries.append({
                "id": doc.id,
                "title": doc.title,
                "category": doc.category,
                "tokens": doc.token_count,
                "preview": doc.content[:100] + "..."
            })
        
        return Observation(
            query=self.current_query.text,
            available_documents=doc_summaries,
            selected_documents=self.selected_documents,
            step_count=self.step_count,
            episode_info=f"Task: {self.task_difficulty}, Query ID: {self.current_query.id}",
            max_documents_needed=len(self.current_query.required_documents)
        )
    
    def _calculate_reward(self) -> Reward:
        """
        Calculate reward based on:
        1. Accuracy: Did agent select documents needed to answer query?
        2. Efficiency: Did agent minimize token waste?
        
        Reward formula: accuracy * (1 - token_waste_penalty)
        """
        if not self.selected_documents:
            return Reward(
                score=0.0,
                accuracy=0.0,
                efficiency=0.0,
                done=False,
                info={"error": "No documents selected"}
            )
        
        # Calculate accuracy (how many required docs were selected)
        required_set = set(self.current_query.required_documents)
        selected_set = set(self.selected_documents)
        
        # True positives: correctly selected required docs
        correct_selections = len(required_set & selected_set)
        # False positives: selected docs that weren't needed
        wrong_selections = len(selected_set - required_set)
        
        accuracy = 0.0
        if len(required_set) > 0:
            accuracy = correct_selections / len(required_set)
        
        # Penalize false positives
        if wrong_selections > 0:
            accuracy *= max(0, 1 - (wrong_selections * 0.1))
        
        # Calculate efficiency (minimize token waste)
        selected_tokens = sum(
            doc.token_count for doc in self.available_documents 
            if doc.id in self.selected_documents
        )
        
        # Ideal tokens needed (sum of required doc tokens)
        ideal_tokens = sum(
            doc.token_count for doc in self.available_documents 
            if doc.id in self.current_query.required_documents
        )
        
        efficiency = 1.0
        if selected_tokens > 0:
            efficiency = ideal_tokens / selected_tokens
            efficiency = min(1.0, efficiency)  # Cap at 1.0
        
        # Final score
        final_score = accuracy * efficiency
        final_score = max(0.0, min(1.0, final_score))  # Clamp to [0, 1]
        
        # Episode done when accuracy >= 0.8
        done = accuracy >= 0.8
        
        info = {
            "required_docs": self.current_query.required_documents,
            "selected_docs": self.selected_documents,
            "correct_selections": correct_selections,
            "wrong_selections": wrong_selections,
            "accuracy_component": accuracy,
            "efficiency_component": efficiency,
            "tokens_used": selected_tokens,
            "tokens_ideal": ideal_tokens
        }
        
        return Reward(
            score=final_score,
            accuracy=accuracy,
            efficiency=efficiency,
            done=done,
            info=info
        )


# Test the environment
if __name__ == "__main__":
    env = ContextWindowOptimizationEnv(task_difficulty="easy")
    obs = env.reset()
    print("Initial Observation:")
    print(json.dumps(obs.model_dump(), indent=2))
    
    # Test with sample action
    action = Action(selected_documents=[0, 3], reasoning="Selected main password reset doc and requirements")
    obs, reward, done, info = env.step(action)
    print("\nAfter Step:")
    print(f"Reward: {reward.score}")
    print(f"Done: {done}")
    print(f"Info: {info}")
    print(f"\nState:")
    print(json.dumps(env.state().model_dump(), indent=2))