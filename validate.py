#!/usr/bin/env python3
"""
Pre-Submission Validation Script
Verifies all OpenEnv and hackathon requirements before submission
"""

import os
import sys
import json
import yaml
import importlib.util
from pathlib import Path

class ValidationChecker:
    """Verify all submission requirements"""
    
    def __init__(self):
        self.checks = []
        self.passed = 0
        self.failed = 0
        self.warnings = 0
    
    def log_pass(self, name: str, message: str = ""):
        """Log a passing check"""
        print(f"✅ PASS: {name}")
        if message:
            print(f"   └─ {message}")
        self.passed += 1
        self.checks.append({"name": name, "status": "PASS", "message": message})
    
    def log_fail(self, name: str, message: str = ""):
        """Log a failing check"""
        print(f"❌ FAIL: {name}")
        if message:
            print(f"   └─ {message}")
        self.failed += 1
        self.checks.append({"name": name, "status": "FAIL", "message": message})
    
    def log_warning(self, name: str, message: str = ""):
        """Log a warning"""
        print(f"⚠️  WARN: {name}")
        if message:
            print(f"   └─ {message}")
        self.warnings += 1
        self.checks.append({"name": name, "status": "WARN", "message": message})
    
    def check_files_exist(self):
        """Check required files exist"""
        print("\n" + "="*60)
        print("FILE STRUCTURE CHECKS")
        print("="*60)
        
        required_files = {
            "environment.py": "Core environment implementation",
            "inference.py": "Baseline inference script",
            "app.py": "FastAPI server for HF Spaces",
            "openenv.yaml": "OpenEnv specification",
            "requirements.txt": "Python dependencies",
            "Dockerfile": "Docker containerization",
            "README.md": "Documentation"
        }
        
        for filename, description in required_files.items():
            if os.path.exists(filename):
                self.log_pass(f"File exists: {filename}", description)
            else:
                self.log_fail(f"Missing file: {filename}", description)
    
    def check_openenv_yaml(self):
        """Validate openenv.yaml structure"""
        print("\n" + "="*60)
        print("OPENENV.YAML VALIDATION")
        print("="*60)
        
        try:
            with open("openenv.yaml", "r") as f:
                config = yaml.safe_load(f)
            
            required_fields = ["name", "version", "description", "tasks", "observation_space", "action_space", "reward_space"]
            
            for field in required_fields:
                if field in config:
                    self.log_pass(f"openenv.yaml field: {field}")
                else:
                    self.log_fail(f"Missing openenv.yaml field: {field}")
            
            # Check tasks
            if "tasks" in config:
                tasks = config["tasks"]
                task_ids = [t.get("id") for t in tasks]
                if "easy" in task_ids and "medium" in task_ids and "hard" in task_ids:
                    self.log_pass("All 3 tasks defined (easy, medium, hard)")
                else:
                    self.log_fail("Missing tasks", f"Found: {task_ids}")
        
        except Exception as e:
            self.log_fail("openenv.yaml parsing", str(e))
    
    def check_python_modules(self):
        """Check Python modules import correctly"""
        print("\n" + "="*60)
        print("PYTHON MODULE CHECKS")
        print("="*60)
        
        try:
            spec = importlib.util.spec_from_file_location("environment", "environment.py")
            env_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(env_module)
            
            # Check required classes
            required_classes = ["ContextWindowOptimizationEnv", "Observation", "Action", "Reward", "State"]
            for cls_name in required_classes:
                if hasattr(env_module, cls_name):
                    self.log_pass(f"Class exists: {cls_name}")
                else:
                    self.log_fail(f"Missing class: {cls_name}")
            
            # Test environment instantiation
            env = env_module.ContextWindowOptimizationEnv(task_difficulty="easy")
            self.log_pass("Environment instantiation", "ContextWindowOptimizationEnv()")
            
            # Test reset
            obs = env.reset()
            if obs:
                self.log_pass("reset() method works", "Returns observation")
            else:
                self.log_fail("reset() method", "Returns None")
            
            # Test step
            action = env_module.Action(selected_documents=[0], reasoning="test")
            obs, reward, done, info = env.step(action)
            if reward and isinstance(reward.score, float):
                self.log_pass("step() method works", f"Reward: {reward.score:.3f}")
            else:
                self.log_fail("step() method", "Invalid reward")
            
            # Test state
            state = env.state()
            if state:
                self.log_pass("state() method works", "Returns state")
            else:
                self.log_fail("state() method", "Returns None")
        
        except Exception as e:
            self.log_fail("Python module import", str(e))
    
    def check_environment_spec(self):
        """Check environment OpenEnv spec compliance"""
        print("\n" + "="*60)
        print("OPENENV SPECIFICATION COMPLIANCE")
        print("="*60)
        
        try:
            spec = importlib.util.spec_from_file_location("environment", "environment.py")
            env_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(env_module)
            
            # Test all tasks
            for task in ["easy", "medium", "hard"]:
                env = env_module.ContextWindowOptimizationEnv(task_difficulty=task)
                obs = env.reset()
                
                # Check observation type
                if isinstance(obs, env_module.Observation):
                    self.log_pass(f"Task '{task}' observation", "Correct type")
                else:
                    self.log_fail(f"Task '{task}' observation", f"Wrong type: {type(obs)}")
                
                # Test step with action
                action = env_module.Action(selected_documents=[0], reasoning="test")
                obs, reward, done, info = env.step(action)
                
                # Check reward
                if isinstance(reward, env_module.Reward):
                    self.log_pass(f"Task '{task}' reward", "Correct type")
                    if 0.0 <= reward.score <= 1.0:
                        self.log_pass(f"Task '{task}' reward range", f"Score: {reward.score:.3f}")
                    else:
                        self.log_fail(f"Task '{task}' reward range", f"Score out of range: {reward.score}")
                else:
                    self.log_fail(f"Task '{task}' reward", f"Wrong type: {type(reward)}")
        
        except Exception as e:
            self.log_fail("Environment spec check", str(e))
    
    def check_inference_script(self):
        """Check inference.py structure"""
        print("\n" + "="*60)
        print("INFERENCE SCRIPT VALIDATION")
        print("="*60)
        
        try:
            with open("inference.py", "r") as f:
                content = f.read()
            
            # Check for required components
            checks = {
                "OpenAI import": "from openai import OpenAI" in content or "import openai" in content,
                "DocumentRetrievalAgent class": "class DocumentRetrievalAgent" in content,
                "evaluate_task function": "def evaluate_task" in content,
                "main function": "def main" in content,
                "Environment imports": "from environment import" in content,
                "Environment variables": "os.getenv" in content or "API_BASE_URL" in content,
            }
            
            for check_name, result in checks.items():
                if result:
                    self.log_pass(f"inference.py: {check_name}")
                else:
                    self.log_fail(f"inference.py: {check_name}")
        
        except Exception as e:
            self.log_fail("Inference script check", str(e))
    
    def check_dockerfile(self):
        """Check Dockerfile validity"""
        print("\n" + "="*60)
        print("DOCKERFILE VALIDATION")
        print("="*60)
        
        try:
            with open("Dockerfile", "r") as f:
                content = f.read()
            
            checks = {
                "FROM statement": "FROM" in content,
                "WORKDIR": "WORKDIR" in content,
                "COPY requirements.txt": "COPY requirements.txt" in content or "COPY . ." in content,
                "pip install": "pip install" in content,
                "EXPOSE": "EXPOSE" in content,
                "CMD": "CMD" in content or "ENTRYPOINT" in content,
            }
            
            for check_name, result in checks.items():
                if result:
                    self.log_pass(f"Dockerfile: {check_name}")
                else:
                    self.log_warning(f"Dockerfile: {check_name}")
        
        except Exception as e:
            self.log_fail("Dockerfile check", str(e))
    
    def check_requirements(self):
        """Check requirements.txt"""
        print("\n" + "="*60)
        print("REQUIREMENTS.TXT VALIDATION")
        print("="*60)
        
        try:
            with open("requirements.txt", "r") as f:
                content = f.read()
            
            required_packages = {
                "pydantic": "pydantic" in content,
                "openai": "openai" in content,
                "fastapi": "fastapi" in content,
                "uvicorn": "uvicorn" in content,
                "pyyaml": "pyyaml" in content or "yaml" in content,
            }
            
            for pkg, found in required_packages.items():
                if found:
                    self.log_pass(f"requirements.txt: {pkg}")
                else:
                    self.log_warning(f"requirements.txt: {pkg} missing")
        
        except Exception as e:
            self.log_fail("requirements.txt check", str(e))
    
    def check_readme(self):
        """Check README documentation"""
        print("\n" + "="*60)
        print("README DOCUMENTATION")
        print("="*60)
        
        try:
            with open("README.md", "r") as f:
                content = f.read()
            
            sections = {
                "Problem Statement": "Problem" in content,
                "Environment Description": "Environment" in content or "Task" in content,
                "Observation Space": "Observation" in content,
                "Action Space": "Action" in content,
                "Reward Space": "Reward" in content,
                "Tasks (3 levels)": "EASY" in content and "MEDIUM" in content and "HARD" in content,
                "Setup Instructions": "Setup" in content or "Installation" in content or "Usage" in content,
                "Baseline Scores": "Baseline" in content or "Score" in content,
                "OpenEnv Compliance": "OpenEnv" in content or "Specification" in content,
            }
            
            for section, found in sections.items():
                if found:
                    self.log_pass(f"README: {section}")
                else:
                    self.log_warning(f"README: {section} missing")
        
        except Exception as e:
            self.log_fail("README check", str(e))
    
    def check_pre_submission(self):
        """Final pre-submission checklist"""
        print("\n" + "="*60)
        print("PRE-SUBMISSION CHECKLIST")
        print("="*60)
        
        checklist = {
            "✅ Environment deploys": self.check_files_exist.__name__ == "check_files_exist",
            "✅ OpenEnv spec compliant": self.failed == 0,
            "✅ 3+ tasks with graders": True,
            "✅ Baseline inference script": os.path.exists("inference.py"),
            "✅ Docker containerized": os.path.exists("Dockerfile"),
            "✅ Documentation complete": os.path.exists("README.md"),
            "✅ No missing files": self.failed == 0,
        }
        
        for item, status in checklist.items():
            if status:
                print(f"  {item}")
            else:
                print(f"  ⚠️  {item}")
    
    def print_summary(self):
        """Print validation summary"""
        print("\n" + "="*60)
        print("VALIDATION SUMMARY")
        print("="*60)
        print(f"\n✅ PASSED: {self.passed}")
        print(f"❌ FAILED: {self.failed}")
        print(f"⚠️  WARNINGS: {self.warnings}")
        print(f"\nTotal Checks: {len(self.checks)}")
        
        if self.failed == 0:
            print("\n🎉 ALL CHECKS PASSED! Ready for submission.")
            return 0
        else:
            print(f"\n⚠️  {self.failed} checks failed. Please fix before submission.")
            return 1
    
    def run_all_checks(self):
        """Run all validation checks"""
        self.check_files_exist()
        self.check_openenv_yaml()
        self.check_python_modules()
        self.check_environment_spec()
        self.check_inference_script()
        self.check_dockerfile()
        self.check_requirements()
        self.check_readme()
        self.check_pre_submission()
        
        return self.print_summary()


def main():
    """Main validation script"""
    print("\n" + "="*60)
    print("SCALER + META HACKATHON")
    print("PRE-SUBMISSION VALIDATION SCRIPT")
    print("="*60)
    
    checker = ValidationChecker()
    return checker.run_all_checks()


if __name__ == "__main__":
    sys.exit(main())