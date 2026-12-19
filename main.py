from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

REQUIRED_DIRECTORIES = [
    "data",
    "ingestion",
    "ml",
    "rag",
    "llm",
    "api",
    "database",
    "frontend",
    "tests",
]

def main():
    print("=" * 45)
    print("          TRACELENS INITIALIZED")
    print("=" * 45)
    
    print(f"\nPython version: {sys.version.split()[0]}")
    print(f"\nProject location: {PROJECT_ROOT}")
    
    print("\nChecking project structure...")
    
    missing = []
    
    for directory in REQUIRED_DIRECTORIES:
        path = PROJECT_ROOT / directory
        
        if path.is_dir():
            print(f"[OK] {directory}")
        else:
                    print(f"[MISSING] {directory}")
                    missing.append(directory)
        
    if missing:
                     print("\nProject setup is incomplete.")
                     return 1
             
    print("\nAll project directories verified.")
    print("TraceLens setup successful!")
             
    return 0
             
             
    if __name__ == "__main__":
        raise SystemExit(main())        