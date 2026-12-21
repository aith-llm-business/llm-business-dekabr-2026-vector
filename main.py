import argparse, json
from src.context import assemble

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    a = p.parse_args()
    print(json.dumps(assemble(a.question), ensure_ascii=False, indent=2))
