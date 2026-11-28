from dotenv import load_dotenv
import os

load_dotenv()

def main():
    print("Hello from ai-course!")
    print(os.environ
    .get("OPENAI_API_KEY")  
    )
    print(os.environ
    .get("ANTHROPIC_API_KEY")
    )


if __name__ == "__main__":
    main()
