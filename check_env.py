"""ai-sec — AI engineering sandbox. Começa a construir a partir daqui."""

from dotenv import load_dotenv

load_dotenv()  # carrega as chaves do .env (OpenAI / Anthropic / LangSmith / Tavily)


def main() -> None:
    print("ai-sec pronto — .env carregado. Bora construir.")


if __name__ == "__main__":
    main()
