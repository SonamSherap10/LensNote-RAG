
from app.agent import ProductionAgent


def main():
    agent = ProductionAgent()

    result = agent.invoke(
        "Explain what vector embeddings are in simple terms."
    )

    print("\nResponse:")
    print(result["response"])

    print("\nModel used:")
    print(result["model_used"])

    print("\nError:")
    print(result["error"])


if __name__ == "__main__":
    main()
