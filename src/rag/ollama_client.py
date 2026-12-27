import requests


class OllamaClient:

    def __init__(
        self,
        model="llama3.2:3b",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")

    def check_connection(self):

        try:

            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )

            response.raise_for_status()

            return True

        except requests.RequestException:

            return False

    def list_models(self):

        response = requests.get(
            f"{self.base_url}/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        return [
            model["name"]
            for model in models
        ]

    def generate(
        self,
        prompt,
        system_prompt="",
        temperature=0.1
    ):

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": 8192,
                "num_predict": 1000
            }
        }

        try:

            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=300
            )

            response.raise_for_status()

            result = response.json()

            return result["message"]["content"]

        except requests.ConnectionError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Please start Ollama."
            ) from error

        except requests.Timeout as error:

            raise RuntimeError(
                "Ollama response timed out."
            ) from error

        except requests.HTTPError as error:

            raise RuntimeError(
                f"Ollama error: {response.text}"
            ) from error


def main():

    client = OllamaClient()

    if not client.check_connection():

        print("Ollama is not running.")
        return

    print("Ollama connected successfully!")

    models = client.list_models()

    print("\nInstalled models:")

    for model in models:
        print(model)

    if client.model not in models:

        print(
            "\nSelect one of your installed "
            "generation models in Streamlit."
        )

        return

    answer = client.generate(
        prompt="Explain artificial intelligence "
               "in three sentences."
    )

    print("\nGenerated answer:")
    print(answer)


if __name__ == "__main__":
    main()