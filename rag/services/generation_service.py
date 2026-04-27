import google.generativeai as genai

from rag.config import Settings


class GenerationService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        if settings.gemini_api_key:
            genai.configure(api_key=settings.gemini_api_key)
            self._model = genai.GenerativeModel(settings.gemini_model_name)

    def is_configured(self) -> bool:
        return self._model is not None

    def generate_answer(self, query: str, context: list[str], max_tokens: int = 512) -> str:
        if not self._model:
            raise RuntimeError("Gemini is not configured. Set GEMINI_API_KEY.")

        context_text = "\n\n".join([f"- {chunk}" for chunk in context])
        prompt = f"""Based on the following context, answer the user's question in English. 
If the context does not contain relevant information, say so clearly.

Context:
{context_text}

Question: {query}

Answer:"""

        try:
            response = self._model.generate_content(prompt, generation_config=genai.types.GenerationConfig(max_output_tokens=max_tokens))
            return response.text
        except Exception as e:
            raise RuntimeError(f"Gemini generation failed: {e}")
