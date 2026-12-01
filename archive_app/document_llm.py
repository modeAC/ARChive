import json
from pathlib import Path

from config import config


def local_chat_model():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.served_model,
        base_url=config.chat_base_url,
        api_key="local",
        temperature=config.temperature,
        max_tokens=config.chat_max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": config.enable_thinking}},
    )


class DocumentLLM:
    def __init__(self, model_id=config.mlx_model):
        self.model_id = model_id
        self.model = None

    def chat(self, message, *, system, history=None, max_tokens=config.direct_max_tokens):
        """Append the completed turn to history when the caller supplies a list."""
        from mlx_lm import generate, load

        if self.model is None:
            self.model, self.tokenizer = load(self.model_id)

        turn = {"role": "user", "content": message}
        messages = [{"role": "system", "content": system}, *(history or []), turn]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=config.enable_thinking,
        )
        if len(prompt) + max_tokens > self.model.args.max_position_embeddings:
            raise ValueError(
                "Context is too long. Select fewer passages or start a new conversation."
            )

        answer = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens).strip()
        if history is not None:
            history.extend([turn, {"role": "assistant", "content": answer}])
        return answer


if __name__ == "__main__":
    llm = DocumentLLM()
    path = Path("manual-chat.json")
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    message = "Коли замінити фільтр?" if history else "Фільтр потрібно замінити 12 травня."
    answer = llm.chat(message, system="Відповідай українською.", history=history)
    print(answer)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
