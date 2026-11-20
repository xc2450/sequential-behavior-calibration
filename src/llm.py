"""Local LLM utilities (MLX): constrained label scoring and utterance generation."""
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

MODELS = {
    "qwen7b": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "qwen3b": "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "llama3b": "mlx-community/Llama-3.2-3B-Instruct-4bit",
}


class LM:
    def __init__(self, key):
        self.key = key
        self.model, self.tok = load(MODELS[key])

    def render(self, system, user, assistant_prefix=""):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + assistant_prefix

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    # ---- label scoring -------------------------------------------------------------
    def start_scoring(self, system, letters, assistant_prefix="Label:"):
        """Cache the KV state of the shared system prompt; letters are single-token codes."""
        a = self.encode(self.render(system, "item A", assistant_prefix))
        b = self.encode(self.render(system, "different item B", assistant_prefix))
        n = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) - 1
        self.prefix = a[:n]
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(self.prefix)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.system, self.ap = system, assistant_prefix
        self.letter_ids = {}
        for L in letters:
            ids = {t[0] for t in (self.encode(L), self.encode(" " + L)) if len(t) == 1}
            assert ids, L
            self.letter_ids[L] = sorted(ids)

    def score(self, user):
        toks = self.encode(self.render(self.system, user, self.ap))
        n = len(self.prefix)
        assert toks[:n] == self.prefix
        logits = self.model(mx.array(toks[n:])[None], cache=self.cache)[0, -1]
        trim_prompt_cache(self.cache, len(toks) - n)
        lp = mx.softmax(logits.astype(mx.float32))
        mass = {L: float(sum(lp[i].item() for i in ids)) for L, ids in self.letter_ids.items()}
        z = sum(mass.values())
        return {L: v / z for L, v in mass.items()}, z

    # ---- generation ----------------------------------------------------------------
    def generate(self, system, user, temp=0.8, top_p=0.95, max_tokens=90, seed=None):
        if seed is not None:
            mx.random.seed(seed)
        prompt = self.render(system, user)
        return generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens,
                        sampler=make_sampler(temp=temp, top_p=top_p), verbose=False)
