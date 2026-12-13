from config.runtime import *
from config.context import strip_model_markup

class Manager:
    def __init__(self):
        self.url        = P.manager_url
        self.api_key    = P.api_key
        self.model      = P.manager_model
        self.max_steps  = P.max_steps
        self.temp       = 0.0
        self.max_tokens = max(200, 64 * P.max_steps)
        self.think      = False
        self.timeout    = P.llm_timeout
        self.client     = OpenAI(base_url=self.url, api_key=self.api_key, timeout=self.timeout)

    def plan(self, goal: str, registry: dict) -> list[tuple[str, str]]:
        caps = "\n".join(f"- {k}: {v['desc'] if isinstance(v, dict) else v}" for k, v in registry.items())
        sys_p = (
            f"Today: {time.strftime('%Y-%m-%d')}.\nPlan the minimal 1 to {self.max_steps} sequential steps using ONLY these capabilities:\n{caps}\n"
            "Rules:\n"
            "- Use 1 step whenever one capability suffices.\n"
            "- NEVER use LOGIC for math, formulas, extraction, or non-YES/NO steps.\n"
            "- NEVER use PYTHON for web lookups, real-world facts, or summaries; use VERIFY for single binary factual claims or RESEARCH for open facts.\n"
            "- When a goal needs web facts AND math/conversion/comparison, use RESEARCH then PYTHON (or LOGIC for a binary check on looked-up facts).\n"
            "- For compound binary claims (A and B / A or B), verify each claim in its own VERIFY step, then combine with LOGIC.\n"
            "- If JSON/table output is requested, finish with PYTHON.\n"
            + ("- Prefer attached local resources over web search: use DOCS for attached documents (pair DOCS -> LOGIC or DOCS -> PYTHON when needed) and PYTHON with load_table(...) for attached tables.\n" if ("DOCS" in registry or "Attached local resources" in goal) else "")
            + "Output ONLY lines formatted as: CAPABILITY | instruction"
        )
        opts = model_options(self.url, self.think)
        if "extra_body" in opts:
            caps_g = " | ".join(f'"{k}"' for k in sorted(registry))
            opt = ' ("\\n" step)?' * (self.max_steps - 1)
            opts = {**opts, "extra_body": {**opts["extra_body"], "grammar": f'root ::= step{opt}\nstep ::= ({caps_g}) " | " [^ \\t\\n][^\\n]*'}}
        try:
            res = complete(self.client, "plan", 
                model=self.model, messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": goal}],
                temperature=self.temp, max_tokens=max(self.max_tokens, 64 * self.max_steps), **opts,)
            raw = strip_model_markup(first_choice(res).message.content or "")
            steps = []
            for line in raw.splitlines():
                line = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", line.strip())
                if not line:
                    continue
                if "|" not in line:
                    raise ValueError("Malformed plan")
                cap, task = [p.strip() for p in line.split("|", 1)]
                cap = cap.strip("*` ").upper()
                if cap not in registry or not task:
                    raise ValueError("Plan contains an unavailable capability or empty task")
                steps.append((cap, task))
            if not 1 <= len(steps) <= self.max_steps:
                raise ValueError("Invalid number of plan steps")
            return steps
        except APIError as e:
            raise ValueError("Planning model request failed") from e
