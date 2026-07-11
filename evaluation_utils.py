import time

from tqdm.auto import tqdm
from rag_helper import RAGBase
import json
from pydantic import ValidationError


def calc_price(usage, model="llama-3.3-70b-versatile"):
    prices = {
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    }
    rate = prices[model]

    input_cost = (usage.prompt_tokens / 1_000_000) * rate["input"]
    output_cost = (usage.completion_tokens / 1_000_000) * rate["output"]
    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
    }


def calc_total_price(usages, model="llama-3.3-70b-versatile"):
    total_cost = 0.0

    for usage in usages:
        cost = calc_price(usage, model=model)
        total_cost = total_cost + cost["total_cost"]

    return total_cost


def llm_structured(client, system_prompt, user_prompt, schema, model="llama-3.3-70b-versatile"):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0
    )

    result = schema.model_validate_json(response.choices[0].message.content)
    usage = response.usage

    return result, usage


def llm_structured_retry(client, system_prompt, user_prompt, schema, model="llama-3.3-70b-versatile", retries=3):
    last_error = None

    for attempt in range(retries):
        try:
            return llm_structured(client, system_prompt, user_prompt, schema, model=model)
        except (ValidationError, json.JSONDecodeError) as e:
            last_error = e
            continue

    raise last_error


class RAGWithUsage(RAGBase):

    def __init__(self, *args, model="llama-3.3-70b-versatile", **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
        self.usages = []
        self.last_usage = None

    def reset_usage(self):
        self.usages = []
        self.last_usage = None

    def search(self, query, num_results=5):
        boost_dict = {"question": 1.0, "answer": 2.0, "section": 0.1}
        filter_dict = {"course": self.course}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def llm(self, prompt):
        messages = [
            {
                "role": "system",
                "content": self.instructions
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0
        )

        self.last_usage = response.usage
        self.usages.append(response.usage)

        return response.choices[0].message.content

    def total_cost(self):
        return calc_total_price(self.usages, model=self.model)


def map_progress(pool, seq, f):
    results = []

    with tqdm(total=len(seq)) as progress:
        futures = []

        for el in seq:
            future = pool.submit(f, el)
            future.add_done_callback(lambda p: progress.update())
            futures.append(future)

        for future in futures:
            result = future.result()
            results.append(result)

    return results