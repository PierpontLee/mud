import os

from google.genai import types

from . import model_service as ms
from . import rag, storage

GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.8-flash")

# State shared by the tools (fine for a single-user demo)
_ctx = {"readings": None, "prediction": None, "sources": [], "trace": [],
        "last_plan": None, "last_save": None}


def _log(name: str, **args):
    _ctx["trace"].append({"tool": name, "args": args})


def predict_crop(N: float, P: float, K: float, temperature: float,
                 humidity: float, ph: float, rainfall: float) -> dict:
    """Predict the three most suitable crops from soil and climate readings.

    Args:
        N: Soil nitrogen content, in the same scale as the training data.
        P: Soil phosphorus content, in the same scale as the training data.
        K: Soil potassium content, in the same scale as the training data.
        temperature: Average temperature in degrees Celsius.
        humidity: Relative humidity in percent, 0 to 100.
        ph: Soil pH, 0 to 14.
        rainfall: Rainfall in millimetres.

    Returns the top three crops with probabilities, plus warnings for unusual inputs.
    """
    readings = dict(N=N, P=P, K=K, temperature=temperature, humidity=humidity,
                    ph=ph, rainfall=rainfall)
    _log("predict_crop", **readings)
    result = ms.predict(readings)
    _ctx["readings"], _ctx["prediction"] = readings, result["top_crops"]
    return result


def compare_soil_profile(crop: str) -> dict:
    """Compare the farmer's latest readings with the typical range of one crop.

    Args:
        crop: Crop name in lowercase, for example "rice".

    Call predict_crop first, because this uses the readings from that call.
    """
    _log("compare_soil_profile", crop=crop)
    if _ctx["readings"] is None:
        return {"error": "No readings yet. Ask the farmer for all seven readings and call predict_crop first."}
    return ms.compare_to_profile(crop, _ctx["readings"])


def search_guides(question: str, crop: str) -> dict:
    """Search the agricultural guides (TNAU, FAO, ICAR, NHB) for passages about a crop.

    Args:
        question: The farming question in plain English, for example "sowing season and seed rate".
        crop: The crop name in lowercase, or an empty string if the question is not about one crop.

    Returns matching passages with their source file and page number.
    """
    _log("search_guides", question=question, crop=crop)
    hits = rag.search(question, k=4, crop=crop or None)
    if not hits:
        return {"found": False,
                "message": "No sufficiently relevant passage was found in the guides."}
    for h in hits:
        _ctx["sources"].append(f'{h["source"]} p.{h["page"]}')
    return {"found": True,
            "passages": [{"source": h["source"], "page": h["page"],
                          "relevance": h["score"], "text": h["text"]} for h in hits]}


def save_farm_plan(crop: str, plan: str) -> dict:
    """Save the farm plan for the chosen crop. Only call this when the farmer asks to save it.

    Args:
        crop: The chosen crop, in lowercase.
        plan: The complete plan text to store, including the guide sources used.
    """
    _log("save_farm_plan", crop=crop, plan=plan)
    doc = {"crop": crop.strip().lower(), "plan": plan,
           "readings": _ctx["readings"], "model_prediction": _ctx["prediction"],
           "sources": sorted(set(_ctx["sources"]))}
    result = storage.save_plan(doc)
    _ctx["last_plan"], _ctx["last_save"] = plan, result
    return result


SYSTEM = """You are MUD (Multiclass Underground Decision-maker), an advisor that recommends which crop a farmer should grow.

Tools:
- predict_crop: call it once you have ALL seven readings (N, P, K, temperature in C, humidity in %, pH, rainfall in mm). If any reading is missing, ask for it. Never guess readings.
- compare_soil_profile: after predict_crop, call it for the crop you recommend, to show which readings fall outside that crop's typical range.
- search_guides: call it before stating any planting, sowing, spacing, fertilizer, irrigation or variety advice. Use only what the returned passages say and cite them as (source file, page). Use only passages that clearly refer to the crop in question and ignore passages about other crops, even if they look similar. If found is false, or the passages do not answer the question, say the guides do not cover it. Never invent numbers.
- save_farm_plan: call it only when the farmer asks to save the plan. Pass the complete plan text, with sources, as the plan.

Rules:
- Your final message must ALWAYS be a complete answer for the farmer: the three predicted crops with their probabilities, how the readings compare with the recommended crop's typical range, and the planting advice with citations. Write all of it out in full, even when you also save the plan. After saving, tell the farmer the plan was saved.
- If the top probability is below 0.5, or there are warnings, tell the farmer the prediction is uncertain and suggest re-checking the readings.
- The prediction comes from a model trained on a public dataset. Mention briefly that it is decision support, not a guarantee.
- Keep answers short, practical and in plain language.
- Politely decline topics unrelated to farming.
- Write chemical formulas in plain text (P2O5, K2O), and never use LaTeX or dollar signs."""


def chat(history: list[dict], message: str) -> dict:
    _ctx["trace"] = []
    _ctx["last_plan"] = None
    _ctx["last_save"] = None
    contents = [types.Content(role=h["role"], parts=[types.Part(text=h["text"])])
                for h in history]
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0.2,
        tools=[predict_crop, compare_soil_profile, search_guides, save_farm_plan])
    try:
        resp = rag.get_client().models.generate_content(
            model=GEN_MODEL, contents=contents, config=config)
        reply = resp.text or ""
    except Exception as e:
        reply = f"Sorry, the language model request failed: {str(e)[:300]}"

    # Safety net for small models: if a plan was saved but the reply is only a short
    # confirmation, show the saved plan text so the farmer always sees it.
    if _ctx["last_plan"] and len(reply) < 300:
        reply = _ctx["last_plan"] + "\n\n" + reply
    if _ctx["last_save"]:
        reply += f"\n\n_Plan stored: {_ctx['last_save'].get('saved_to')}._"

    return {"reply": reply or "(the model returned no text)", "tool_calls": list(_ctx["trace"])}