# from fastapi import FastAPI
# from pydantic import BaseModel

# from inference import predict

# app = FastAPI(title="AI Search Model")


# class SearchRequest(BaseModel):
#     query: str


# @app.get("/")
# def root():
#     return {"status": "AI Search Model API is running"}


# @app.post("/api/ai-search/test")
# def test_search(request: SearchRequest):
#     result = predict(request.query)

#     return {
#         "intent": result["intent"],
#         "entities": result["entities_by_type"],
#     }


# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel

# from inference import predict

# app = FastAPI(title="AI Search Model")


# class SearchRequest(BaseModel):
#     query: str


# @app.get("/")
# def root():
#     return {
#         "status": "AI Search Model API is running"
#     }


# # @app.post("/api/ai-search/test")
# # def test_search(request: SearchRequest):
# #     query = request.query.strip()

# #     if not query:
# #         raise HTTPException(
# #             status_code=400,
# #             detail="Query cannot be empty"
# #         )

# #     result = predict(query)

# #     return {
# #         "intent": result["intent"],
# #         "entities": result["entities_by_type"],
# #     }
# @app.post("/api/ai-search/test")
# def test_search(request: SearchRequest):
#     query = request.query.strip()

#     if not query:
#         raise HTTPException(
#             status_code=400,
#             detail="Query cannot be empty"
#         )

#     result = predict(query)
#     entities = result["entities_by_type"]

#     salary_operator = None
#     query_lower = query.lower()

#     if "between" in query_lower:
#         salary_operator = "between"
#     elif "above" in query_lower or "over" in query_lower:
#         salary_operator = "above"
#     elif "below" in query_lower or "under" in query_lower:
#         salary_operator = "below"

#     response = {
#         "intent": result["intent"],
#         "entities": entities,
#     }

#     if salary_operator:
#         response["salary_operator"] = salary_operator

#     return response



from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import re

from inference import predict
from llm_intent import LLMIntentError, extract_intent

app = FastAPI(title="AI Search Model")


class SearchRequest(BaseModel):
    query: str


@app.get("/")
def root():
    return {
        "status": "AI Search Model API is running"
    }


@app.post("/api/ai-search/test")
def test_search(request: SearchRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    result = predict(query)
    entities = result["entities_by_type"]

    salary_operator = None
    query_lower = query.lower()

    if re.search(r"\bbetween\b", query_lower):
        salary_operator = "between"
    elif re.search(r"\babove\b|\bover\b", query_lower):
        salary_operator = "above"
    elif re.search(r"\bbelow\b|\bunder\b", query_lower):
        salary_operator = "below"

    response = {
        "intent": result["intent"],
        "entities": entities,
    }

    if salary_operator:
        response["salary_operator"] = salary_operator

    return response


# Plain def, not async def: FastAPI runs it in a worker thread, so the
# blocking Ollama call does not hold up other requests.
@app.post("/search")
def search(request: SearchRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    try:
        return extract_intent(query)
    except LLMIntentError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )