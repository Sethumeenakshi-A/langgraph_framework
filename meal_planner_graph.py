"""
Simple LangGraph Meal Planner

Run command:
        python meal_planner_graph.py

Graph flow:

START
    |
understand_userquery
    |
    +--> suggest_breakfast ----+
    |                          |
    +--> suggest_lunch --------+--> pick_meal --> (conditional)
    |                          |                     /        \
    +--> suggest_dinner -------+                 quick      elaborate
                                                                                                        |          |
                                                                                            quick_recipe  elaborate_recipe
                                                                                                        |          |
                                                                                                     END        END
"""

import operator
import sys
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class MealPlannerState(BaseModel):
    user_query: str = ""
    available_ingredients: str = ""
    dietary_preference: str = ""
    time_of_day: str = ""

    breakfast_recipe: str = ""
    lunch_recipe: str = ""
    dinner_recipe: str = ""

    selected_meal: str = ""
    selected_recipe: str = ""
    selected_minutes: int = 0
    final_recipe: str = ""

    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)


def _extract_value(text: str, key: str) -> str:
    for line in text.splitlines():
        if line.lower().startswith(key.lower() + ":"):
            return line.split(":", 1)[1].strip()
    return ""


def understand_userquery(state: MealPlannerState) -> dict:
    response = llm.invoke(
        f"Extract 3 fields from this meal request.\n"
        f"If missing, return Unknown.\n"
        f"Return exactly 3 lines:\n"
        f"Ingredients: ...\n"
        f"Diet: ...\n"
        f"Time: breakfast/lunch/dinner/unknown\n\n"
        f"User request: {state.user_query}"
    )

    parsed = response.content
    ingredients = _extract_value(parsed, "Ingredients") or "Unknown"
    diet = _extract_value(parsed, "Diet") or "Unknown"
    time_of_day = _extract_value(parsed, "Time").lower() or "unknown"

    return {
        "available_ingredients": ingredients,
        "dietary_preference": diet,
        "time_of_day": time_of_day,
        "messages": [f"[understand_userquery] ingredients={ingredients} | diet={diet} | time={time_of_day}"],
    }


def suggest_breakfast(state: MealPlannerState) -> dict:
    response = llm.invoke(
        f"Suggest one breakfast recipe.\n"
        f"Ingredients: {state.available_ingredients}\n"
        f"Diet: {state.dietary_preference}\n"
        f"Keep it short with clear steps."
    )
    return {"breakfast_recipe": response.content, "messages": ["[suggest_breakfast] done"]}


def suggest_lunch(state: MealPlannerState) -> dict:
    response = llm.invoke(
        f"Suggest one lunch recipe.\n"
        f"Ingredients: {state.available_ingredients}\n"
        f"Diet: {state.dietary_preference}\n"
        f"Keep it short with clear steps."
    )
    return {"lunch_recipe": response.content, "messages": ["[suggest_lunch] done"]}


def suggest_dinner(state: MealPlannerState) -> dict:
    response = llm.invoke(
        f"Suggest one dinner recipe.\n"
        f"Ingredients: {state.available_ingredients}\n"
        f"Diet: {state.dietary_preference}\n"
        f"Keep it short with clear steps."
    )
    return {"dinner_recipe": response.content, "messages": ["[suggest_dinner] done"]}


def pick_meal(state: MealPlannerState) -> dict:
    t = state.time_of_day.strip().lower()

    if t in ("breakfast", "morning"):
        return {
            "selected_meal": "breakfast",
            "selected_recipe": state.breakfast_recipe,
            "selected_minutes": 10,
            "messages": ["[pick_meal] breakfast selected"],
        }

    if t in ("lunch", "afternoon"):
        return {
            "selected_meal": "lunch",
            "selected_recipe": state.lunch_recipe,
            "selected_minutes": 35,
            "messages": ["[pick_meal] lunch selected"],
        }

    return {
        "selected_meal": "dinner",
        "selected_recipe": state.dinner_recipe,
        "selected_minutes": 35,
        "messages": ["[pick_meal] dinner selected"],
    }


def route_by_prep_time(state: MealPlannerState) -> str:
    if state.selected_minutes < 15:
        return "quick"
    return "elaborate"


def quick_recipe(state: MealPlannerState) -> dict:
    return {
        "final_recipe": (
            "QUICK RECIPE (under 15 min)\n"
            + "=" * 45
            + f"\nMeal: {state.selected_meal}\n"
            + state.selected_recipe
        ),
        "messages": ["[quick_recipe] done"],
    }


def elaborate_recipe(state: MealPlannerState) -> dict:
    return {
        "final_recipe": (
            "ELABORATE RECIPE (30+ min)\n"
            + "=" * 45
            + f"\nMeal: {state.selected_meal}\n"
            + state.selected_recipe
        ),
        "messages": ["[elaborate_recipe] done"],
    }


graph = StateGraph(MealPlannerState)

graph.add_node("understand_userquery", understand_userquery)
graph.add_node("suggest_breakfast", suggest_breakfast)
graph.add_node("suggest_lunch", suggest_lunch)
graph.add_node("suggest_dinner", suggest_dinner)
graph.add_node("pick_meal", pick_meal)
graph.add_node("quick_recipe", quick_recipe)
graph.add_node("elaborate_recipe", elaborate_recipe)

graph.add_edge(START, "understand_userquery")

graph.add_edge("understand_userquery", "suggest_breakfast")
graph.add_edge("understand_userquery", "suggest_lunch")
graph.add_edge("understand_userquery", "suggest_dinner")

graph.add_edge("suggest_breakfast", "pick_meal")
graph.add_edge("suggest_lunch", "pick_meal")
graph.add_edge("suggest_dinner", "pick_meal")

graph.add_conditional_edges(
    "pick_meal",
    route_by_prep_time,
    {
        "quick": "quick_recipe",
        "elaborate": "elaborate_recipe",
    },
)

graph.add_edge("quick_recipe", END)
graph.add_edge("elaborate_recipe", END)

app = graph.compile()


def run_meal_planner(query: str):
    result = app.invoke({"user_query": query, "messages": []})

    print("\n" + "=" * 55)
    print("  SIMPLE MEAL PLANNER")
    print("=" * 55)
    print(f"Ingredients: {result['available_ingredients']}")
    print(f"Diet: {result['dietary_preference']}")
    print(f"Time: {result['time_of_day']}")
    print("-" * 55)
    print(result["final_recipe"])

    return result


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  SIMPLE LANGGRAPH MEAL PLANNER")
    print("=" * 55)
    print("Enter one sentence query and I will extract ingredients, diet, and time.")
    print("Example: 'For dinner, I have paneer tomato onion and I am vegetarian.'")

    while True:
        query = input("\nUser query > ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        run_meal_planner(query)
