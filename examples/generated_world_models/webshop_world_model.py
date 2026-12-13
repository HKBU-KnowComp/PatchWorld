import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel


class WebshopWorldModel(BaseWorldModel):
    def init_belief(self) -> dict:
        return {
            "page_type": "search",
            "current_page_number": 1,
            "selected_filters": {},
            "instruction": "",
            "asin": None,
            "product_details": {},
            "page_content": [],
            "results": [],
            "purchased": False,
            "purchase_info": {},
            "known_asins": set(),
            "known_titles": set(),
            "known_prices": set(),
            "known_filters": set(),
            "known_options": set(),
            "latent_variables": {},
        }

    def parse_observation(self, obs_text: str) -> dict:
        # Split on [SEP] and strip whitespace
        sections = [s.strip() for s in obs_text.split("[SEP]")]
        # Remove empty strings
        sections = [s for s in sections if s]

        parsed = {
            "page_type": "unknown",
            "current_page_number": 1,
            "selected_filters": {},
            "instruction": "",
            "asin": None,
            "product_details": {},
            "page_content": [],
            "results": [],
            "purchased": False,
            "purchase_info": {},
        }

        if not sections:
            return parsed

        # Check for search page (starts with WebShop)
        if sections[0].strip() == "WebShop":
            parsed["page_type"] = "search"
            # Find instruction - it's the section after "Instruction:"
            for i, sec in enumerate(sections):
                if sec.startswith("Instruction:"):
                    parsed["instruction"] = sec.replace("Instruction:", "").strip()
                    break
            return parsed

        # Check for purchase confirmation
        if sections[0].startswith("Thank you for shopping"):
            parsed["page_type"] = "purchase"
            parsed["purchased"] = True
            # Parse purchase info
            for i, sec in enumerate(sections):
                if sec == "asin" and i + 1 < len(sections):
                    parsed["asin"] = sections[i + 1]
                if sec == "options" and i + 1 < len(sections):
                    try:
                        parsed["purchase_info"]["options"] = eval(sections[i + 1])
                    except:
                        parsed["purchase_info"]["options"] = {}
            return parsed

        # Check for product page (has Buy Now)
        if "Buy Now" in sections:
            parsed["page_type"] = "product"
            # Find instruction
            for sec in sections:
                if sec.startswith("Instruction:"):
                    parsed["instruction"] = sec.replace("Instruction:", "").strip()
                    break

            # Find product title (usually before Price:)
            for i, sec in enumerate(sections):
                if sec.startswith("Price:"):
                    if i > 0:
                        parsed["product_details"]["title"] = sections[i - 1]
                    parsed["product_details"]["price"] = sec.replace("Price:", "").strip()
                    break

            # Find rating
            for sec in sections:
                if sec.startswith("Rating:"):
                    parsed["product_details"]["rating"] = sec.replace("Rating:", "").strip()
                    break

            # Parse filters (color, size, etc.)
            current_filter = None
            for sec in sections:
                if sec in ["color", "size", "fit type", "material", "style"]:
                    current_filter = sec
                    parsed["selected_filters"][sec] = []
                elif current_filter and sec not in ["Back to Search", "< Prev", "Description", "Features", "Reviews", "Buy Now"]:
                    if not sec.startswith("Price:") and not sec.startswith("Rating:"):
                        parsed["selected_filters"][current_filter].append(sec)

            return parsed

        # Check for results page (has Page X)
        page_match = re.search(r"Page (\d+)", obs_text)
        if page_match:
            parsed["page_type"] = "results"
            parsed["current_page_number"] = int(page_match.group(1))

            # Find instruction
            for sec in sections:
                if sec.startswith("Instruction:"):
                    parsed["instruction"] = sec.replace("Instruction:", "").strip()
                    break

            # Parse product entries (ASIN, title, price triplets)
            i = 0
            while i < len(sections):
                # ASIN pattern
                if re.match(r"^B\d{8}[A-Z0-9]{2}$", sections[i]):
                    asin = sections[i]
                    title = sections[i + 1] if i + 1 < len(sections) else ""
                    price = sections[i + 2] if i + 2 < len(sections) else ""
                    parsed["results"].append({
                        "asin": asin,
                        "title": title,
                        "price": price
                    })
                    parsed["page_content"].append(asin)
                    i += 3
                else:
                    i += 1

            # Parse filters if present
            current_filter = None
            for sec in sections:
                if sec in ["color", "size", "fit type"]:
                    current_filter = sec
                    parsed["selected_filters"][sec] = []
                elif current_filter and sec not in ["Back to Search", "< Prev", "Next >"]:
                    if not re.match(r"^B\d{8}[A-Z0-9]{2}$", sec) and not sec.startswith("Page"):
                        parsed["selected_filters"][current_filter].append(sec)

            return parsed

        # Check for filter page (has filter options but no products)
        if any(sec in sections for sec in ["color", "size", "fit type"]):
            parsed["page_type"] = "filter"
            # Find instruction
            for sec in sections:
                if sec.startswith("Instruction:"):
                    parsed["instruction"] = sec.replace("Instruction:", "").strip()
                    break

            # Parse filters
            current_filter = None
            for sec in sections:
                if sec in ["color", "size", "fit type"]:
                    current_filter = sec
                    parsed["selected_filters"][sec] = []
                elif current_filter and sec not in ["Back to Search", "< Prev"]:
                    parsed["selected_filters"][current_filter].append(sec)

            return parsed

        # Check for description/features page
        if any(sec in sections for sec in ["Description", "Features", "Reviews"]):
            parsed["page_type"] = "product_details"
            # Find instruction
            for sec in sections:
                if sec.startswith("Instruction:"):
                    parsed["instruction"] = sec.replace("Instruction:", "").strip()
                    break
            return parsed

        # Default: treat as instruction page
        for sec in sections:
            if sec.startswith("Instruction:"):
                parsed["instruction"] = sec.replace("Instruction:", "").strip()
                break

        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)

        # Update instruction - preserve existing if new one is empty
        if parsed["instruction"]:
            belief["instruction"] = parsed["instruction"]
        elif not belief.get("instruction"):
            # Try to extract instruction from raw text
            match = re.search(r"Instruction:\s*\[SEP\]\s*(.*?)(?:\s*\[SEP\]|$)", obs_text)
            if match:
                belief["instruction"] = match.group(1).strip()

        # Update page type and number
        belief["page_type"] = parsed["page_type"]
        belief["current_page_number"] = parsed["current_page_number"]

        # Update selected filters
        for filter_name, options in parsed["selected_filters"].items():
            belief["selected_filters"][filter_name] = options
            belief["known_filters"].update(options)

        # Update ASIN and product details
        if parsed["asin"]:
            belief["asin"] = parsed["asin"]
            belief["known_asins"].add(parsed["asin"])

        if parsed["product_details"]:
            belief["product_details"] = parsed["product_details"]
            if "title" in parsed["product_details"]:
                belief["known_titles"].add(parsed["product_details"]["title"])
            if "price" in parsed["product_details"]:
                belief["known_prices"].add(parsed["product_details"]["price"])

        # Update results
        if parsed["results"]:
            belief["results"] = parsed["results"]
            for result in parsed["results"]:
                belief["known_asins"].add(result["asin"])
                belief["known_titles"].add(result["title"])
                belief["known_prices"].add(result["price"])

        # Update page content
        if parsed["page_content"]:
            belief["page_content"] = parsed["page_content"]

        # Update purchase info
        if parsed["purchased"]:
            belief["purchased"] = True
            belief["purchase_info"] = parsed["purchase_info"]

        return belief

    def readout_observation(self, belief: dict, action: str = "") -> str:
        # Handle purchase page
        if belief.get("purchased"):
            return self._render_purchase_page(belief)

        # Handle search page
        if belief["page_type"] == "search":
            return f"WebShop [SEP] Instruction: [SEP] {belief['instruction']} [SEP] Search"

        # Handle results page
        if belief["page_type"] == "results":
            return self._render_results_page(belief)

        # Handle product page
        if belief["page_type"] == "product":
            return self._render_product_page(belief)

        # Handle filter page
        if belief["page_type"] == "filter":
            return self._render_filter_page(belief)

        # Handle product details page
        if belief["page_type"] == "product_details":
            return self._render_product_details_page(belief)

        # Default: render search page
        return f"WebShop [SEP] Instruction: [SEP] {belief['instruction']} [SEP] Search"

    def _render_results_page(self, belief: dict) -> str:
        parts = [
            f"Instruction: [SEP] {belief['instruction']}",
            "Back to Search",
            f"Page {belief['current_page_number']} (Total results: 50)"
        ]

        if belief["current_page_number"] > 1:
            parts.append("< Prev")
        parts.append("Next >")

        for result in belief["results"]:
            parts.extend([result["asin"], result["title"], result["price"]])

        return " [SEP] ".join(parts)

    def _render_product_page(self, belief: dict) -> str:
        parts = [
            f"Instruction: [SEP] {belief['instruction']}",
            "Back to Search",
            "< Prev"
        ]

        # Add filters
        for filter_name, options in belief["selected_filters"].items():
            parts.append(filter_name)
            parts.extend(options)

        # Add product details
        if belief["product_details"]:
            if "title" in belief["product_details"] and belief["product_details"]["title"]:
                parts.append(belief["product_details"]["title"])
            if "price" in belief["product_details"] and belief["product_details"]["price"]:
                parts.append(f"Price: {belief['product_details']['price']}")
            if "rating" in belief["product_details"] and belief["product_details"]["rating"]:
                parts.append(f"Rating: {belief['product_details']['rating']}")

        parts.extend(["Description", "Features", "Reviews", "Buy Now"])

        return " [SEP] ".join(parts)

    def _render_filter_page(self, belief: dict) -> str:
        parts = [
            f"Instruction: [SEP] {belief['instruction']}",
            "Back to Search",
            "< Prev"
        ]

        for filter_name, options in belief["selected_filters"].items():
            parts.append(filter_name)
            parts.extend(options)

        return " [SEP] ".join(parts)

    def _render_product_details_page(self, belief: dict) -> str:
        parts = [
            f"Instruction: [SEP] {belief['instruction']}",
            "Back to Search",
            "< Prev"
        ]

        # Add any details we have
        if belief["product_details"]:
            for key, value in belief["product_details"].items():
                if key not in ["title", "price", "rating"] and value is not None:
                    parts.append(str(value))

        return " [SEP] ".join(parts)

    def _render_purchase_page(self, belief: dict) -> str:
        parts = [
            "Thank you for shopping with us!",
            "Your code:",
            "None",
            "(Paste it in your MTurk interface.)",
            "Purchased",
            "asin",
            belief.get("asin", "None") or "None",
            "options",
            str(belief.get("purchase_info", {}).get("options", {})),
            "attrs",
            "None",
            "category",
            "None",
            "query",
            "None",
            "product category",
            "None",
            "Target",
            "asin",
            "options",
            "attrs",
            "price upper",
            "instuction text",
            "category",
            "product category",
            "query",
            "Goal",
            "None",
            "Reward",
            "Your score (min 0.0, max 1.0)",
            "1.0",
            "Reward Details",
            "None"
        ]

        return " [SEP] ".join(parts)

    def extract_valid_action_forms(self) -> dict:
        return {
            "search": ["search[<query>]"],
            "click": [
                "click[<asin>]",
                "click[<option>]",
                "click[Back to Search]",
                "click[< Prev]",
                "click[Next >]",
                "click[Buy Now]",
                "click[Description]",
                "click[Features]",
                "click[Reviews]"
            ]
        }

    # ------------------------------------------------------------------
    # Stage-3: Action parsing helpers
    # ------------------------------------------------------------------
    def _parse_action(self, action: str) -> Tuple[str, str]:
        """Return (action_family, argument) from a raw action string."""
        action = action.strip()
        if action.startswith("search["):
            return "search", action[len("search["):-1].strip()
        if action.startswith("click["):
            return "click", action[len("click["):-1].strip()
        return "unknown", action

    def _normalize_entity(self, entity: str) -> str:
        """Strip leading articles and collapse whitespace for matching."""
        entity = entity.strip().lower()
        entity = re.sub(r"^(a|an|the)\s+", "", entity)
        return re.sub(r"\s+", " ", entity)

    def _find_asin_in_results(self, belief: dict, asin: str) -> dict:
        """Return the result dict for an ASIN if present in current results."""
        for result in belief.get("results", []):
            if result.get("asin") == asin:
                return result
        return {}

    def _find_option_type(self, belief: dict, option: str) -> str:
        """Return the filter type (color/size/etc.) for an option if present."""
        norm_option = self._normalize_entity(option)
        for filter_name, options in belief.get("selected_filters", {}).items():
            for opt in options:
                if self._normalize_entity(opt) == norm_option:
                    return filter_name
        return ""

    # ------------------------------------------------------------------
    # Stage-3: Per-action-family causal operators
    # ------------------------------------------------------------------
    def _apply_search(self, belief: dict, query: str) -> dict:
        """search[<query>]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "results"
        next_belief["current_page_number"] = 1
        next_belief["latent_variables"]["last_query"] = query
        next_belief["results"] = []
        next_belief["page_content"] = []
        next_belief["selected_filters"] = {}
        next_belief["product_details"] = {}
        next_belief["asin"] = None
        return next_belief

    def _apply_click_asin(self, belief: dict, asin: str) -> dict:
        """click[<asin>]"""
        next_belief = copy.deepcopy(belief)
        result = self._find_asin_in_results(belief, asin)
        next_belief["page_type"] = "product"
        next_belief["asin"] = asin
        next_belief["latent_variables"]["current_asin"] = asin
        next_belief["product_details"] = {}
        next_belief["selected_filters"] = {}
        if result:
            if result.get("title"):
                next_belief["product_details"]["title"] = result["title"]
            if result.get("price"):
                next_belief["product_details"]["price"] = result["price"]
        return next_belief

    def _apply_click_option(self, belief: dict, option: str) -> dict:
        """click[<option>]"""
        next_belief = copy.deepcopy(belief)
        option_type = self._find_option_type(belief, option)
        if option_type:
            next_belief["selected_filters"][option_type] = [option]
            next_belief["latent_variables"].setdefault("selected_options", {})[option_type] = option
        return next_belief

    def _apply_click_prev(self, belief: dict) -> dict:
        """click[< Prev]"""
        next_belief = copy.deepcopy(belief)
        if belief["page_type"] == "results":
            next_belief["current_page_number"] = max(1, belief["current_page_number"] - 1)
            next_belief["results"] = []
            next_belief["page_content"] = []
        elif belief["page_type"] in ["product", "filter", "product_details"]:
            next_belief["page_type"] = "results"
            next_belief["results"] = []
            next_belief["page_content"] = []
            next_belief["selected_filters"] = {}
            next_belief["product_details"] = {}
        return next_belief

    def _apply_click_next(self, belief: dict) -> dict:
        """click[Next >]"""
        next_belief = copy.deepcopy(belief)
        next_belief["current_page_number"] = belief["current_page_number"] + 1
        next_belief["results"] = []
        next_belief["page_content"] = []
        return next_belief

    def _apply_click_back_to_search(self, belief: dict) -> dict:
        """click[Back to Search]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "search"
        next_belief["results"] = []
        next_belief["page_content"] = []
        next_belief["selected_filters"] = {}
        next_belief["product_details"] = {}
        next_belief["asin"] = None
        next_belief["latent_variables"].pop("current_asin", None)
        return next_belief

    def _apply_click_buy_now(self, belief: dict) -> dict:
        """click[Buy Now]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "purchase"
        next_belief["purchased"] = True
        next_belief["purchase_info"] = {
            "asin": belief.get("asin"),
            "options": belief.get("latent_variables", {}).get("selected_options", {})
        }
        return next_belief

    def _apply_click_description(self, belief: dict) -> dict:
        """click[Description]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "product_details"
        return next_belief

    def _apply_click_features(self, belief: dict) -> dict:
        """click[Features]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "product_details"
        return next_belief

    def _apply_click_reviews(self, belief: dict) -> dict:
        """click[Reviews]"""
        next_belief = copy.deepcopy(belief)
        next_belief["page_type"] = "product_details"
        return next_belief

    # ------------------------------------------------------------------
    # Stage-3: Dispatcher
    # ------------------------------------------------------------------
    def predict_belief(self, belief: dict, action: str) -> dict:
        family, arg = self._parse_action(action)

        if family == "search":
            return self._apply_search(belief, arg)

        if family == "click":
            norm_arg = self._normalize_entity(arg)
            if norm_arg == "back to search":
                return self._apply_click_back_to_search(belief)
            if norm_arg == "< prev":
                return self._apply_click_prev(belief)
            if norm_arg == "next >":
                return self._apply_click_next(belief)
            if norm_arg == "buy now":
                return self._apply_click_buy_now(belief)
            if norm_arg == "description":
                return self._apply_click_description(belief)
            if norm_arg == "features":
                return self._apply_click_features(belief)
            if norm_arg == "reviews":
                return self._apply_click_reviews(belief)
            if re.match(r"^b\d{8}[a-z0-9]{2}$", norm_arg):
                return self._apply_click_asin(belief, arg)
            return self._apply_click_option(belief, arg)

        return copy.deepcopy(belief)

    # ------------------------------------------------------------------
    # Stage-3: Preconditions (open-world conservative)
    # ------------------------------------------------------------------
    def check_precondition(self, belief: dict, action: str) -> tuple:
        family, arg = self._parse_action(action)

        if family == "search":
            if belief["page_type"] in ["search", "results"]:
                return True, ""
            return False, "Search is only allowed from search or results pages."

        if family == "click":
            norm_arg = self._normalize_entity(arg)

            if norm_arg == "back to search":
                if belief["page_type"] in ["results", "product", "filter", "product_details"]:
                    return True, ""
                return False, "Back to Search is only available on results/product pages."

            if norm_arg == "< prev":
                # Open-world: allow from any page that could have a prev button
                if belief["page_type"] in ["results", "product", "filter", "product_details"]:
                    return True, ""
                # If we're on a page we haven't fully observed, allow it
                if belief["page_type"] in ["search", "unknown"]:
                    return True, ""
                return False, "< Prev is only available on results/product pages."

            if norm_arg == "next >":
                if belief["page_type"] != "results":
                    return False, "Next > is only available on results pages."
                return True, ""

            if norm_arg == "buy now":
                # Open-world: allow if we're on a product page or could be
                if belief["page_type"] in ["product", "product_details", "filter"]:
                    return True, ""
                # If we have an ASIN, we might be on a product page
                if belief.get("asin"):
                    return True, ""
                return False, "Buy Now is only available on product pages."

            if norm_arg in ["description", "features", "reviews"]:
                if belief["page_type"] in ["product", "product_details"]:
                    return True, ""
                return False, "Product detail links are only available on product pages."

            if re.match(r"^b\d{8}[a-z0-9]{2}$", norm_arg):
                # Open-world: allow ASIN clicks from results or if we have results
                if belief["page_type"] == "results":
                    return True, ""
                # If we have any results cached, allow it
                if belief.get("results"):
                    return True, ""
                # If we have a known ASIN, allow it
                if belief.get("known_asins") and norm_arg.upper() in belief["known_asins"]:
                    return True, ""
                return False, "ASIN clicks are only available on results pages."

            # Option click - open-world: allow from product/filter pages
            if belief["page_type"] in ["product", "filter", "product_details"]:
                return True, ""
            # If we have selected filters, we might be on a product page
            if belief.get("selected_filters"):
                return True, ""
            return False, "Option clicks are only available on product pages."

        return False, "Unknown action."

    # ------------------------------------------------------------------
    # Stage-3: Signals (calibrated)
    # ------------------------------------------------------------------
    def predict_signals(self, belief: dict, action: str, next_belief: dict = None) -> dict:
        family, arg = self._parse_action(action)
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)

        signals = {
            "reward": 0.0,
            "done": 0.0,
            "goal_progress": 0.0,
            "epistemic_uncertainty": 0.2,
        }

        if family == "search":
            signals["epistemic_uncertainty"] = 0.15
            return signals

        if family == "click":
            norm_arg = self._normalize_entity(arg)

            if norm_arg in ["< prev", "next >"]:
                signals["epistemic_uncertainty"] = 0.1
                return signals

            if norm_arg == "back to search":
                signals["epistemic_uncertainty"] = 0.1
                return signals

            if norm_arg == "buy now":
                # Only signal done/reward if we actually transitioned to purchase
                if next_belief.get("purchased") and belief.get("page_type") == "product":
                    # Check if this is a real purchase (has ASIN)
                    if next_belief.get("asin"):
                        signals["done"] = 0.58
                        signals["reward"] = 0.5
                        signals["epistemic_uncertainty"] = 0.05
                    else:
                        signals["epistemic_uncertainty"] = 0.6
                else:
                    signals["epistemic_uncertainty"] = 0.6
                return signals

            if re.match(r"^b\d{8}[a-z0-9]{2}$", norm_arg):
                signals["epistemic_uncertainty"] = 0.2
                return signals

            # Option click
            if next_belief.get("page_type") == belief.get("page_type"):
                signals["epistemic_uncertainty"] = 0.6
            else:
                signals["epistemic_uncertainty"] = 0.2
            return signals

        return signals

    # ------------------------------------------------------------------
    # Thin compatibility wrappers
    # ------------------------------------------------------------------
    def transition(self, belief: dict, action: str) -> dict:
        return self.predict_belief(belief, action)

    def predict_next(self, belief: dict, action: str) -> dict:
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)