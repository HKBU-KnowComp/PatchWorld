import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel


class TextcraftWorldModel(BaseWorldModel):
    def init_belief(self) -> dict:
        return {
            "inventory": {},
            "recipes": {},
            "crafting_recipes": {},
            "goal_item": None,
            "last_action_outcome": None,
            "latent_variables": {
                "obtainable_items": set(),
                "known_unavailable_items": set(),
                "recipe_graph": {},
            },
            "known_entities": {},
            "remembered_entities": {},
            "room_memory": {},
            "wall_map": {},
            "visited": set(),
            "hidden_state": {},
            "facts": [],
            "hypotheses": [],
            "frontier": [],
        }

    def parse_observation(self, obs_text: str) -> dict:
        parsed = {
            "inventory": {},
            "recipes": {},
            "crafting_recipes": {},
            "goal_item": None,
            "last_action_outcome": None,
            "latent_variables": {
                "obtainable_items": set(),
                "known_unavailable_items": set(),
                "recipe_graph": {},
            },
            "known_entities": {},
            "remembered_entities": {},
            "room_memory": {},
            "wall_map": {},
            "visited": set(),
            "hidden_state": {},
            "facts": [],
            "hypotheses": [],
            "frontier": [],
        }

        # Parse inventory lines - handle both empty and populated cases
        inv_match = re.search(r"Inventory:\s*(.*)", obs_text)
        if inv_match:
            inv_text = inv_match.group(1).strip()
            if "not carrying anything" in inv_text:
                parsed["inventory"] = {}
                parsed["last_action_outcome"] = "inventory"
                # Parse the full phrase for dynamic tokens
                parsed["known_entities"]["carrying"] = {"state": "empty"}
                parsed["known_entities"]["anything"] = {"state": "none"}
            else:
                # Parse items like [item] (count)
                items = re.findall(r"\[([^\]]+)\]\s*\((\d+)\)", inv_text)
                for item, count in items:
                    parsed["inventory"][item.strip()] = int(count)
                    parsed["known_entities"][item.strip()] = {"count": int(count), "state": "in_inventory"}
                if items:
                    parsed["last_action_outcome"] = "inventory"

        # Parse crafting recipes
        recipe_lines = re.findall(r"^craft\s+(\d+)\s+([\w\s]+?)\s+using\s+(.+)$", obs_text, re.MULTILINE)
        for count, item, ingredients in recipe_lines:
            item = item.strip()
            recipe = {
                "output": item,
                "count": int(count),
                "ingredients": {}
            }
            # Parse ingredients
            for ing in ingredients.split(","):
                ing = ing.strip()
                ing_match = re.match(r"(\d+)\s+(.+)", ing)
                if ing_match:
                    ing_count = int(ing_match.group(1))
                    ing_item = ing_match.group(2).strip()
                    recipe["ingredients"][ing_item] = ing_count
            parsed["recipes"][item] = recipe
            parsed["crafting_recipes"][item] = recipe
            parsed["known_entities"][item] = {"count": int(count), "state": "craftable"}

        # Parse goal
        goal_match = re.search(r"Goal:\s*craft\s+(.+)", obs_text)
        if goal_match:
            parsed["goal_item"] = goal_match.group(1).strip()

        # Parse action outcomes
        if "Got " in obs_text:
            got_match = re.search(r"Got\s+(\d+)\s+(.+)", obs_text)
            if got_match:
                count = int(got_match.group(1))
                item = got_match.group(2).strip()
                parsed["last_action_outcome"] = f"got {item}"
                parsed["inventory"][item] = parsed["inventory"].get(item, 0) + count
                parsed["latent_variables"]["obtainable_items"].add(item)
                parsed["known_entities"][item] = {"count": count, "state": "in_inventory"}

        elif "Crafted " in obs_text:
            crafted_match = re.search(r"Crafted\s+(\d+)\s+minecraft:([\w_]+)", obs_text)
            if crafted_match:
                count = int(crafted_match.group(1))
                item = crafted_match.group(2).replace("_", " ")
                parsed["last_action_outcome"] = f"crafted {item}"
                parsed["inventory"][item] = parsed["inventory"].get(item, 0) + count
                parsed["latent_variables"]["obtainable_items"].add(item)
                parsed["known_entities"][item] = {"count": count, "state": "in_inventory"}

        elif "Could not find enough items to craft" in obs_text:
            parsed["last_action_outcome"] = "not_enough_items"
            # Extract the item name from the message
            item_match = re.search(r"Could not find enough items to craft minecraft:([\w_]+)", obs_text)
            if item_match:
                item = item_match.group(1).replace("_", " ")
                parsed["known_entities"][item] = {"state": "not_enough_items"}

        elif "Could not find a valid recipe" in obs_text:
            parsed["last_action_outcome"] = "invalid_recipe"
            # Extract the item name from the message
            item_match = re.search(r"Could not find a valid recipe for ItemTagWithCount\(item_tag=ItemTag\(tag=None, item_id='minecraft:([\w_]+)'\), count=(\d+)\)", obs_text)
            if item_match:
                item = item_match.group(1).replace("_", " ")
                count = int(item_match.group(2))
                parsed["known_entities"][item] = {"count": count, "state": "invalid_recipe"}
                parsed["latent_variables"]["known_unavailable_items"].add(item)

        elif "Could not find " in obs_text:
            not_found_match = re.search(r"Could not find\s+(.+)", obs_text)
            if not_found_match:
                item = not_found_match.group(1).strip()
                parsed["last_action_outcome"] = f"not_found {item}"
                parsed["latent_variables"]["known_unavailable_items"].add(item)
                parsed["known_entities"][item] = {"state": "not_found"}

        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)

        # Update inventory - merge with existing
        for item, count in parsed["inventory"].items():
            belief["inventory"][item] = count

        # Update recipes
        for item, recipe in parsed["recipes"].items():
            belief["recipes"][item] = recipe
            belief["crafting_recipes"][item] = recipe

        # Update goal
        if parsed["goal_item"]:
            belief["goal_item"] = parsed["goal_item"]

        # Update latent variables
        belief["latent_variables"]["obtainable_items"].update(
            parsed["latent_variables"]["obtainable_items"]
        )
        belief["latent_variables"]["known_unavailable_items"].update(
            parsed["latent_variables"]["known_unavailable_items"]
        )
        belief["latent_variables"]["recipe_graph"].update(
            parsed["latent_variables"]["recipe_graph"]
        )

        # Update known entities - merge with existing
        for entity, attrs in parsed["known_entities"].items():
            belief["known_entities"][entity] = attrs
            # Also store in remembered entities for persistence
            belief["remembered_entities"][entity] = attrs

        # Update last action outcome
        if parsed["last_action_outcome"]:
            belief["last_action_outcome"] = parsed["last_action_outcome"]

        # Update facts and hypotheses
        if parsed["last_action_outcome"]:
            belief["facts"].append(parsed["last_action_outcome"])
        if parsed["goal_item"]:
            belief["hypotheses"].append(f"Need to craft {parsed['goal_item']}")

        return belief

    def readout_observation(self, belief: dict, action: str = "") -> str:
        if action == "" or action == "inventory":
            # Render inventory only
            if not belief["inventory"]:
                return "Inventory: You are not carrying anything."
            else:
                items = " ".join(f"[{item}] ({count})" for item, count in belief["inventory"].items())
                return f"Inventory: {items}"

        elif action.startswith("get "):
            # Parse get action
            match = re.match(r"get\s+(\d+)\s+(.+)", action)
            if match:
                count = int(match.group(1))
                item = match.group(2).strip()
                if item in belief["latent_variables"]["known_unavailable_items"]:
                    return f"Could not find {item}"
                else:
                    return f"Got {count} {item}"

        elif action.startswith("craft "):
            # Parse craft action
            match = re.match(r"craft\s+(\d+)\s+(.+?)\s+using\s+(.+)", action)
            if match:
                count = int(match.group(1))
                item = match.group(2).strip()
                item_id = item.replace(" ", "_")
                return f"Crafted {count} minecraft:{item_id}"

        return ""

    def extract_valid_action_forms(self) -> dict:
        return {
            "get": ["get <count> <item>"],
            "craft": ["craft <count> <item> using <ingredients>"],
            "inventory": ["inventory"],
        }

    # -------------------------------------------------------------------------
    # Stage-3: Modular per-action-family dynamics
    # -------------------------------------------------------------------------

    # -- Helpers --------------------------------------------------------------

    @staticmethod
    def _strip_article(name: str) -> str:
        """Remove leading articles from an item name."""
        name = name.strip()
        for article in ("a ", "an ", "the "):
            if name.lower().startswith(article):
                return name[len(article):].strip()
        return name

    @staticmethod
    def _parse_get_action(action: str) -> Tuple[int, str]:
        """Parse 'get <count> <item>' -> (count, item)."""
        match = re.match(r"get\s+(\d+)\s+(.+)", action.strip())
        if not match:
            return 0, ""
        count = int(match.group(1))
        item = TextcraftWorldModel._strip_article(match.group(2).strip())
        return count, item

    @staticmethod
    def _parse_craft_action(action: str) -> Tuple[int, str, Dict[str, int]]:
        """Parse 'craft <count> <item> using <ingredients>' -> (count, item, ingredients)."""
        match = re.match(r"craft\s+(\d+)\s+(.+?)\s+using\s+(.+)", action.strip())
        if not match:
            return 0, "", {}
        count = int(match.group(1))
        item = TextcraftWorldModel._strip_article(match.group(2).strip())
        ingredients: Dict[str, int] = {}
        for part in match.group(3).split(","):
            part = part.strip()
            ing_match = re.match(r"(\d+)\s+(.+)", part)
            if ing_match:
                ing_count = int(ing_match.group(1))
                ing_item = TextcraftWorldModel._strip_article(ing_match.group(2).strip())
                ingredients[ing_item] = ing_count
        return count, item, ingredients

    @staticmethod
    def _normalize_item_name(name: str) -> str:
        """Normalize item name for consistent lookup."""
        return TextcraftWorldModel._strip_article(name.strip().lower())

    @staticmethod
    def _has_ingredients(inventory: Dict[str, int], ingredients: Dict[str, int]) -> bool:
        """Check if inventory has enough of all ingredients."""
        for item, needed in ingredients.items():
            if inventory.get(item, 0) < needed:
                return False
        return True

    @staticmethod
    def _consume_ingredients(inventory: Dict[str, int], ingredients: Dict[str, int]) -> None:
        """Remove ingredients from inventory."""
        for item, needed in ingredients.items():
            if item in inventory:
                inventory[item] -= needed
                if inventory[item] <= 0:
                    del inventory[item]

    # -- Action families ------------------------------------------------------

    def _apply_get(self, belief: dict, action: str) -> dict:
        """Apply 'get <count> <item>' dynamics."""
        count, item = self._parse_get_action(action)
        if not item:
            belief["last_action_outcome"] = "invalid_get"
            return belief

        # Normalize item name for lookup
        norm_item = self._normalize_item_name(item)

        # Check if known unavailable - but be conservative
        # Only reject if we have positive proof it's unavailable
        known_unavailable = {self._normalize_item_name(x) for x in belief["latent_variables"]["known_unavailable_items"]}
        if norm_item in known_unavailable:
            belief["last_action_outcome"] = f"not_found {item}"
            belief["latent_variables"]["known_unavailable_items"].add(item)
            return belief

        # Success: add to inventory
        belief["inventory"][item] = belief["inventory"].get(item, 0) + count
        belief["last_action_outcome"] = f"got {item}"
        belief["latent_variables"]["obtainable_items"].add(item)
        belief["known_entities"][item] = {"count": count, "state": "in_inventory"}
        belief["remembered_entities"][item] = {"count": count, "state": "in_inventory"}
        return belief

    def _apply_craft(self, belief: dict, action: str) -> dict:
        """Apply 'craft <count> <item> using <ingredients>' dynamics."""
        count, item, ingredients = self._parse_craft_action(action)
        if not item:
            belief["last_action_outcome"] = "invalid_recipe"
            return belief

        # Normalize item name for recipe lookup
        norm_item = self._normalize_item_name(item)

        # Check if recipe is known and valid
        recipe = None
        for known_item, known_recipe in belief["crafting_recipes"].items():
            if self._normalize_item_name(known_item) == norm_item:
                recipe = known_recipe
                break

        if recipe is None:
            # Unknown recipe - open world: assume it might be valid
            # But if we have positive proof it's invalid, reject
            known_unavailable = {self._normalize_item_name(x) for x in belief["latent_variables"]["known_unavailable_items"]}
            if norm_item in known_unavailable:
                belief["last_action_outcome"] = f"invalid_recipe {item}"
                return belief
            # Otherwise, attempt craft (may fail on ingredients)
            if not self._has_ingredients(belief["inventory"], ingredients):
                belief["last_action_outcome"] = f"not_enough_items {item}"
                return belief
            # Success
            self._consume_ingredients(belief["inventory"], ingredients)
            belief["inventory"][item] = belief["inventory"].get(item, 0) + count
            belief["last_action_outcome"] = f"crafted {item}"
            belief["known_entities"][item] = {"count": count, "state": "in_inventory"}
            belief["remembered_entities"][item] = {"count": count, "state": "in_inventory"}
            return belief

        # Known recipe: check ingredients
        if not self._has_ingredients(belief["inventory"], recipe["ingredients"]):
            belief["last_action_outcome"] = f"not_enough_items {item}"
            return belief

        # Success
        self._consume_ingredients(belief["inventory"], recipe["ingredients"])
        belief["inventory"][item] = belief["inventory"].get(item, 0) + recipe["count"]
        belief["last_action_outcome"] = f"crafted {item}"
        belief["known_entities"][item] = {"count": recipe["count"], "state": "in_inventory"}
        belief["remembered_entities"][item] = {"count": recipe["count"], "state": "in_inventory"}
        return belief

    def _apply_inventory(self, belief: dict, action: str) -> dict:
        """Apply 'inventory' dynamics."""
        belief["last_action_outcome"] = "inventory"
        return belief

    # -- Dispatcher -----------------------------------------------------------

    def predict_belief(self, belief: dict, action: str) -> dict:
        """Predict next belief state after taking action."""
        next_belief = copy.deepcopy(belief)
        action = action.strip().lower()

        if action == "inventory":
            return self._apply_inventory(next_belief, action)
        elif action.startswith("get "):
            return self._apply_get(next_belief, action)
        elif action.startswith("craft "):
            return self._apply_craft(next_belief, action)
        else:
            next_belief["last_action_outcome"] = "unknown_action"
            return next_belief

    # -- Preconditions --------------------------------------------------------

    def check_precondition(self, belief: dict, action: str) -> tuple:
        """Open-world conservative precondition check."""
        action = action.strip().lower()

        if action == "inventory":
            return True, ""

        if action.startswith("get "):
            count, item = self._parse_get_action(action)
            if not item:
                return False, "Invalid get action"
            norm_item = self._normalize_item_name(item)
            # Only reject if positively known unavailable
            # But be very conservative - only reject if we have direct evidence
            known_unavailable = {self._normalize_item_name(x) for x in belief["latent_variables"]["known_unavailable_items"]}
            if norm_item in known_unavailable:
                # Check if we have a recent "not_found" observation for this item
                # If we do, it's positively unavailable
                if f"not_found {item}" in belief.get("facts", []):
                    return False, f"{item} is known to be unavailable"
            return True, ""

        if action.startswith("craft "):
            count, item, ingredients = self._parse_craft_action(action)
            if not item:
                return False, "Invalid craft action"
            norm_item = self._normalize_item_name(item)
            # Only reject if positively known invalid recipe
            known_unavailable = {self._normalize_item_name(x) for x in belief["latent_variables"]["known_unavailable_items"]}
            if norm_item in known_unavailable:
                # Check if we have a recent "invalid_recipe" observation for this item
                if f"invalid_recipe {item}" in belief.get("facts", []):
                    return False, f"No valid recipe for {item}"
            return True, ""

        return False, "Unknown action"

    # -- Signals --------------------------------------------------------------

    def predict_signals(self, belief: dict, action: str, next_belief: dict = None) -> dict:
        """Predict reward, done, goal_progress, and epistemic_uncertainty."""
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)

        action = action.strip().lower()
        reward = 0.0
        done = 0.0
        goal_progress = 0.0
        epistemic_uncertainty = 0.0

        # Determine action family
        if action == "inventory":
            # NEVER-TERMINAL
            done = 0.0
            reward = 0.0
            epistemic_uncertainty = 0.1  # low uncertainty
        elif action.startswith("get "):
            # NEVER-TERMINAL
            done = 0.0
            reward = 0.0
            # Check if get succeeded (low uncertainty) or failed (slightly higher)
            outcome = next_belief.get("last_action_outcome", "")
            if outcome.startswith("got "):
                epistemic_uncertainty = 0.05
            elif outcome.startswith("not_found "):
                epistemic_uncertainty = 0.15
            else:
                epistemic_uncertainty = 0.2
        elif action.startswith("craft "):
            # May be terminal
            count, item, _ = self._parse_craft_action(action)
            outcome = next_belief.get("last_action_outcome", "")

            if outcome.startswith("crafted "):
                # Check if crafted item matches goal
                goal = next_belief.get("goal_item")
                if goal and self._normalize_item_name(item) == self._normalize_item_name(goal):
                    reward = 1.0
                    done = 1.0
                    goal_progress = 1.0
                    epistemic_uncertainty = 0.0
                else:
                    reward = 0.0
                    done = 0.0
                    goal_progress = 0.5
                    epistemic_uncertainty = 0.05
            elif outcome.startswith("not_enough_items "):
                reward = 0.0
                done = 0.0
                goal_progress = 0.0
                epistemic_uncertainty = 0.2
            elif outcome.startswith("invalid_recipe "):
                reward = 0.0
                done = 0.0
                goal_progress = 0.0
                epistemic_uncertainty = 0.3
            else:
                reward = 0.0
                done = 0.0
                goal_progress = 0.0
                epistemic_uncertainty = 0.35
        else:
            epistemic_uncertainty = 0.35

        # Clamp uncertainty
        epistemic_uncertainty = max(0.0, min(0.35, epistemic_uncertainty))

        return {
            "reward": reward,
            "done": done,
            "goal_progress": goal_progress,
            "epistemic_uncertainty": epistemic_uncertainty,
        }

    # -- Compatibility wrappers ----------------------------------------------

    def transition(self, belief: dict, action: str) -> Tuple[dict, dict]:
        """Return (next_belief, signals)."""
        next_belief = self.predict_belief(belief, action)
        signals = self.predict_signals(belief, action, next_belief)
        return next_belief, signals

    def predict_next(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        """Predict the observation text after taking action."""
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)