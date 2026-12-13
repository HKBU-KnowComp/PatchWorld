import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel


class CrafterWorldModel(BaseWorldModel):
    def init_belief(self) -> dict:
        return {
            "entities": [],          # list of dicts: {noun, desc, distance, direction, facing}
            "inventory": {},         # item -> count
            "vitals": {"health": 9, "food": 9, "drink": 9, "energy": 9},
            "facing": None,          # noun of the entity in front (or "grass")
            "stations": {"table": False, "furnace": False},
            "known_entities": [],    # persistent memory of all seen entities
            "last_entities": [],     # entities from the most recent observation
            "latent_variables": {},
        }

    def parse_observation(self, obs_text: str) -> dict:
        """
        Parse a Crafter observation string into a structured dict.
        Handles:
          - "You see:" block with lines "- <desc> <distance> step(s) to your <direction>"
          - "You face <desc> at your front."
          - "Your status:" block with health/food/drink/energy
          - "Your inventory:" block with "- <item>: <count>"
          - "You have nothing in your inventory."
        """
        parsed = {
            "entities": [],
            "facing": None,
            "vitals": {},
            "inventory": {},
            "has_inventory": False,
        }

        # Split into sections by blank lines
        sections = re.split(r"\n\s*\n", obs_text.strip())

        for section in sections:
            lines = [l.strip() for l in section.split("\n") if l.strip()]

            if not lines:
                continue

            # Entities section
            if lines[0].startswith("You see:"):
                for line in lines[1:]:
                    m = re.match(
                        r"^-\s+(?P<desc>[\w\s]+?)\s+(?P<dist>\d+)\s+steps?\s+to\s+your\s+(?P<dir>[\w-]+)$",
                        line,
                    )
                    if m:
                        desc = m.group("desc").strip()
                        dist = int(m.group("dist"))
                        direction = m.group("dir").strip()
                        # Split desc into noun and modifiers (e.g., "purple key" -> noun="key", desc="purple key")
                        # For Crafter, desc is usually a single noun, but keep full desc for generality
                        noun = desc.split()[-1] if desc else desc
                        parsed["entities"].append({
                            "noun": noun,
                            "desc": desc,
                            "distance": dist,
                            "direction": direction,
                        })

            # Facing line
            elif lines[0].startswith("You face"):
                m = re.match(r"^You face\s+(?P<desc>[\w\s]+?)\s+at your front\.$", lines[0])
                if m:
                    parsed["facing"] = m.group("desc").strip()

            # Status section
            elif lines[0].startswith("Your status:"):
                for line in lines[1:]:
                    m = re.match(r"^-\s+(?P<key>\w+):\s+(?P<val>\d+)/(?P<max>\d+)$", line)
                    if m:
                        parsed["vitals"][m.group("key")] = int(m.group("val"))

            # Inventory section
            elif lines[0].startswith("Your inventory:"):
                parsed["has_inventory"] = True
                for line in lines[1:]:
                    m = re.match(r"^-\s+(?P<item>[\w\s]+?):\s+(?P<count>\d+)$", line)
                    if m:
                        parsed["inventory"][m.group("item").strip()] = int(m.group("count"))

            # Nothing in inventory
            elif "nothing in your inventory" in lines[0]:
                parsed["has_inventory"] = True
                parsed["inventory"] = {}

        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        """
        Merge newly observed evidence into the prior belief.
        Preserves known entities across observations (persistent memory).
        """
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)

        # Update vitals
        if parsed["vitals"]:
            belief["vitals"].update(parsed["vitals"])

        # Update inventory (replace with current observed inventory)
        if parsed["has_inventory"]:
            belief["inventory"] = parsed["inventory"]

        # Update facing
        if parsed["facing"] is not None:
            belief["facing"] = parsed["facing"]

        # Update entities: replace current view, but keep known entities
        belief["last_entities"] = parsed["entities"]
        belief["entities"] = parsed["entities"]

        # Merge into known entities (persistent memory)
        for ent in parsed["entities"]:
            # Check if similar entity already known (same noun, desc, direction, distance)
            found = False
            for known in belief["known_entities"]:
                if (known["noun"] == ent["noun"] and
                    known["desc"] == ent["desc"] and
                    known["direction"] == ent["direction"] and
                    known["distance"] == ent["distance"]):
                    found = True
                    break
            if not found:
                belief["known_entities"].append(copy.deepcopy(ent))

        # Infer stations from entities (table/furnace placed nearby)
        for ent in parsed["entities"]:
            if ent["noun"] == "table" and ent["distance"] == 1:
                belief["stations"]["table"] = True
            if ent["noun"] == "furnace" and ent["distance"] == 1:
                belief["stations"]["furnace"] = True

        return belief

    def readout_observation(self, belief: dict, action: str = "") -> str:
        """
        Reconstruct the observation text from structured belief fields.
        If action is empty, render the full current view.
        """
        lines = []

        # Entities
        if belief.get("entities"):
            lines.append("You see:")
            for ent in belief["entities"]:
                dist_word = "step" if ent["distance"] == 1 else "steps"
                lines.append(f"- {ent['desc']} {ent['distance']} {dist_word} to your {ent['direction']}")
        else:
            lines.append("You see:")

        # Facing
        facing = belief.get("facing", "grass")
        lines.append(f"You face {facing} at your front.")

        # Status
        lines.append("Your status:")
        vitals = belief.get("vitals", {})
        for key in ["health", "food", "drink", "energy"]:
            val = vitals.get(key, 9)
            lines.append(f"- {key}: {val}/9")

        # Inventory
        inv = belief.get("inventory", {})
        if inv:
            lines.append("Your inventory:")
            for item, count in sorted(inv.items()):
                lines.append(f"- {item}: {count}")
        else:
            lines.append("You have nothing in your inventory.")

        return "\n".join(lines)

    def extract_valid_action_forms(self) -> dict:
        """
        Return canonical action templates observed in the examples.
        """
        return {
            "noop": ["Noop"],
            "move": ["Move West", "Move East", "Move North", "Move South"],
            "do": ["Do"],
            "sleep": ["Sleep"],
            "place": ["Place Stone", "Place Table", "Place Furnace", "Place Plant"],
            "make": [
                "Make Wood Pickaxe",
                "Make Stone Pickaxe",
                "Make Wood Sword",
                "Make Stone Sword",
                "Make Iron Sword",
            ],
        }

    # -------------------------------------------------------------------------
    # Stage-3: Modular per-action-family dynamics
    # -------------------------------------------------------------------------

    # Direction vectors for movement (dx, dy) where +x = east, +y = north
    _DIR_VECTORS = {
        "north": (0, 1),
        "south": (0, -1),
        "east": (1, 0),
        "west": (-1, 0),
        "north-east": (1, 1),
        "north-west": (-1, 1),
        "south-east": (1, -1),
        "south-west": (-1, -1),
    }

    # Reverse direction mapping
    _REVERSE_DIR = {v: k for k, v in _DIR_VECTORS.items()}

    def _extract_action_arg(self, action: str, prefix: str) -> str:
        """Extract argument after a prefix, stripping leading articles."""
        if not action.startswith(prefix):
            return ""
        arg = action[len(prefix):].strip()
        # Strip leading articles
        arg = re.sub(r"^(a|an|the)\s+", "", arg, flags=re.IGNORECASE)
        return arg

    def _normalize_entity_name(self, name: str) -> str:
        """Normalize entity name by stripping articles and lowercasing."""
        name = name.strip().lower()
        name = re.sub(r"^(a|an|the)\s+", "", name)
        return name

    def _get_player_pos(self, belief: dict) -> Tuple[int, int]:
        """Get player position from latent variables, default (0,0)."""
        return tuple(belief.get("latent_variables", {}).get("player_pos", (0, 0)))

    def _set_player_pos(self, belief: dict, pos: Tuple[int, int]):
        """Set player position in latent variables."""
        belief.setdefault("latent_variables", {})["player_pos"] = list(pos)

    def _entity_to_abs_pos(self, belief: dict, ent: dict) -> Tuple[int, int]:
        """Convert entity relative position to absolute position."""
        px, py = self._get_player_pos(belief)
        dx, dy = self._DIR_VECTORS.get(ent["direction"], (0, 0))
        dist = ent["distance"]
        return (px + dx * dist, py + dy * dist)

    def _abs_to_entity(self, belief: dict, abs_pos: Tuple[int, int], desc: str, noun: str) -> dict:
        """Convert absolute position to entity dict relative to player."""
        px, py = self._get_player_pos(belief)
        dx = abs_pos[0] - px
        dy = abs_pos[1] - py
        dist = max(abs(dx), abs(dy))  # Chebyshev distance for 8-directional movement
        if dist == 0:
            direction = "north"  # default, shouldn't happen
        else:
            # Determine direction
            dir_x = 0 if dx == 0 else (1 if dx > 0 else -1)
            dir_y = 0 if dy == 0 else (1 if dy > 0 else -1)
            direction = self._REVERSE_DIR.get((dir_x, dir_y), "north")
        return {
            "noun": noun,
            "desc": desc,
            "distance": dist,
            "direction": direction,
        }

    def _apply_move(self, belief: dict, action: str) -> dict:
        """Apply move action."""
        direction = self._extract_action_arg(action, "Move").strip().lower()
        if direction not in self._DIR_VECTORS:
            return belief

        dx, dy = self._DIR_VECTORS[direction]
        px, py = self._get_player_pos(belief)
        new_pos = (px + dx, py + dy)
        self._set_player_pos(belief, new_pos)

        # Update all entities' relative positions
        new_entities = []
        for ent in belief.get("entities", []):
            abs_pos = self._entity_to_abs_pos(belief, ent)
            # Recompute relative to new player position
            new_ent = self._abs_to_entity(belief, abs_pos, ent["desc"], ent["noun"])
            new_entities.append(new_ent)
        belief["entities"] = new_entities

        # Update facing: entity at distance 1 in facing direction (north by default)
        # Actually facing is determined by what's directly in front (north)
        facing = "grass"
        for ent in new_entities:
            if ent["distance"] == 1 and ent["direction"] == "north":
                facing = ent["desc"]
                break
        belief["facing"] = facing

        return belief

    def _apply_do(self, belief: dict, action: str) -> dict:
        """Apply do action."""
        facing = belief.get("facing", "grass")
        facing_noun = self._normalize_entity_name(facing)

        # Harvestable resources
        harvestable = {
            "tree": "wood",
            "stone": "stone",
            "coal": "coal",
            "iron": "iron",
            "diamond": "diamond",
        }

        if facing_noun in harvestable:
            resource = harvestable[facing_noun]
            # Check if we have the right tool for mining stone/iron/coal/diamond
            # For simplicity, allow harvesting if we have the appropriate pickaxe
            # or if it's a tree (always harvestable)
            if facing_noun == "tree":
                belief["inventory"]["wood"] = belief["inventory"].get("wood", 0) + 1
                # Remove the tree from entities (it's harvested)
                belief["entities"] = [e for e in belief.get("entities", []) 
                                      if not (e["distance"] == 1 and e["direction"] == "north")]
                # Facing becomes grass
                belief["facing"] = "grass"
            elif facing_noun in ["stone", "coal", "iron", "diamond"]:
                # Need appropriate pickaxe
                required_tool = {
                    "stone": "wood_pickaxe",
                    "coal": "wood_pickaxe",
                    "iron": "stone_pickaxe",
                    "diamond": "stone_pickaxe",
                }
                tool = required_tool[facing_noun]
                if belief["inventory"].get(tool, 0) > 0:
                    belief["inventory"][facing_noun] = belief["inventory"].get(facing_noun, 0) + 1
                    # Remove the resource from entities
                    belief["entities"] = [e for e in belief.get("entities", []) 
                                          if not (e["distance"] == 1 and e["direction"] == "north")]
                    belief["facing"] = "grass"
                # If no tool, no effect
        # If facing water, drink
        elif facing_noun == "water":
            belief["vitals"]["drink"] = min(9, belief["vitals"].get("drink", 9) + 1)

        # If facing creature, attack (no direct observation change)
        # Creatures may move away
        creatures = {"cow", "zombie", "skeleton"}
        if facing_noun in creatures:
            # Creature moves away
            for ent in belief.get("entities", []):
                if ent["noun"] == facing_noun and ent["distance"] == 1:
                    ent["distance"] += 1
                    # Direction may change
                    # Simple: move to north-west
                    ent["direction"] = "north-west"
                    break
            belief["facing"] = "grass"

        return belief

    def _apply_make(self, belief: dict, action: str) -> dict:
        """Apply make action."""
        item = self._extract_action_arg(action, "Make").strip().lower()
        item = item.replace(" ", "_")

        # Recipe requirements
        recipes = {
            "wood_pickaxe": {"wood": 1},
            "stone_pickaxe": {"wood": 1, "stone": 1},
            "wood_sword": {"wood": 1},
            "stone_sword": {"wood": 1, "stone": 1},
            "iron_sword": {"wood": 1, "iron": 1},
        }

        if item not in recipes:
            return belief

        requirements = recipes[item]
        # Check if we have all materials
        for mat, count in requirements.items():
            if belief["inventory"].get(mat, 0) < count:
                return belief  # Not enough materials, no-op

        # Consume materials
        for mat, count in requirements.items():
            belief["inventory"][mat] -= count
            if belief["inventory"][mat] <= 0:
                del belief["inventory"][mat]

        # Add crafted item
        belief["inventory"][item] = belief["inventory"].get(item, 0) + 1

        return belief

    def _apply_place(self, belief: dict, action: str) -> dict:
        """Apply place action."""
        item = self._extract_action_arg(action, "Place").strip().lower()

        # Map placed item to entity name and required inventory item
        place_map = {
            "stone": ("stone", "stone"),
            "table": ("table", "wood"),
            "furnace": ("furnace", "stone"),
            "plant": ("plant", "sapling"),
        }

        if item not in place_map:
            return belief

        entity_name, required_item = place_map[item]

        # Check if we have the required item
        if belief["inventory"].get(required_item, 0) <= 0:
            return belief  # No item, no-op

        # Consume item
        belief["inventory"][required_item] -= 1
        if belief["inventory"][required_item] <= 0:
            del belief["inventory"][required_item]

        # Place entity in front (north) at distance 1
        # Remove any entity already there
        belief["entities"] = [e for e in belief.get("entities", []) 
                              if not (e["distance"] == 1 and e["direction"] == "north")]
        belief["entities"].append({
            "noun": entity_name,
            "desc": entity_name,
            "distance": 1,
            "direction": "north",
        })
        belief["facing"] = entity_name

        # Update stations
        if entity_name == "table":
            belief["stations"]["table"] = True
        elif entity_name == "furnace":
            belief["stations"]["furnace"] = True

        return belief

    def _apply_sleep(self, belief: dict, action: str) -> dict:
        """Apply sleep action - no state change."""
        return belief

    def _apply_noop(self, belief: dict, action: str) -> dict:
        """Apply noop action - creatures may move."""
        # Creatures may move slightly
        creatures = {"cow", "zombie", "skeleton"}
        for ent in belief.get("entities", []):
            if ent["noun"] in creatures:
                # Randomly move creature by 1 step (simplified: move away)
                # For deterministic behavior, move away from player
                if ent["distance"] > 1:
                    ent["distance"] -= 1
                else:
                    ent["distance"] += 1
        return belief

    def _apply_action(self, belief: dict, action: str) -> dict:
        """Dispatch to appropriate action family handler."""
        action_lower = action.strip().lower()

        if action_lower == "noop":
            return self._apply_noop(belief, action)
        elif action_lower.startswith("move "):
            return self._apply_move(belief, action)
        elif action_lower == "do":
            return self._apply_do(belief, action)
        elif action_lower.startswith("make "):
            return self._apply_make(belief, action)
        elif action_lower.startswith("place "):
            return self._apply_place(belief, action)
        elif action_lower == "sleep":
            return self._apply_sleep(belief, action)
        else:
            return belief

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def check_precondition(self, belief: dict, action: str) -> tuple:
        """
        Open-world conservative precondition check.
        Return (False, reason) ONLY when belief positively proves impossibility.
        """
        action_lower = action.strip().lower()

        # Move: reject only if target cell is known impassable
        if action_lower.startswith("move "):
            direction = self._extract_action_arg(action, "Move").strip().lower()
            if direction not in self._DIR_VECTORS:
                return False, f"Unknown direction: {direction}"
            # Check if target cell is known to be impassable
            # We don't track absolute positions of impassable blocks in belief,
            # so we can't positively prove impossibility -> allow
            return True, ""

        # Make: reject only if inventory is known to lack materials
        if action_lower.startswith("make "):
            item = self._extract_action_arg(action, "Make").strip().lower()
            item = item.replace(" ", "_")
            recipes = {
                "wood_pickaxe": {"wood": 1},
                "stone_pickaxe": {"wood": 1, "stone": 1},
                "wood_sword": {"wood": 1},
                "stone_sword": {"wood": 1, "stone": 1},
                "iron_sword": {"wood": 1, "iron": 1},
            }
            if item not in recipes:
                return False, f"Unknown recipe: {item}"
            requirements = recipes[item]
            for mat, count in requirements.items():
                if belief["inventory"].get(mat, 0) < count:
                    return False, f"Missing {mat} (need {count}, have {belief['inventory'].get(mat, 0)})"
            return True, ""

        # Place: reject only if inventory is known to lack the item
        if action_lower.startswith("place "):
            item = self._extract_action_arg(action, "Place").strip().lower()
            place_map = {
                "stone": "stone",
                "table": "wood",
                "furnace": "stone",
                "plant": "sapling",
            }
            if item not in place_map:
                return False, f"Unknown place item: {item}"
            required = place_map[item]
            if belief["inventory"].get(required, 0) <= 0:
                return False, f"Missing {required} in inventory"
            return True, ""

        # Do, Sleep, Noop: never reject
        return True, ""

    def predict_belief(self, belief: dict, action: str) -> dict:
        """
        Predict the next belief state after taking the given action.
        """
        next_belief = copy.deepcopy(belief)
        return self._apply_action(next_belief, action)

    def predict_signals(self, belief: dict, action: str, next_belief: dict = None) -> dict:
        """
        Predict reward, done, goal_progress, and epistemic uncertainty.
        """
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)

        action_lower = action.strip().lower()
        reward = 0.0
        done = 0.0
        goal_progress = 0.0
        uncertainty = 0.1

        # Determine action family
        if action_lower == "noop":
            uncertainty = 0.1
        elif action_lower.startswith("move "):
            uncertainty = 0.2
        elif action_lower == "do":
            # Reward if we gained a resource (inventory increased)
            # Check if any inventory item count increased
            for item in next_belief["inventory"]:
                if next_belief["inventory"][item] > belief["inventory"].get(item, 0):
                    reward = 1.0
                    goal_progress = 0.1
                    break
            uncertainty = 0.3
        elif action_lower.startswith("make "):
            # Reward if we gained a crafted item
            item = self._extract_action_arg(action, "Make").strip().lower()
            item = item.replace(" ", "_")
            if next_belief["inventory"].get(item, 0) > belief["inventory"].get(item, 0):
                reward = 1.0
                goal_progress = 0.2
            uncertainty = 0.3
        elif action_lower.startswith("place "):
            # Reward if we placed something (entity appeared in front)
            item = self._extract_action_arg(action, "Place").strip().lower()
            if next_belief["facing"] == item:
                reward = 1.0
                goal_progress = 0.1
            uncertainty = 0.3
        elif action_lower == "sleep":
            uncertainty = 0.1

        # Never terminal for any action family
        done = 0.0

        return {
            "reward": reward,
            "done": done,
            "goal_progress": goal_progress,
            "epistemic_uncertainty": uncertainty,
        }

    # Thin compatibility wrappers
    def transition(self, belief: dict, action: str) -> Tuple[dict, dict]:
        """Return (next_belief, signals)."""
        next_belief = self.predict_belief(belief, action)
        signals = self.predict_signals(belief, action, next_belief)
        return next_belief, signals

    def predict_next(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        """Predict the observation text after taking an action."""
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)