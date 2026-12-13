import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel


class WordleWorldModel(BaseWorldModel):
    def init_belief(self) -> dict:
        return {
            "guess_history": [],
            "feedback_history": [],
            "possible_words": None,  # None means not yet constrained; will be set from vocabulary if available
            "vocabulary": None,      # exposed vocabulary if provided in observation
            "attempts": 0,
            "max_attempts": 6,
            "solved": False,
            "hidden_word": None,     # inferred latent, not directly observed
            "last_feedback": None,
            "last_guess": None,
            "game_active": True,
            "latent_variables": {
                "letter_constraints": {
                    "exact": [None] * 5,      # letter known at position i
                    "present": {},             # letter -> set of positions where it's NOT (yellow)
                    "absent": set(),           # letters known absent
                    "present_any": set(),      # letters known present but position unknown
                },
                "candidate_answers": None,
            },
        }

    def parse_observation(self, obs_text: str) -> dict:
        """
        Parse a Wordle observation into structured fields.
        Observations are either:
        - feedback strings like "b b g y b" or "g g g g g"
        - "invalid word"
        - the welcome message (long text)
        """
        obs_text = obs_text.strip()
        parsed = {
            "raw_type": None,
            "feedback": None,
            "is_invalid": False,
            "is_welcome": False,
            "is_solved": False,
            "feedback_list": None,
            "vocabulary": None,
            "mission": None,
            "task": None,
        }

        # Check for welcome message (contains "Welcome to the game of Wordle")
        if "Welcome to the game of Wordle" in obs_text:
            parsed["raw_type"] = "welcome"
            parsed["is_welcome"] = True
            # Extract mission/task if present (though welcome message is mostly instructions)
            mission_match = re.search(r"Mission:\s*(.+)", obs_text)
            if mission_match:
                parsed["mission"] = mission_match.group(1).strip()
            task_match = re.search(r"Task description:\s*(.+)", obs_text)
            if task_match:
                parsed["task"] = task_match.group(1).strip()
            # Look for vocabulary list if exposed (e.g., "Valid words: ...")
            vocab_match = re.search(r"(?:Valid words|Vocabulary|Word list)[:\s]+(.+)", obs_text, re.IGNORECASE)
            if vocab_match:
                words = re.findall(r"[a-z]{5}", vocab_match.group(1).lower())
                if words:
                    parsed["vocabulary"] = words
            return parsed

        # Check for invalid word
        if obs_text.lower() == "invalid word":
            parsed["raw_type"] = "invalid"
            parsed["is_invalid"] = True
            return parsed

        # Check for feedback pattern: five letters from {b,y,g} separated by spaces
        feedback_match = re.fullmatch(r"([byg])\s+([byg])\s+([byg])\s+([byg])\s+([byg])", obs_text.lower())
        if feedback_match:
            feedback = [feedback_match.group(i) for i in range(1, 6)]
            parsed["raw_type"] = "feedback"
            parsed["feedback"] = " ".join(feedback)
            parsed["feedback_list"] = feedback
            parsed["is_solved"] = all(c == "g" for c in feedback)
            return parsed

        # Fallback: try to parse any feedback-like pattern (e.g., without spaces)
        feedback_nospace = re.fullmatch(r"[byg]{5}", obs_text.lower())
        if feedback_nospace:
            feedback = list(feedback_nospace.group(0))
            parsed["raw_type"] = "feedback"
            parsed["feedback"] = " ".join(feedback)
            parsed["feedback_list"] = feedback
            parsed["is_solved"] = all(c == "g" for c in feedback)
            return parsed

        # Unknown format
        parsed["raw_type"] = "unknown"
        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        """
        Merge newly observed evidence into prior belief.
        """
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)

        # Handle welcome message: set vocabulary if provided
        if parsed.get("is_welcome"):
            if parsed.get("vocabulary"):
                belief["vocabulary"] = parsed["vocabulary"]
                belief["possible_words"] = set(parsed["vocabulary"])
                belief["latent_variables"]["candidate_answers"] = set(parsed["vocabulary"])
            if parsed.get("mission"):
                belief["mission"] = parsed["mission"]
            if parsed.get("task"):
                belief["task"] = parsed["task"]
            return belief

        # Handle invalid word: mark last guess as invalid, do not update constraints
        if parsed.get("is_invalid"):
            if belief["last_guess"] is not None:
                belief["guess_history"].append(belief["last_guess"])
                belief["feedback_history"].append("invalid")
            belief["last_feedback"] = "invalid"
            return belief

        # Handle feedback
        if parsed.get("feedback_list"):
            feedback = parsed["feedback_list"]
            belief["last_feedback"] = parsed["feedback"]
            belief["attempts"] += 1

            # If we have a last guess, record it
            if belief["last_guess"] is not None:
                belief["guess_history"].append(belief["last_guess"])
                belief["feedback_history"].append(parsed["feedback"])

            # Update constraints based on feedback
            if belief["last_guess"] is not None:
                guess = belief["last_guess"]
                self._update_constraints(belief, guess, feedback)

            # Check solved
            if parsed["is_solved"]:
                belief["solved"] = True
                belief["game_active"] = False
                if belief["last_guess"] is not None:
                    belief["hidden_word"] = belief["last_guess"]

            # Update candidate answers if we have a vocabulary
            if belief["possible_words"] is not None and belief["last_guess"] is not None:
                belief["possible_words"] = self._filter_candidates(
                    belief["possible_words"], belief["last_guess"], feedback
                )
                belief["latent_variables"]["candidate_answers"] = belief["possible_words"]

            # Check game over
            if belief["attempts"] >= belief["max_attempts"] and not belief["solved"]:
                belief["game_active"] = False

        return belief

    def _update_constraints(self, belief: dict, guess: str, feedback: List[str]) -> None:
        """Update letter constraints from a guess and its feedback."""
        constraints = belief["latent_variables"]["letter_constraints"]
        guess = guess.lower()

        # First pass: handle greens and count letters
        letter_counts = {}
        for i, (ch, fb) in enumerate(zip(guess, feedback)):
            if fb == "g":
                constraints["exact"][i] = ch
                constraints["present_any"].add(ch)
                letter_counts[ch] = letter_counts.get(ch, 0) + 1
            elif fb == "y":
                constraints["present_any"].add(ch)
                # This letter is not at this position
                if ch not in constraints["present"]:
                    constraints["present"][ch] = set()
                constraints["present"][ch].add(i)
                letter_counts[ch] = letter_counts.get(ch, 0) + 1
            else:  # 'b'
                # Black: letter not in word, unless it appears elsewhere in the guess
                # We'll handle this after counting all letters
                pass

        # Second pass: handle blacks (accounting for duplicate letters)
        for i, (ch, fb) in enumerate(zip(guess, feedback)):
            if fb == "b":
                # Count how many times this letter appears in the guess with non-black feedback
                non_black_count = sum(1 for j, (c2, f2) in enumerate(zip(guess, feedback)) if c2 == ch and f2 != "b")
                # If the letter appears elsewhere as green/yellow, then this black only excludes this position
                if non_black_count > 0:
                    if ch not in constraints["present"]:
                        constraints["present"][ch] = set()
                    constraints["present"][ch].add(i)
                else:
                    constraints["absent"].add(ch)

    def _filter_candidates(self, candidates: Set[str], guess: str, feedback: List[str]) -> Set[str]:
        """Filter candidate words based on guess and feedback."""
        constraints = self._constraints_from_feedback(guess, feedback)
        filtered = set()
        for word in candidates:
            if self._word_matches_constraints(word, constraints):
                filtered.add(word)
        return filtered

    def _constraints_from_feedback(self, guess: str, feedback: List[str]) -> dict:
        """Build a constraint dict from a single guess-feedback pair."""
        constraints = {
            "exact": [None] * 5,
            "present": {},   # letter -> set of positions where it's NOT
            "absent": set(),
            "present_any": set(),
        }
        guess = guess.lower()

        # First pass: greens and yellows
        for i, (ch, fb) in enumerate(zip(guess, feedback)):
            if fb == "g":
                constraints["exact"][i] = ch
                constraints["present_any"].add(ch)
            elif fb == "y":
                constraints["present_any"].add(ch)
                if ch not in constraints["present"]:
                    constraints["present"][ch] = set()
                constraints["present"][ch].add(i)

        # Second pass: blacks
        for i, (ch, fb) in enumerate(zip(guess, feedback)):
            if fb == "b":
                # Check if this letter appears elsewhere as green/yellow
                appears_elsewhere = any(
                    j != i and guess[j] == ch and feedback[j] in ("g", "y")
                    for j in range(5)
                )
                if appears_elsewhere:
                    if ch not in constraints["present"]:
                        constraints["present"][ch] = set()
                    constraints["present"][ch].add(i)
                else:
                    constraints["absent"].add(ch)

        return constraints

    def _word_matches_constraints(self, word: str, constraints: dict) -> bool:
        """Check if a word satisfies all constraints."""
        word = word.lower()
        # Check exact positions
        for i, ch in enumerate(constraints["exact"]):
            if ch is not None and word[i] != ch:
                return False

        # Check absent letters
        for ch in constraints["absent"]:
            if ch in word:
                return False

        # Check present letters and position restrictions
        for ch, forbidden_positions in constraints["present"].items():
            if ch not in word:
                return False
            for pos in forbidden_positions:
                if word[pos] == ch:
                    return False

        # Check present_any (letters that must appear at least once)
        for ch in constraints["present_any"]:
            if ch not in word:
                return False

        return True

    def readout_observation(self, belief: dict, action: str = "") -> str:
        """
        Reconstruct the observation from structured belief fields.
        """
        # If action is a guess (5 letters), simulate feedback
        if action and len(action.split()) == 5 and all(len(w) == 1 for w in action.split()):
            guess = "".join(action.split()).lower()
            if belief.get("hidden_word"):
                feedback = self._compute_feedback(guess, belief["hidden_word"])
                return " ".join(feedback)
            elif belief.get("possible_words"):
                # No hidden word known, but we have candidates - return a plausible feedback
                # For readout purposes, return the last feedback or a default
                if belief.get("last_feedback"):
                    return belief["last_feedback"]
                return "b b b b b"
            else:
                return "b b b b b"

        # If action is empty or "look", return current state summary
        if action == "" or action.lower() == "look":
            if belief.get("solved"):
                return "g g g g g"
            if belief.get("last_feedback"):
                return belief["last_feedback"]
            if belief.get("attempts", 0) == 0:
                return "Welcome to the game of Wordle. Your objective is to guess a hidden 5 letter word. You have 6 attempts to guess it correctly and you should try to guess it in as few attempts as possible."
            return "b b b b b"

        # For other actions, return last feedback or default
        return belief.get("last_feedback", "b b b b b")

    def _compute_feedback(self, guess: str, hidden: str) -> List[str]:
        """Compute Wordle feedback for a guess against the hidden word."""
        guess = guess.lower()
        hidden = hidden.lower()
        feedback = ["b"] * 5
        hidden_chars = list(hidden)

        # First pass: greens
        for i in range(5):
            if guess[i] == hidden_chars[i]:
                feedback[i] = "g"
                hidden_chars[i] = None

        # Second pass: yellows
        for i in range(5):
            if feedback[i] == "b":
                ch = guess[i]
                for j in range(5):
                    if hidden_chars[j] == ch:
                        feedback[i] = "y"
                        hidden_chars[j] = None
                        break

        return feedback

    def extract_valid_action_forms(self) -> dict:
        """
        Return canonical action templates observed in the examples.
        """
        return {
            "5-letter-guess": [
                "a b c d e",  # placeholder; actual guesses are any 5-letter word
            ],
            "invalid": [
                "invalid word",
            ],
        }

    # -------------------------------------------------------------------------
    # Stage-3: Modular per-action-family causal operators
    # -------------------------------------------------------------------------

    # --- Action parsing helpers ------------------------------------------------

    def _strip_leading_articles(self, text: str) -> str:
        """Remove leading articles (a, an, the) from a string."""
        return re.sub(r"^(?:a|an|the)\s+", "", text.strip(), flags=re.IGNORECASE)

    def _extract_5_letter_guess(self, action: str) -> str | None:
        """
        Extract a 5-letter guess from an action string.
        Accepts forms like 's h i r e', 's h i r e.', 's h i r e"', etc.
        Returns the 5-letter lowercase word, or None if not a valid 5-letter guess.
        """
        # Clean the action: strip leading articles, trailing punctuation
        cleaned = self._strip_leading_articles(action)
        # Remove trailing punctuation (., ", etc.)
        cleaned = re.sub(r"[^a-z\s]", "", cleaned.lower())
        # Split into tokens
        tokens = cleaned.split()
        if len(tokens) == 5 and all(len(t) == 1 for t in tokens):
            return "".join(tokens)
        # Also accept a single 5-letter word
        if len(tokens) == 1 and len(tokens[0]) == 5:
            return tokens[0]
        return None

    def _extract_p_x(self, action: str) -> str | None:
        """
        Extract the argument from a 'p <X>' action.
        Returns the argument string, or None if not a 'p <X>' action.
        """
        cleaned = self._strip_leading_articles(action)
        match = re.match(r"^p\s+(.+)$", cleaned, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    def _extract_g_x(self, action: str) -> str | None:
        """
        Extract the argument from a 'g <X>' action.
        Returns the argument string, or None if not a 'g <X>' action.
        """
        cleaned = self._strip_leading_articles(action)
        match = re.match(r"^g\s+(.+)$", cleaned, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    # --- Action family classification ------------------------------------------

    def _classify_action(self, action: str) -> Tuple[str, Any]:
        """
        Classify an action into a family and extract its argument.
        Returns (family, argument).
        Families: '5-letter-guess', 'p_x', 'g_x', 'unknown'
        """
        # Try 5-letter guess first
        guess = self._extract_5_letter_guess(action)
        if guess is not None:
            return "5-letter-guess", guess

        # Try p <X>
        p_arg = self._extract_p_x(action)
        if p_arg is not None:
            return "p_x", p_arg

        # Try g <X>
        g_arg = self._extract_g_x(action)
        if g_arg is not None:
            return "g_x", g_arg

        return "unknown", None

    # --- Precondition checking --------------------------------------------------

    def check_precondition(self, belief: dict, action: str) -> tuple:
        """
        OPEN-WORLD CONSERVATIVE precondition check.
        Return (False, reason) ONLY when the current belief positively proves
        impossibility. If feasibility depends on unobserved state, return (True, "").
        """
        family, _ = self._classify_action(action)

        # All action families require the game to be active
        if not belief.get("game_active", True):
            return False, "Game is not active"

        # 5-letter guesses also require attempts remaining
        if family == "5-letter-guess":
            if belief.get("attempts", 0) >= belief.get("max_attempts", 6):
                return False, "No attempts remaining"

        # p_x, g_x, and unknown actions are always accepted
        return True, ""

    # --- State delta application ------------------------------------------------

    def _apply_5_letter_guess(self, belief: dict, guess: str) -> dict:
        """
        Apply the state delta for a 5-letter guess.
        Returns the updated belief (without observation effect).
        """
        belief = copy.deepcopy(belief)

        # Clear welcome state on first guess
        if belief.get("is_welcome", False):
            belief["is_welcome"] = False
            belief["raw_type"] = "feedback"
            belief["vocabulary"] = None

        # Increment attempts
        belief["attempts"] = belief.get("attempts", 0) + 1

        # Set last guess
        belief["last_guess"] = guess

        # Note: feedback is NOT set here; it will be set by correct_belief
        # when the observation arrives. But we set raw_type to 'feedback'
        # to indicate we expect a feedback observation.
        belief["raw_type"] = "feedback"
        belief["is_invalid"] = False

        # If we have a hidden word, compute feedback now
        if belief.get("hidden_word"):
            feedback = self._compute_feedback(guess, belief["hidden_word"])
            belief["last_feedback"] = " ".join(feedback)
            belief["feedback_history"].append(feedback)
            belief["guess_history"].append(guess)

            # Check solved
            if all(c == "g" for c in feedback):
                belief["solved"] = True
                belief["game_active"] = False

        return belief

    def _apply_p_x(self, belief: dict, arg: str) -> dict:
        """
        Apply the state delta for a 'p <X>' action.
        Returns the updated belief (without observation effect).
        """
        belief = copy.deepcopy(belief)

        # Invalidate previous feedback
        belief["last_feedback"] = "invalid"
        belief["raw_type"] = "invalid"
        belief["is_invalid"] = True
        belief["feedback"] = None
        belief["feedback_list"] = None

        # Do NOT increment attempts
        # Do NOT change last_guess

        return belief

    def _apply_g_x(self, belief: dict, arg: str) -> dict:
        """
        Apply the state delta for a 'g <X>' action.
        Returns the updated belief (without observation effect).
        """
        belief = copy.deepcopy(belief)

        # Same as p_x: invalidate previous feedback
        belief["last_feedback"] = "invalid"
        belief["raw_type"] = "invalid"
        belief["is_invalid"] = True
        belief["feedback"] = None
        belief["feedback_list"] = None

        # Do NOT increment attempts
        # Do NOT change last_guess

        return belief

    def _apply_unknown(self, belief: dict, action: str) -> dict:
        """
        Apply state delta for unknown actions.
        Conservative: treat as invalid (like p_x/g_x).
        """
        belief = copy.deepcopy(belief)

        belief["last_feedback"] = "invalid"
        belief["raw_type"] = "invalid"
        belief["is_invalid"] = True
        belief["feedback"] = None
        belief["feedback_list"] = None

        return belief

    # --- Main prediction methods ------------------------------------------------

    def predict_belief(self, belief: dict, action: str) -> dict:
        """
        Predict the belief state after applying an action.
        """
        family, arg = self._classify_action(action)

        if family == "5-letter-guess":
            return self._apply_5_letter_guess(belief, arg)
        elif family == "p_x":
            return self._apply_p_x(belief, arg)
        elif family == "g_x":
            return self._apply_g_x(belief, arg)
        else:
            return self._apply_unknown(belief, action)

    def predict_signals(self, belief: dict, action: str, next_belief: dict = None) -> dict:
        """
        Predict reward, done, goal_progress, and epistemic_uncertainty.
        """
        family, arg = self._classify_action(action)
        next_belief = next_belief or self.predict_belief(belief, action)

        # Default signals
        signals = {
            "reward": 0.0,
            "done": 0.0,
            "goal_progress": 0.0,
            "epistemic_uncertainty": 0.2,
        }

        # NEVER-TERMINAL families: p_x, g_x, unknown
        if family in ("p_x", "g_x", "unknown"):
            signals["reward"] = 0.0
            signals["done"] = 0.0
            signals["goal_progress"] = 0.0
            signals["epistemic_uncertainty"] = 0.25  # moderate uncertainty on invalid
            return signals

        # 5-letter guess
        if family == "5-letter-guess":
            # Check if this guess solves the puzzle
            if next_belief.get("solved", False):
                signals["reward"] = 1.0
                signals["done"] = 1.0
                signals["goal_progress"] = 1.0
                signals["epistemic_uncertainty"] = 0.0
                return signals

            # Not solved: no reward, not done
            signals["reward"] = 0.0
            signals["done"] = 0.0

            # Estimate uncertainty based on feedback informativeness
            feedback = next_belief.get("last_feedback")
            if feedback and feedback != "invalid":
                # Count greens and yellows
                g_count = feedback.count("g")
                y_count = feedback.count("y")
                info = g_count + 0.5 * y_count
                # More info -> lower uncertainty
                uncertainty = max(0.0, min(0.35, 0.35 - 0.05 * info))
                signals["epistemic_uncertainty"] = uncertainty
            else:
                signals["epistemic_uncertainty"] = 0.25

            # Goal progress: fraction of letters correctly placed
            if feedback and feedback != "invalid":
                g_count = feedback.count("g")
                signals["goal_progress"] = g_count / 5.0

            return signals

        return signals

    # --- Compatibility wrappers -------------------------------------------------

    def transition(self, belief: dict, action: str) -> Tuple[dict, dict]:
        """
        Return (next_belief, signals) for a given action.
        """
        next_belief = self.predict_belief(belief, action)
        signals = self.predict_signals(belief, action, next_belief)
        return next_belief, signals

    def predict_next(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        """
        Predict the observation that would result from an action.
        """
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)