import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class BabaisaiWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {'active_rules': [], 'entities': [], 'known_entities': {}, 'remembered_entities': [], 'room_memory': {}, 'wall_map': {}, 'visited': set(), 'latent_variables': {}, 'mission': '', 'task': ''}

    def parse_observation(self, obs_text: str) -> dict:
        parsed = {'active_rules': [], 'entities': [], 'mission': '', 'task': ''}
        lines = [line.strip() for line in obs_text.splitlines() if line.strip()]
        for line in lines:
            lower = line.lower()
            if lower.startswith('mission:'):
                parsed['mission'] = line.split(':', 1)[1].strip()
            elif lower.startswith('task description:'):
                parsed['task'] = line.split(':', 1)[1].strip()
            elif lower.startswith('instruction:'):
                parsed['task'] = line.split(':', 1)[1].strip()
        in_rules = False
        in_objects = False
        for line in lines:
            if line.lower().startswith('active rules:'):
                in_rules = True
                in_objects = False
                continue
            if line.lower().startswith('objects on the map:'):
                in_rules = False
                in_objects = True
                continue
            if in_rules:
                rule_match = re.match('^([a-z]+(?:\\s+[a-z]+)*)\\s+is\\s+([a-z]+(?:\\s+[a-z]+)*)$', line)
                if rule_match:
                    parsed['active_rules'].append({'subject': rule_match.group(1).strip(), 'property': rule_match.group(2).strip()})
            elif in_objects:
                entity = self._parse_entity_line(line)
                if entity:
                    parsed['entities'].append(entity)
        return parsed

    def _parse_entity_line(self, line: str) -> dict:
        entity = {'name': '', 'is_rule': False, 'dx': 0, 'dy': 0, 'attributes': []}
        rule_match = re.match('^rule\\s+`([^`]+)`\\s*(.*)$', line)
        if rule_match:
            entity['is_rule'] = True
            entity['name'] = rule_match.group(1)
            rest = rule_match.group(2)
        else:
            # Find position description
            pos_match = re.search('\\d+\\s+step', line)
            if pos_match:
                entity['name'] = line[:pos_match.start()].strip()
                rest = line[pos_match.start():]
            else:
                entity['name'] = line
                rest = ''
        
        # Parse position and attributes
        if rest:
            # Parse dx (left/right)
            dx_match = re.search('(\\d+)\\s+step(?:s)?\\s+to\\s+the\\s+(left|right)', rest)
            if dx_match:
                dx = int(dx_match.group(1))
                entity['dx'] = -dx if dx_match.group(2) == 'left' else dx
                rest = rest[:dx_match.start()] + rest[dx_match.end():]
            
            # Parse dy (up/down)
            dy_match = re.search('(\\d+)\\s+step(?:s)?\\s+(up|down)', rest)
            if dy_match:
                dy = int(dy_match.group(1))
                entity['dy'] = -dy if dy_match.group(2) == 'up' else dy
                rest = rest[:dy_match.start()] + rest[dy_match.end():]
            
            # Clean up remaining text - remove "and" conjunctions and empty spaces
            rest = rest.strip()
            rest = re.sub('^(and\\s+)+', '', rest)
            rest = re.sub('\\s+and\\s+', ' ', rest)
            rest = rest.strip()
            rest = re.sub('\\s+', ' ', rest)
            
            # Parse remaining attributes
            if rest:
                # Split on "and" but keep meaningful attributes
                parts = [p.strip() for p in rest.split('and') if p.strip()]
                for part in parts:
                    if part and part != 'and':
                        entity['attributes'].append(part)
        
        return entity

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        """Merge newly observed evidence into prior belief, preserving persistent memory."""
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        belief['active_rules'] = parsed['active_rules']
        if parsed['mission']:
            belief['mission'] = parsed['mission']
        if parsed['task']:
            belief['task'] = parsed['task']
        belief['entities'] = parsed['entities']
        
        # Merge entities into known_entities
        for entity in parsed['entities']:
            name = entity['name']
            if name not in belief['known_entities']:
                belief['known_entities'][name] = []
            exists = False
            for known in belief['known_entities'][name]:
                if known['dx'] == entity['dx'] and known['dy'] == entity['dy'] and known['is_rule'] == entity['is_rule']:
                    exists = True
                    break
            if not exists:
                belief['known_entities'][name].append(copy.deepcopy(entity))
        
        # Rebuild remembered_entities from known_entities
        belief['remembered_entities'] = []
        for name, entities in belief['known_entities'].items():
            for entity in entities:
                belief['remembered_entities'].append(copy.deepcopy(entity))
        
        return belief

    def readout_observation(self, belief: dict, action: str='') -> str:
        lines = []
        lines.append('Active rules:')
        for rule in belief.get('active_rules', []):
            lines.append(f"{rule['subject']} is {rule['property']}")
        lines.append('')
        lines.append('Objects on the map:')
        entities = belief.get('entities', [])
        if not entities:
            entities = belief.get('remembered_entities', [])
        for entity in entities:
            line = self._format_entity_line(entity)
            if line:
                lines.append(line)
        return '\n'.join(lines)

    def _format_entity_line(self, entity: dict) -> str:
        parts = []
        if entity.get('is_rule'):
            parts.append(f"rule `{entity['name']}`")
        else:
            parts.append(entity['name'])
        
        dx = entity.get('dx', 0)
        dy = entity.get('dy', 0)
        pos_parts = []
        if dx != 0:
            direction = 'left' if dx < 0 else 'right'
            dist = abs(dx)
            step_word = 'step' if dist == 1 else 'steps'
            pos_parts.append(f'{dist} {step_word} to the {direction}')
        if dy != 0:
            direction = 'up' if dy < 0 else 'down'
            dist = abs(dy)
            step_word = 'step' if dist == 1 else 'steps'
            pos_parts.append(f'{dist} {step_word} {direction}')
        if pos_parts:
            parts.append(' and '.join(pos_parts))
        
        # Add attributes without "and" artifacts
        for attr in entity.get('attributes', []):
            if attr and attr != 'and':
                parts.append(attr)
        
        return ' '.join(parts)

    def extract_valid_action_forms(self) -> dict:
        """Return canonical action templates observed in the examples."""
        return {'idle': ['idle'], 'up': ['up'], 'right': ['right'], 'down': ['down'], 'left': ['left']}

    def _extract_action_family(self, action: str) -> str:
        """Extract the action family from an action string (e.g. 'move left' -> 'left')."""
        if not action:
            return 'idle'
        action_lower = action.strip().lower()
        action_lower = re.sub('^(a|an|the)\\s+', '', action_lower)
        for family in ['idle', 'up', 'right', 'down', 'left']:
            if action_lower == family or action_lower.endswith(' ' + family):
                return family
        return 'idle'

    def _apply_idle(self, belief: dict, action: str) -> dict:
        """Idle: no state change."""
        return copy.deepcopy(belief)

    def _apply_up(self, belief: dict, action: str) -> dict:
        next_belief = copy.deepcopy(belief)
        for entity in next_belief.get('entities', []):
            if 'stop' not in entity.get('attributes', []):
                entity['dy'] = entity.get('dy', 0) + 1
        next_belief['active_rules'] = self._recompute_active_rules(next_belief.get('entities', []))
        return next_belief

    def _apply_down(self, belief: dict, action: str) -> dict:
        next_belief = copy.deepcopy(belief)
        for entity in next_belief.get('entities', []):
            if 'stop' not in entity.get('attributes', []):
                entity['dy'] = entity.get('dy', 0) - 1
        next_belief['active_rules'] = self._recompute_active_rules(next_belief.get('entities', []))
        return next_belief

    def _apply_left(self, belief: dict, action: str) -> dict:
        next_belief = copy.deepcopy(belief)
        for entity in next_belief.get('entities', []):
            if 'stop' not in entity.get('attributes', []):
                entity['dx'] = entity.get('dx', 0) - 1
        next_belief['active_rules'] = self._recompute_active_rules(next_belief.get('entities', []))
        return next_belief

    def _apply_right(self, belief: dict, action: str) -> dict:
        next_belief = copy.deepcopy(belief)
        for entity in next_belief.get('entities', []):
            if 'stop' not in entity.get('attributes', []):
                entity['dx'] = entity.get('dx', 0) + 1
        next_belief['active_rules'] = self._recompute_active_rules(next_belief.get('entities', []))
        return next_belief

    def _recompute_active_rules(self, entities: List[dict]) -> List[dict]:
        """Recompute active rules from rule tiles forming 'X IS Y' patterns."""
        rule_tiles = [e for e in entities if e.get('is_rule')]
        active_rules = []
        for subj in rule_tiles:
            if subj['name'] == 'is':
                continue
            for is_tile in rule_tiles:
                if is_tile['name'] != 'is':
                    continue
                # Check horizontal alignment (left to right)
                if is_tile['dy'] == subj['dy'] and is_tile['dx'] == subj['dx'] + 1:
                    for prop in rule_tiles:
                        if prop['name'] == 'is':
                            continue
                        if prop['dy'] == subj['dy'] and prop['dx'] == subj['dx'] + 2:
                            active_rules.append({'subject': subj['name'], 'property': prop['name']})
                # Check vertical alignment (top to bottom)
                if is_tile['dx'] == subj['dx'] and is_tile['dy'] == subj['dy'] + 1:
                    for prop in rule_tiles:
                        if prop['name'] == 'is':
                            continue
                        if prop['dx'] == subj['dx'] and prop['dy'] == subj['dy'] + 2:
                            active_rules.append({'subject': subj['name'], 'property': prop['name']})
        seen = set()
        unique_rules = []
        for rule in active_rules:
            key = (rule['subject'], rule['property'])
            if key not in seen:
                seen.add(key)
                unique_rules.append(rule)
        return unique_rules

    def check_precondition(self, belief: dict, action: str) -> tuple:
        """Open-world conservative precondition check."""
        family = self._extract_action_family(action)
        if family == 'idle':
            return (True, '')
        return (True, '')

    def predict_belief(self, belief: dict, action: str) -> dict:
        family = self._extract_action_family(action)
        if family == 'idle':
            return self._apply_idle(belief, action)
        elif family == 'up':
            return self._apply_up(belief, action)
        elif family == 'down':
            return self._apply_down(belief, action)
        elif family == 'left':
            return self._apply_left(belief, action)
        elif family == 'right':
            return self._apply_right(belief, action)
        else:
            return copy.deepcopy(belief)

    def predict_signals(self, belief: dict, action: str, next_belief: dict=None) -> dict:
        """Predict reward, done, goal progress, and epistemic uncertainty."""
        family = self._extract_action_family(action)
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)
        signals = {'reward': 0.0, 'done': 0.0, 'goal_progress': 0.0, 'epistemic_uncertainty': 0.1}
        
        # Only check for win if action is not idle
        if family == 'idle':
            return signals
        
        # Find player (you entity)
        player = None
        for e in next_belief.get('entities', []):
            if e.get('is_rule') and e['name'] == 'you':
                player = e
                break
        
        if player:
            player_dx, player_dy = (player.get('dx', 0), player.get('dy', 0))
            # Check for win rules
            win_rules = [r for r in next_belief.get('active_rules', []) if r['property'] == 'win']
            for rule in win_rules:
                subject = rule['subject']
                # Check if player is on the win object
                for e in next_belief.get('entities', []):
                    if not e.get('is_rule') and e['name'] == subject:
                        if e.get('dx', 0) == player_dx and e.get('dy', 0) == player_dy:
                            signals['reward'] = 1.0
                            signals['done'] = 1.0
                            signals['goal_progress'] = 1.0
                            return signals
        
        signals['epistemic_uncertainty'] = 0.1
        return signals

    def transition(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_next(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        """Predict the observation after taking action."""
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)