import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class MazeWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {'agent_x': None, 'agent_y': None, 'goal_x': None, 'goal_y': None, 'local_walls': set(), 'status': None, 'wall_map': {}, 'visited_cells': set(), 'known_entities': [], 'latent_variables': {}}

    def parse_observation(self, obs_text: str) -> dict:
        """Parse observation text into structured fields."""
        parsed = {'agent_x': None, 'agent_y': None, 'goal_x': None, 'goal_y': None, 'local_walls': set(), 'status': None, 'mission': None, 'valid_actions': None}
        if obs_text.strip() == 'Success':
            parsed['status'] = 'success'
            return parsed
        pos_pattern = re.compile('The goal is at position\\s+(?P<goal_x>\\d+),\\s*(?P<goal_y>\\d+)\\.\\s*Your current position is at position\\s+(?P<agent_x>\\d+),\\s*(?P<agent_y>\\d+)\\.')
        pos_match = pos_pattern.search(obs_text)
        if pos_match:
            parsed['goal_x'] = int(pos_match.group('goal_x'))
            parsed['goal_y'] = int(pos_match.group('goal_y'))
            parsed['agent_x'] = int(pos_match.group('agent_x'))
            parsed['agent_y'] = int(pos_match.group('agent_y'))
        wall_pattern = re.compile('There (?:is a wall|are walls)\\s+(?P<walls>.*?)(?:\\.|$)')
        wall_match = wall_pattern.search(obs_text)
        if wall_match:
            wall_text = wall_match.group('walls')
            wall_map = {'above you': 'up', 'below you': 'down', 'to your left': 'left', 'to your right': 'right'}
            if 'no walls' in wall_text:
                parsed['local_walls'] = set()
            else:
                for alias, canonical in wall_map.items():
                    if alias in wall_text:
                        parsed['local_walls'].add(canonical)
        mission_pattern = re.compile('You are in a maze\\. Your goal is to reach the exit goal position in as few steps as possible\\.')
        if mission_pattern.search(obs_text):
            parsed['mission'] = 'reach the exit goal position'
        valid_actions_pattern = re.compile('Valid actions are:\\s*(?P<actions>.*?)(?:\\.|$)')
        valid_match = valid_actions_pattern.search(obs_text)
        if valid_match:
            actions_text = valid_match.group('actions')
            parsed['valid_actions'] = [a.strip() for a in actions_text.split(',') if a.strip()]
        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        if parsed['agent_x'] is not None:
            belief['agent_x'] = parsed['agent_x']
            belief['agent_y'] = parsed['agent_y']
        if parsed['goal_x'] is not None:
            belief['goal_x'] = parsed['goal_x']
            belief['goal_y'] = parsed['goal_y']
        if parsed['status'] is not None:
            belief['status'] = parsed['status']
        if parsed['agent_x'] is not None:
            belief['local_walls'] = parsed['local_walls']
            belief['wall_map'][belief['agent_x'], belief['agent_y']] = set(parsed['local_walls'])
            belief['visited_cells'].add((belief['agent_x'], belief['agent_y']))
        if parsed['mission'] is not None:
            belief['mission'] = parsed['mission']
        if parsed['valid_actions'] is not None:
            belief['valid_actions'] = parsed['valid_actions']
        return belief

    def readout_observation(self, belief: dict, action: str='') -> str:
        """Generate observation text from belief state."""
        if belief.get('status') == 'success':
            return 'Success'
        if belief.get('agent_x') is None or belief.get('goal_x') is None:
            return ''
        walls = belief.get('local_walls', set())
        wall_clause = self._format_walls(walls)
        obs = f"The goal is at position {belief['goal_x']}, {belief['goal_y']}. Your current position is at position {belief['agent_x']}, {belief['agent_y']}. {wall_clause}"
        return obs

    def _format_walls(self, walls: Set[str]) -> str:
        """Format wall set into canonical text."""
        if not walls:
            return 'There are no walls near you.'
        order = ['up', 'down', 'left', 'right']
        wall_list = [w for w in order if w in walls]
        text_map = {'up': 'above you', 'down': 'below you', 'left': 'to your left', 'right': 'to your right'}
        wall_texts = [text_map[w] for w in wall_list]
        if len(wall_texts) == 1:
            return f'There is a wall {wall_texts[0]}.'
        else:
            return f"There are walls {', '.join(wall_texts)}."

    def extract_valid_action_forms(self) -> dict:
        return {'move': ['move up', 'move down', 'move left', 'move right']}

    def _parse_move_action(self, action: str) -> str:
        """Extract direction from 'move <dir>' action. Returns None if not a move."""
        m = re.match('^\\s*move\\s+(?P<dir>up|down|left|right)\\s*$', action)
        if m:
            return m.group('dir')
        return None

    def _apply_move(self, belief: dict, direction: str) -> dict:
        """Apply a move action to a belief state. Returns new belief."""
        next_belief = copy.deepcopy(belief)
        if next_belief.get('status') == 'success':
            return next_belief
        if next_belief.get('agent_x') is None or next_belief.get('agent_y') is None:
            return next_belief
        current_pos = (next_belief['agent_x'], next_belief['agent_y'])
        if current_pos in next_belief.get('wall_map', {}):
            walls = next_belief['wall_map'][current_pos]
            if direction in walls:
                return next_belief
        if direction == 'up':
            next_belief['agent_x'] -= 1
        elif direction == 'down':
            next_belief['agent_x'] += 1
        elif direction == 'left':
            next_belief['agent_y'] -= 1
        elif direction == 'right':
            next_belief['agent_y'] += 1
        next_belief['visited_cells'].add((next_belief['agent_x'], next_belief['agent_y']))
        new_pos = (next_belief['agent_x'], next_belief['agent_y'])
        if new_pos in next_belief['wall_map']:
            next_belief['local_walls'] = set(next_belief['wall_map'][new_pos])
        else:
            pass
        if next_belief.get('goal_x') is not None and next_belief['agent_x'] == next_belief['goal_x'] and (next_belief['agent_y'] == next_belief['goal_y']):
            next_belief['status'] = 'success'
        return next_belief

    def check_precondition(self, belief: dict, action: str) -> tuple:
        """Open-world conservative precondition check."""
        direction = self._parse_move_action(action)
        if direction is not None:
            return (True, '')
        return (False, f'Unknown action: {action}')

    def predict_belief(self, belief: dict, action: str) -> dict:
        """Dispatch to per-action-family dynamics."""
        direction = self._parse_move_action(action)
        if direction is not None:
            return self._apply_move(belief, direction)
        return copy.deepcopy(belief)

    def predict_signals(self, belief: dict, action: str, next_belief: dict=None) -> dict:
        """Calibrated reward/terminal/uncertainty signals."""
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)
        signals = {'reward': 0.0, 'done': 0.0, 'goal_progress': 0.0, 'epistemic_uncertainty': 0.0}
        if next_belief.get('status') == 'success':
            signals['reward'] = 1.0
            signals['done'] = 1.0
            signals['epistemic_uncertainty'] = 0.0
            return signals
        direction = self._parse_move_action(action)
        if direction is not None:
            current_pos = (belief.get('agent_x'), belief.get('agent_y'))
            if current_pos in belief.get('wall_map', {}):
                known_walls = belief['wall_map'][current_pos]
                if len(known_walls) >= 4:
                    signals['epistemic_uncertainty'] = 0.0
                else:
                    signals['epistemic_uncertainty'] = 0.2
            else:
                signals['epistemic_uncertainty'] = 0.3
            if belief.get('agent_x') is not None and belief.get('goal_x') is not None:
                old_dist = abs(belief['agent_x'] - belief['goal_x']) + abs(belief['agent_y'] - belief['goal_y'])
                new_dist = abs(next_belief['agent_x'] - next_belief['goal_x']) + abs(next_belief['agent_y'] - next_belief['goal_y'])
                if old_dist > 0:
                    signals['goal_progress'] = (old_dist - new_dist) / old_dist
        return signals

    def transition(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_next(self, belief: dict, action: str) -> dict:
        """Alias for predict_belief."""
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        """Predict next observation after action."""
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)