import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class Balrog_babyaiWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {'mission': '', 'task': '', 'direction': 'east', 'carrying': None, 'x': 0, 'y': 0, 'entities': [], 'walls': [], 'known_entities': [], 'known_walls': [], 'latent_variables': {}}

    def parse_observation(self, obs_text: str) -> dict:
        parsed = {'mission': '', 'task': '', 'direction': None, 'carrying': None, 'entities': [], 'walls': [], 'raw_lines': []}
        lines = obs_text.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parsed['raw_lines'].append(line)
            m = re.search('Your goal is to ([^.\\n]+)\\.', line)
            if m:
                parsed['mission'] = m.group(1).strip()
                parsed['task'] = parsed['mission']
                continue
            m = re.search('Mission:[ \\t]*([^\\n]+)', line)
            if m:
                parsed['mission'] = m.group(1).strip()
                parsed['task'] = parsed['mission']
                continue
            m = re.search('(?:Task description|Instruction):[ \\t]*([^\\n]+)', line)
            if m:
                parsed['task'] = m.group(1).strip()
                if not parsed['mission']:
                    parsed['mission'] = parsed['task']
                continue
            m = re.search('You are facing (east|south|west|north)\\.?', line)
            if m:
                parsed['direction'] = m.group(1)
                continue
            m = re.search('You carry[ \\t]+(?P<desc>a[ \\t]+[A-Za-z ]+)', line)
            if m:
                desc = m.group('desc').strip()
                if desc.endswith('.'):
                    desc = desc[:-1]
                parsed['carrying'] = desc
                continue
            m = re.match('^(?P<desc>a (?:[a-z]+ )*(?:wall|key|ball|box|door))(?: (?P<pos>[0-9]+ steps? (?:forward|left|right|backward)(?: and [0-9]+ steps? (?:forward|left|right|backward))?))?$', line)
            if m:
                desc = m.group('desc').strip()
                pos = m.group('pos')
                if pos:
                    pos = pos.strip()
                entry = {'desc': desc, 'pos': pos}
                if 'wall' in desc:
                    parsed['walls'].append(entry)
                else:
                    parsed['entities'].append(entry)
                continue
        return parsed

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        if parsed['mission']:
            belief['mission'] = parsed['mission']
            belief['task'] = parsed['task']
        if parsed['direction']:
            belief['direction'] = parsed['direction']
        if parsed['carrying'] is not None:
            belief['carrying'] = parsed['carrying']
        known_walls = belief.get('known_walls', [])
        known_entities = belief.get('known_entities', [])
        for w in parsed['walls']:
            if w not in known_walls:
                known_walls.append(w)
        for e in parsed['entities']:
            if e not in known_entities:
                known_entities.append(e)
        belief['walls'] = parsed['walls']
        belief['entities'] = parsed['entities']
        belief['known_walls'] = known_walls
        belief['known_entities'] = known_entities
        return belief

    def readout_observation(self, belief: dict, action: str='') -> str:
        lines = []
        if belief.get('direction'):
            lines.append(f"You are facing {belief['direction']}.")
        if belief.get('carrying'):
            lines.append(f"You carry {belief['carrying']}")
        for w in belief.get('walls', []):
            if w.get('pos'):
                lines.append(f"{w['desc']} {w['pos']}")
            else:
                lines.append(w['desc'])
        for e in belief.get('entities', []):
            if e.get('pos'):
                lines.append(f"{e['desc']} {e['pos']}")
            else:
                lines.append(e['desc'])
        return '\n'.join(lines)

    def extract_valid_action_forms(self) -> dict:
        return {'go_forward': ['go forward'], 'turn_left': ['turn left'], 'turn_right': ['turn right'], 'pick_up': ['pick up'], 'drop': ['drop'], 'toggle': ['toggle']}

    def _parse_pos(self, pos_str: str) -> dict:
        """Parse 'N steps forward', 'N steps left', 'N steps right and M steps forward', etc.
        Returns dict with keys fwd, right (signed: right>0, left<0)."""
        if not pos_str:
            return {'fwd': 0, 'right': 0}
        pos_str = pos_str.strip()
        m = re.match('^(?:(?P<n1>\\d+) steps? (?P<d1>forward|left|right|backward))(?: and (?P<n2>\\d+) steps? (?P<d2>forward|left|right|backward))?$', pos_str)
        if not m:
            return {'fwd': 0, 'right': 0}
        n1 = int(m.group('n1'))
        d1 = m.group('d1')
        n2 = int(m.group('n2')) if m.group('n2') else 0
        d2 = m.group('d2') if m.group('d2') else None
        fwd = 0
        right = 0
        if d1 == 'forward':
            fwd += n1
        elif d1 == 'backward':
            fwd -= n1
        elif d1 == 'right':
            right += n1
        elif d1 == 'left':
            right -= n1
        if d2:
            if d2 == 'forward':
                fwd += n2
            elif d2 == 'backward':
                fwd -= n2
            elif d2 == 'right':
                right += n2
            elif d2 == 'left':
                right -= n2
        return {'fwd': fwd, 'right': right}

    def _format_pos(self, fwd: int, right: int) -> str:
        """Convert signed fwd/right to BabyAI relative position string."""
        if fwd == 0 and right == 0:
            return ''
        parts = []
        if right != 0:
            if right > 0:
                parts.append(f"{right} step{('s' if right != 1 else '')} right")
            else:
                parts.append(f"{-right} step{('s' if right != -1 else '')} left")
        if fwd != 0:
            if fwd > 0:
                parts.append(f"{fwd} step{('s' if fwd != 1 else '')} forward")
            else:
                parts.append(f"{-fwd} step{('s' if fwd != -1 else '')} backward")
        return ' and '.join(parts)

    def _rotate_pos(self, pos: dict, turn: str) -> dict:
        """Rotate relative position for a turn.
        turn='left': (new_fwd, new_right) = (-old_right, old_fwd)
        turn='right': (new_fwd, new_right) = (old_right, -old_fwd)
        """
        fwd = pos.get('fwd', 0)
        right = pos.get('right', 0)
        if turn == 'left':
            return {'fwd': -right, 'right': fwd}
        elif turn == 'right':
            return {'fwd': right, 'right': -fwd}
        return {'fwd': fwd, 'right': right}

    def _rotate_direction(self, direction: str, turn: str) -> str:
        order = ['north', 'east', 'south', 'west']
        idx = order.index(direction)
        if turn == 'left':
            return order[(idx - 1) % 4]
        elif turn == 'right':
            return order[(idx + 1) % 4]
        return direction

    def _strip_articles(self, s: str) -> str:
        return re.sub('^(?:a|an|the)\\s+', '', s.strip())

    def _get_front_object(self, belief: dict) -> dict | None:
        """Return entity/wall entry at fwd=1,right=0, or None."""
        for e in belief.get('entities', []):
            pos = self._parse_pos(e.get('pos', ''))
            if pos['fwd'] == 1 and pos['right'] == 0:
                return e
        for w in belief.get('walls', []):
            pos = self._parse_pos(w.get('pos', ''))
            if pos['fwd'] == 1 and pos['right'] == 0:
                return w
        return None

    def _get_below_object(self, belief: dict) -> dict | None:
        """Return entity at fwd=0,right=0, or None."""
        for e in belief.get('entities', []):
            pos = self._parse_pos(e.get('pos', ''))
            if pos['fwd'] == 0 and pos['right'] == 0:
                return e
        return None

    def _shift_positions_after_move(self, belief: dict):
        """After moving forward one step, all relative positions shift:
        fwd decreases by 1 for objects with fwd>0; objects with fwd=0 disappear
        (now below agent); objects with fwd<0 become fwd-1 (further behind).
        right unchanged."""
        for e in belief.get('entities', []):
            pos = self._parse_pos(e.get('pos', ''))
            if pos['fwd'] > 0:
                pos['fwd'] -= 1
                e['pos'] = self._format_pos(pos['fwd'], pos['right'])
            elif pos['fwd'] == 0:
                e['pos'] = ''
            else:
                pos['fwd'] -= 1
                e['pos'] = self._format_pos(pos['fwd'], pos['right'])
        for w in belief.get('walls', []):
            pos = self._parse_pos(w.get('pos', ''))
            if pos['fwd'] > 0:
                pos['fwd'] -= 1
                w['pos'] = self._format_pos(pos['fwd'], pos['right'])
            elif pos['fwd'] == 0:
                w['pos'] = ''
            else:
                pos['fwd'] -= 1
                w['pos'] = self._format_pos(pos['fwd'], pos['right'])

    def _filter_visible(self, belief: dict):
        """Remove entities/walls with pos='' (below agent) from visible lists."""
        belief['entities'] = [e for e in belief.get('entities', []) if e.get('pos', '') != '']
        belief['walls'] = [w for w in belief.get('walls', []) if w.get('pos', '') != '']

    def _apply_go_forward(self, belief: dict, action: str) -> dict:
        """Move forward one step if not blocked."""
        front = self._get_front_object(belief)
        if front:
            desc = front['desc']
            if 'wall' in desc:
                return belief
            if 'door' in desc and ('closed' in desc or 'locked' in desc):
                return belief
            if any((t in desc for t in ['key', 'ball', 'box'])):
                return belief
        belief['x'] += 1
        self._shift_positions_after_move(belief)
        self._filter_visible(belief)
        return belief

    def _apply_turn_left(self, belief: dict, action: str) -> dict:
        """Rotate direction counter-clockwise and recompute relative positions."""
        belief['direction'] = self._rotate_direction(belief['direction'], 'left')
        for e in belief.get('entities', []):
            pos = self._parse_pos(e.get('pos', ''))
            new_pos = self._rotate_pos(pos, 'left')
            e['pos'] = self._format_pos(new_pos['fwd'], new_pos['right'])
        for w in belief.get('walls', []):
            pos = self._parse_pos(w.get('pos', ''))
            new_pos = self._rotate_pos(pos, 'left')
            w['pos'] = self._format_pos(new_pos['fwd'], new_pos['right'])
        return belief

    def _apply_turn_right(self, belief: dict, action: str) -> dict:
        """Rotate direction clockwise and recompute relative positions."""
        belief['direction'] = self._rotate_direction(belief['direction'], 'right')
        for e in belief.get('entities', []):
            pos = self._parse_pos(e.get('pos', ''))
            new_pos = self._rotate_pos(pos, 'right')
            e['pos'] = self._format_pos(new_pos['fwd'], new_pos['right'])
        for w in belief.get('walls', []):
            pos = self._parse_pos(w.get('pos', ''))
            new_pos = self._rotate_pos(pos, 'right')
            w['pos'] = self._format_pos(new_pos['fwd'], new_pos['right'])
        return belief

    def _apply_pick_up(self, belief: dict, action: str) -> dict:
        """Pick up object in front of agent (fwd=1,right=0)."""
        if belief.get('carrying') is not None:
            return belief
        front = self._get_front_object(belief)
        if front is None:
            return belief
        desc = front['desc']
        if not any((t in desc for t in ['key', 'ball', 'box'])):
            return belief
        belief['carrying'] = desc
        belief['entities'] = [e for e in belief.get('entities', []) if e is not front]
        return belief

    def _apply_drop(self, belief: dict, action: str) -> dict:
        """Drop carried object in front of agent."""
        if belief.get('carrying') is None:
            return belief
        dropped = {'desc': belief['carrying'], 'pos': '1 step forward'}
        belief['entities'].append(dropped)
        belief['carrying'] = None
        return belief

    def _apply_toggle(self, belief: dict, action: str) -> dict:
        """Toggle interactable object at fwd=1,right=0."""
        front = self._get_front_object(belief)
        if front is None:
            return belief
        desc = front['desc']
        if 'door' in desc:
            if 'locked' in desc:
                if belief.get('carrying'):
                    carry_desc = belief['carrying']
                    carry_colour = re.search('a (\\w+) key', carry_desc)
                    door_colour = re.search('a (\\w+) door', desc)
                    if carry_colour and door_colour and (carry_colour.group(1) == door_colour.group(1)):
                        front['desc'] = desc.replace('locked', 'open')
            elif 'closed' in desc:
                front['desc'] = desc.replace('closed', 'open')
            elif 'open' in desc:
                front['desc'] = desc.replace('open', 'closed')
        return belief

    def predict_belief(self, belief: dict, action: str) -> dict:
        """Apply action to belief, returning new belief."""
        next_belief = copy.deepcopy(belief)
        action = action.strip().lower()
        if action == 'go forward':
            return self._apply_go_forward(next_belief, action)
        elif action == 'turn left':
            return self._apply_turn_left(next_belief, action)
        elif action == 'turn right':
            return self._apply_turn_right(next_belief, action)
        elif action == 'pick up':
            return self._apply_pick_up(next_belief, action)
        elif action == 'drop':
            return self._apply_drop(next_belief, action)
        elif action == 'toggle':
            return self._apply_toggle(next_belief, action)
        else:
            return next_belief

    def check_precondition(self, belief: dict, action: str) -> tuple:
        action = action.strip().lower()
        if action == 'go forward':
            front = self._get_front_object(belief)
            if front:
                desc = front['desc']
                if 'wall' in desc:
                    return (False, 'wall blocks forward')
                if 'door' in desc and ('closed' in desc or 'locked' in desc):
                    return (False, 'door blocks forward')
                if any((t in desc for t in ['key', 'ball', 'box'])):
                    return (False, 'object blocks forward')
            return (True, '')
        elif action == 'pick up':
            if belief.get('carrying') is not None:
                return (False, 'already carrying')
            front = self._get_front_object(belief)
            if front is None:
                return (True, '')
            desc = front['desc']
            if not any((t in desc for t in ['key', 'ball', 'box'])):
                return (False, 'nothing pickable in front')
            return (True, '')
        elif action == 'drop':
            return (True, '')
        elif action == 'toggle':
            front = self._get_front_object(belief)
            if front is None:
                return (True, '')
            return (True, '')
        else:
            return (True, '')

    def predict_signals(self, belief: dict, action: str, next_belief: dict=None) -> dict:
        """Predict reward, done, goal_progress, epistemic_uncertainty."""
        if next_belief is None:
            next_belief = self.predict_belief(belief, action)
        reward = 0.0
        done = 0.0
        goal_progress = 0.0
        epistemic_uncertainty = 0.0
        action = action.strip().lower()
        mission = belief.get('mission', '').strip()
        mission_lower = mission.lower()
        goal_type = None
        goal_colour = None
        goal_obj = None
        if 'go to' in mission_lower:
            goal_type = 'go_to'
            m = re.search('go to (?:the )?(?:a )?(\\w+) (\\w+)', mission_lower)
            if m:
                goal_colour = m.group(1)
                goal_obj = m.group(2)
        elif 'pick up' in mission_lower:
            goal_type = 'pick_up'
            m = re.search('pick up (?:the )?(?:a )?(\\w+) (\\w+)', mission_lower)
            if m:
                goal_colour = m.group(1)
                goal_obj = m.group(2)
        elif 'open' in mission_lower:
            goal_type = 'open'
            m = re.search('open (?:the )?(?:a )?(\\w+) door', mission_lower)
            if m:
                goal_colour = m.group(1)
        elif 'put' in mission_lower:
            goal_type = 'put'
            m = re.search('put (?:the )?(?:a )?(\\w+) (\\w+) next to (?:the )?(?:a )?(\\w+) (\\w+)', mission_lower)
            if m:
                goal_colour = m.group(1)
                goal_obj = m.group(2)
                target_colour = m.group(3)
                target_obj = m.group(4)
        if action == 'go forward':
            if goal_type == 'go_to':
                for e in next_belief.get('entities', []):
                    pos = self._parse_pos(e.get('pos', ''))
                    if pos['fwd'] == 0 and pos['right'] == 0:
                        desc = e['desc']
                        if goal_colour and goal_obj and (goal_colour in desc) and (goal_obj in desc):
                            reward = 0.8
                            done = 1.0
                            goal_progress = 1.0
                            break
        elif action == 'pick up':
            if goal_type == 'pick_up':
                if next_belief.get('carrying'):
                    carry_desc = next_belief['carrying']
                    if goal_colour and goal_obj and (goal_colour in carry_desc) and (goal_obj in carry_desc):
                        reward = 0.8
                        done = 1.0
                        goal_progress = 1.0
        elif action == 'toggle':
            if goal_type == 'open':
                for e in next_belief.get('entities', []):
                    if 'door' in e['desc'] and 'open' in e['desc']:
                        if goal_colour and goal_colour in e['desc']:
                            reward = 0.8
                            done = 1.0
                            goal_progress = 1.0
                            break
        elif action == 'drop':
            if goal_type == 'put':
                pass
        if action in ['go forward', 'pick up', 'toggle']:
            if self.readout_observation(next_belief) == self.readout_observation(belief):
                epistemic_uncertainty = 0.35
            else:
                epistemic_uncertainty = 0.1
        else:
            epistemic_uncertainty = 0.1
        return {'reward': reward, 'done': done, 'goal_progress': goal_progress, 'epistemic_uncertainty': epistemic_uncertainty}

    def transition(self, belief: dict, action: str) -> dict:
        return self.predict_belief(belief, action)

    def predict_next(self, belief: dict, action: str) -> dict:
        return self.predict_belief(belief, action)

    def predict_observation(self, belief: dict, action: str) -> str:
        next_belief = self.predict_belief(belief, action)
        return self.readout_observation(next_belief, action)