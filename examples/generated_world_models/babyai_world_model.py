import copy
import re
from typing import Any, Dict, List, Set, Tuple
from patchworld.worldmodel_base import BaseWorldModel

class BabyaiWorldModel(BaseWorldModel):

    def init_belief(self) -> dict:
        return {'mission': '', 'task': '', 'goal': '', 'entities': {}, 'carrying': None, 'facing_wall': None, 'facing_object': None, 'room': {'walls': True, 'visible_entities': [], 'known_entities': []}, 'known_entities': {}, 'room_memory': {}, 'wall_map': {}, 'visited': [], 'latent_variables': {}, 'last_action': '', 'task_completed': False, 'barrier': False, 'action_not_recognized': False, 'no_objects_in_sight': False, 'available_actions': []}

    def parse_observation(self, obs_text: str) -> dict:
        parsed = {'mission': '', 'task': '', 'goal': '', 'entities': {}, 'carrying': None, 'facing_wall': None, 'facing_object': None, 'room': {'walls': True, 'visible_entities': []}, 'task_completed': False, 'barrier': False, 'action_not_recognized': False, 'no_objects_in_sight': False, 'available_actions': []}
        mission_match = re.search('(?:Mission|Task description|Instruction):\\s*(.+)', obs_text)
        if mission_match:
            parsed['mission'] = mission_match.group(1).strip()
            parsed['task'] = parsed['mission']
        goal_match = re.search('Your goal:\\s*(.+)', obs_text)
        if goal_match:
            parsed['goal'] = goal_match.group(1).strip()
        actions_match = re.search('Available actions:\\s*\\[(.*?)\\]', obs_text)
        if actions_match:
            actions_str = actions_match.group(1)
            parsed['available_actions'] = [a.strip().strip('"') for a in actions_str.split(',') if a.strip()]
        if 'The task is completed.' in obs_text:
            parsed['task_completed'] = True
        if 'There is a barrier in front of you' in obs_text:
            parsed['barrier'] = True
        if 'The action is not recognized' in obs_text:
            parsed['action_not_recognized'] = True
        if 'You cannot see any objects within sight' in obs_text:
            parsed['no_objects_in_sight'] = True
        carrying_match = re.search('You are carrying (?:a |an )?([a-z]+) ([a-z]+)', obs_text)
        if carrying_match:
            colour = carrying_match.group(1)
            obj_type = carrying_match.group(2)
            parsed['carrying'] = f'{colour} {obj_type}'
        wall_match = re.search('You are facing a wall (\\d+) steps away', obs_text)
        if wall_match:
            parsed['facing_wall'] = int(wall_match.group(1))
        facing_obj_match = re.search('You are facing a ([a-z]+) (\\d+) steps away', obs_text)
        if facing_obj_match:
            obj_type = facing_obj_match.group(1)
            dist = int(facing_obj_match.group(2))
            parsed['facing_object'] = {'type': obj_type, 'distance': dist}
        entity_pattern = re.compile('There is (?:a |an )?(?P<colour>[a-z]+) (?:(?P<state>open|closed|locked) )?(?P<type>[a-z]+) (?P<id>\\\\d+) (?P<pos>(?:right in front of you (\\\\d+) steps away)|(?:(\\\\d+) steps in front of you and (\\\\d+) steps to your (?:left|right)))')
        for match in entity_pattern.finditer(obs_text):
            colour = match.group('colour')
            obj_type = match.group('type')
            obj_id = match.group('id')
            state = match.group('state') or 'normal'
            pos_str = match.group('pos')
            entity_id = f'{colour} {obj_type} {obj_id}'
            entity = {'id': entity_id, 'colour': colour, 'type': obj_type, 'state': state, 'pos': self._parse_position(pos_str), 'visible': True}
            parsed['entities'][entity_id] = entity
            parsed['room']['visible_entities'].append(entity_id)
        return parsed

    def _parse_position(self, pos_str: str) -> dict:
        """Parse position string into structured dict."""
        pos = {'front': None, 'left': None, 'right': None}
        match = re.search('right in front of you (\\d+) steps away', pos_str)
        if match:
            pos['front'] = int(match.group(1))
            return pos
        match = re.search('(\\d+) steps in front of you and (\\d+) steps to your (left|right)', pos_str)
        if match:
            pos['front'] = int(match.group(1))
            direction = match.group(3)
            steps = int(match.group(2))
            pos[direction] = steps
            return pos
        return pos

    def correct_belief(self, belief_prior: dict, obs_text: str) -> dict:
        belief = copy.deepcopy(belief_prior)
        parsed = self.parse_observation(obs_text)
        if parsed['mission']:
            belief['mission'] = parsed['mission']
        if parsed['goal']:
            belief['goal'] = parsed['goal']
        belief['task_completed'] = parsed['task_completed']
        belief['barrier'] = parsed['barrier']
        belief['action_not_recognized'] = parsed['action_not_recognized']
        belief['no_objects_in_sight'] = parsed['no_objects_in_sight']
        if parsed['carrying']:
            belief['carrying'] = parsed['carrying']
        if parsed['facing_wall'] is not None:
            belief['facing_wall'] = parsed['facing_wall']
        if parsed['facing_object']:
            belief['facing_object'] = parsed['facing_object']
        if parsed['available_actions']:
            belief['available_actions'] = parsed['available_actions']
        for entity_id in belief['entities']:
            belief['entities'][entity_id]['visible'] = False
        for entity_id, entity in parsed['entities'].items():
            if entity_id in belief['entities']:
                belief['entities'][entity_id].update(entity)
                belief['entities'][entity_id]['visible'] = True
            else:
                belief['entities'][entity_id] = entity
            if entity_id not in belief['known_entities']:
                belief['known_entities'][entity_id] = copy.deepcopy(entity)
        belief['room']['visible_entities'] = parsed['room']['visible_entities']
        room_key = 'current'
        if room_key not in belief['room_memory']:
            belief['room_memory'][room_key] = set()
        for entity_id in parsed['room']['visible_entities']:
            belief['room_memory'][room_key].add(entity_id)
        return belief

    def readout_observation(self, belief: dict, action: str='') -> str:
        if action == 'check available actions':
            actions = belief.get('available_actions', [])
            if actions:
                return f"You can take the following actions: {', '.join(actions)}\nAvailable actions: {actions}"
            return 'No change in state.'
        if belief.get('barrier'):
            return "There is a barrier in front of you, you can't move forward."
        if belief.get('action_not_recognized'):
            return 'The action is not recognized. Please check valid actions.'
        if belief.get('no_objects_in_sight'):
            carrying_str = ''
            if belief.get('carrying'):
                carrying_str = f" You are carrying {belief['carrying']}."
            return f'You cannot see any objects within sight.The room has walls around you.{carrying_str}'
        lines = []
        if belief.get('goal'):
            lines.append(f"Your goal: {belief['goal']}")
        visible_entities = []
        for entity_id, entity in belief.get('entities', {}).items():
            if entity.get('visible'):
                visible_entities.append(entity)
        if visible_entities:
            lines.append('In front of you in this room, you can see several objects:')
            for entity in visible_entities:
                pos = entity.get('pos', {})
                colour = entity.get('colour', '')
                obj_type = entity.get('type', '')
                obj_id = entity.get('id', '')
                state = entity.get('state', '')
                if obj_type == 'door':
                    desc = f'{colour} {state} {obj_type} {obj_id}'
                else:
                    desc = f'{colour} {obj_type} {obj_id}'
                if pos.get('front') is not None and pos.get('left') is None and (pos.get('right') is None):
                    pos_str = f"right in front of you {pos['front']} steps away"
                elif pos.get('front') is not None and pos.get('left') is not None:
                    pos_str = f"{pos['front']} steps in front of you and {pos['left']} steps to your left"
                elif pos.get('front') is not None and pos.get('right') is not None:
                    pos_str = f"{pos['front']} steps in front of you and {pos['right']} steps to your right"
                else:
                    pos_str = ''
                lines.append(f'  There is a {desc} {pos_str}.')
        else:
            lines.append('In front of you in this room, you can see several objects:')
        lines.append('  The room has walls around you.')
        if belief.get('facing_wall') is not None:
            lines.append(f"  You are facing a wall {belief['facing_wall']} steps away.")
        elif belief.get('facing_object'):
            obj = belief['facing_object']
            lines.append(f"  You are facing a {obj['type']} {obj['distance']} steps away.")
        if belief.get('carrying'):
            lines.append(f"  You are carrying {belief['carrying']}.")
        else:
            lines.append('  You are not carrying anything.')
        if belief.get('task_completed'):
            lines.append(' The task is completed.')
        if belief.get('available_actions'):
            actions_str = ', '.join((f'"{a}"' for a in belief['available_actions']))
            lines.append(f'Available actions: [{actions_str}]')
        return '\n'.join(lines)

    def extract_valid_action_forms(self) -> dict:
        return {'turn_left': ['turn left'], 'turn_right': ['turn right'], 'move_forward': ['move forward'], 'pickup': ['pickup {entity}', 'pick up {entity}'], 'drop': ['drop'], 'go_to': ['go to {entity}'], 'toggle': ['toggle'], 'toggle_and_go_through': ['toggle and go through {entity}'], 'go_through': ['go through {entity}'], 'check_available_actions': ['check available actions']}

    def check_precondition(self, belief: dict, action: str) -> tuple:
        return (True, '')

    def predict_belief(self, belief: dict, action: str) -> dict:
        """Predict the next belief state after taking an action."""
        next_belief = copy.deepcopy(belief)
        if action == 'check available actions':
            next_belief['last_action'] = action
            return next_belief
        action_lower = action.lower()
        if action_lower == 'turn left' or action_lower == 'turn right':
            direction = -1 if action_lower == 'turn left' else 1
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('visible'):
                    pos = entity.get('pos', {})
                    new_pos = {'front': None, 'left': None, 'right': None}
                    if pos.get('front') is not None:
                        if direction == -1:
                            new_pos['left'] = pos['front']
                        else:
                            new_pos['right'] = pos['front']
                    if pos.get('left') is not None:
                        if direction == -1:
                            new_pos['front'] = pos['left']
                        else:
                            new_pos['right'] = pos['left']
                    if pos.get('right') is not None:
                        if direction == -1:
                            new_pos['left'] = pos['right']
                        else:
                            new_pos['front'] = pos['right']
                    entity['pos'] = new_pos
            next_belief['last_action'] = action
            return next_belief
        if action_lower == 'move forward':
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('visible'):
                    pos = entity.get('pos', {})
                    if pos.get('front') is not None and pos['front'] > 0:
                        pos['front'] -= 1
            if next_belief.get('facing_wall') is not None and next_belief['facing_wall'] > 0:
                next_belief['facing_wall'] -= 1
            if next_belief.get('facing_object') and next_belief['facing_object'].get('distance', 0) > 0:
                next_belief['facing_object']['distance'] -= 1
            next_belief['last_action'] = action
            return next_belief
        if action_lower.startswith('pickup ') or action_lower.startswith('pick up '):
            target = action_lower.replace('pickup ', '').replace('pick up ', '')
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('visible') and entity_id == target:
                    next_belief['carrying'] = entity_id
                    entity['visible'] = False
                    if entity_id in next_belief['room']['visible_entities']:
                        next_belief['room']['visible_entities'].remove(entity_id)
                    break
            next_belief['last_action'] = action
            return next_belief
        if action_lower == 'drop':
            if next_belief.get('carrying'):
                carried_id = next_belief['carrying']
                if carried_id in next_belief.get('entities', {}):
                    entity = next_belief['entities'][carried_id]
                    entity['visible'] = True
                    entity['pos'] = {'front': 1, 'left': None, 'right': None}
                    if carried_id not in next_belief['room']['visible_entities']:
                        next_belief['room']['visible_entities'].append(carried_id)
                next_belief['carrying'] = None
            next_belief['last_action'] = action
            return next_belief
        if action_lower.startswith('go to '):
            target = action_lower.replace('go to ', '')
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('visible') and entity_id == target:
                    pos = entity.get('pos', {})
                    if pos.get('front') is not None and pos['front'] > 0:
                        pos['front'] -= 1
                    break
            next_belief['last_action'] = action
            return next_belief
        if action_lower.startswith('toggle'):
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('type') == 'door' and entity.get('visible'):
                    if entity.get('state') == 'closed':
                        entity['state'] = 'open'
                    elif entity.get('state') == 'open':
                        entity['state'] = 'closed'
                    break
            next_belief['last_action'] = action
            return next_belief
        if 'toggle and go through' in action_lower:
            for entity_id, entity in next_belief.get('entities', {}).items():
                if entity.get('type') == 'door' and entity.get('visible'):
                    if entity.get('state') == 'closed':
                        entity['state'] = 'open'
                    break
            next_belief['last_action'] = action
            return next_belief
        if action_lower.startswith('go through '):
            next_belief['last_action'] = action
            return next_belief
        next_belief['last_action'] = action
        return next_belief

    def predict_signals(self, belief: dict, action: str, next_belief: dict=None) -> dict:
        return {'reward': 0.0, 'done': 0.0, 'goal_progress': 0.0, 'epistemic_uncertainty': 0.0}